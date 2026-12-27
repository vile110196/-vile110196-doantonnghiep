"""Verify the Taobao EDA outputs for the full data acceptance notebook."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def verify(output):
    eda = output / 'taobao_eda_outputs'
    files = sorted(p for p in eda.iterdir() if p.is_file() and p.suffix in {'.png', '.pdf', '.csv'})
    if Counter(p.suffix for p in files) != {'.png': 6, '.pdf': 6, '.csv': 9}:
        raise ValueError('Expected six PNGs, six PDFs, and nine CSVs from notebook 02')

    def read_csv(name):
        with (eda / name).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    total = sum(int(row['interactions']) for row in read_csv('01_behavior_distribution.csv'))
    daily = {row['date']: int(row['interactions']) for row in read_csv('02_daily_interactions.csv')}
    users, = read_csv('03_user_degree_statistics.csv')
    items, = read_csv('04_item_degree_statistics.csv')
    edges = int(float(users['unique_user_item_edges']))
    if total != 100_095_231 or total != sum(daily.values()) or edges != int(float(items['unique_user_item_edges'])):
        raise ValueError('The EDA tables disagree on the number of rows or distinct edges')
    split = {
        'train_2017-11-25_to_2017-11-30': sum(n for day, n in daily.items() if day < '2017-12-01'),
        'validation_2017-12-01': daily['2017-12-01'],
        'test_2017-12-02_to_2017-12-03': daily['2017-12-02'] + daily['2017-12-03'],
    }
    if tuple(split.values()) != (61_795_767, 10_859_436, 27_440_028):
        raise ValueError('EDA daily counts do not match the agreed chronological splits')
    records = []
    with ZipFile(output / 'EDA_verified_bundle.zip', 'w', compression=ZIP_DEFLATED) as archive:
        for path in files:
            content = path.read_bytes()
            records.append({'name': path.name, 'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()})
            archive.writestr('taobao_eda_outputs/' + path.name, content)
    report = {
        'status': 'passed', 'total_interactions': total, 'total_users': int(users['total_users']),
        'total_items': int(items['total_items']), 'unique_user_item_edges': edges,
        'counts_inferred_from_daily_eda_not_split_files': split, 'png_visual_review': 'passed',
        'pdf_render_visual_review': 'passed', 'files': records,
    }
    path = output / 'eda-validation.json'
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs'))
    parser.add_argument('--reviewed', action='store_true', help='Confirm the six PNGs and PDFs were visually checked')
    args = parser.parse_args()
    if not args.reviewed:
        parser.error('Open the six PNG and six PDF files and review them before passing --reviewed')
    verify(args.output)

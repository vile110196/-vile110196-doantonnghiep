"""Reuse the thesis Taobao input in the original coursework pipeline without a download."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from datn.prepare import BEHAVIORS, EXPECTED, SPLITS, START, DAY

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA = '46fdd7d389c1ddc7922eb7d9014af5573a4a3045da28c6c46197636873d8f1a9'
NAMES = ('user_id', 'item_id', 'category_id', 'behavior', 'timestamp')
SCHEMA = pa.schema([(name, pa.string() if name == 'behavior' else pa.int64()) for name in NAMES]
                   + [('behavior_id', pa.int8())])


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def verify_sources(raw, full):
    with raw.open('rb') as stream:
        sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = read_json(full / 'manifest.json')
    expected = dict(zip(SPLITS, EXPECTED[1:]))
    if sha256 != EXPECTED_SHA or manifest['sha256'] != sha256:
        raise ValueError('The CSV does not match the original coursework and thesis Taobao source')
    if manifest['users'] != 0 or manifest['sample'] != expected or manifest['full'] != expected:
        raise ValueError('Choose the full cleaned Taobao export, not a sampled cohort')
    for name, count in expected.items():
        if pq.read_metadata(full / name / 'part_0000.parquet').num_rows != count:
            raise ValueError(f'Split row count mismatch: {name}')
    return dict(raw_csv=str(raw), bytes=raw.stat().st_size, sha256=sha256,
                full_export=str(full), raw_rows=manifest['raw'], clean_rows=sum(expected.values()),
                splits=expected, provenance='DATN full export from the same original CSV')


def write_clean(raw, directory):
    directory.mkdir(parents=True)
    types = {name: ('str' if name == 'behavior' else 'int64') for name in NAMES}
    counts = Counter()
    raw_rows = files = 0
    for files, chunk in enumerate(pd.read_csv(raw, header=None, names=NAMES, dtype=types,
                                              chunksize=500_000), 1):
        raw_rows += len(chunk)
        valid = (chunk.timestamp.between(START, START + 9 * DAY - 1) & (chunk.user_id > 0)
                 & (chunk.item_id > 0) & (chunk.category_id > 0) & chunk.behavior.isin(BEHAVIORS))
        clean = chunk.loc[valid].copy()
        clean['behavior_id'] = clean.behavior.map(dict(zip(BEHAVIORS, range(4)))).astype('int8')
        clean = clean.sort_values(['timestamp', 'user_id', 'item_id'], kind='stable')
        table = pa.Table.from_pandas(clean, schema=SCHEMA, preserve_index=False)
        pq.write_table(table, directory / f'part_{files:04d}.parquet', compression='snappy')
        counts.update(clean.behavior.value_counts().to_dict())
        if files % 25 == 0:
            print(f'Coursework clean partitions: {files}', flush=True)
    report = dict(total_raw=raw_rows, total_clean=sum(counts.values()), behavior_counts=dict(counts),
                  chunks_processed=files, output_files=files, source='Local compatibility export of original CSV')
    if (raw_rows, report['total_clean'], files) != (EXPECTED[0], sum(EXPECTED[1:]), 201):
        raise ValueError(f'Unexpected coursework Clean export: {report}')
    write_json(directory / 'cleaning_report.json', report)
    return report


def write_splits(full, directory, expected):
    with duckdb.connect() as db:
        db.execute("SET threads=2; SET memory_limit='500MB'; SET preserve_insertion_order=false")
        for split, count in expected.items():
            folder = directory / split
            folder.mkdir(parents=True)
            db.read_parquet(str(full / split / 'part_0000.parquet')).create_view('split_input', replace=True)
            n = db.execute("""COPY (SELECT user_id, item_id, category_id, behavior, timestamp,
                CASE behavior WHEN 'pv' THEN 0 WHEN 'fav' THEN 1 WHEN 'cart' THEN 2
                              WHEN 'buy' THEN 3 ELSE -1 END::TINYINT AS behavior_id FROM split_input)
                TO ? (FORMAT PARQUET, COMPRESSION ZSTD)""", [str(folder / 'part_0000.parquet')]).fetchall()[0][0]
            if n != count:
                raise ValueError(f'Unexpected legacy {split} export: {n}')
            print(f'Coursework {split}: {n:,} rows', flush=True)


def create_compatibility(raw, full, info):
    cache = ROOT / 'data/kaggle-cache/datasets'
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / 'huy2008'
    pointer = ROOT / 'data/taobao_shared.json'
    if target.exists():
        marker = target / 'datn_compatibility.json'
        if not marker.is_file() or read_json(marker)['sha256'] != info['sha256']:
            raise FileExistsError(f'Preserving existing data cache: {target}')
        print(f'Compatibility cache already present: {target}', flush=True)
    else:
        with tempfile.TemporaryDirectory(prefix='datn_cuoi_ky_', dir=cache) as scratch:
            staging = Path(scratch) / 'huy2008'
            clean = staging / 'taobao-clean/versions/1/taobao_clean'
            report = write_clean(raw, clean)
            write_splits(full, staging / 'dataset-trainvalidationtest/versions/1/taobao_temporal_split', info['splits'])
            write_json(staging / 'datn_compatibility.json', {**info, 'clean_parts': report['output_files'],
                       'source_note': 'Legacy layout generated locally from the shared original CSV and the thesis Parquet splits.'})
            staging.rename(target)
    write_json(pointer, info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('full', type=Path)
    parser.add_argument('--prepare', action='store_true', help='Create the coursework-compatible Clean and split Parquet files locally')
    args = parser.parse_args()
    raw, full = args.raw.resolve(), args.full.resolve()
    info = verify_sources(raw, full)
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
    if args.prepare:
        create_compatibility(raw, full, info)

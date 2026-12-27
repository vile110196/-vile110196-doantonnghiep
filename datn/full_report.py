"""Combine the full Taobao and RetailRocket reruns for the thesis."""
import argparse
from csv import DictWriter
import json
from pathlib import Path
from statistics import mean, stdev

METRICS = ('NDCG@20', 'Recall@20', 'HR@20')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def aggregate(reports):
    queries = sum(r['queries'] for r in reports)
    return dict(queries=queries, **{metric: sum(r[metric] * r['queries'] for r in reports) / queries
                                   for metric in METRICS})


def results_row(dataset, model, seed, epoch, train, validation, test):
    return dict(dataset=dataset, model=model, seed=seed, best_epoch=epoch,
                train_loss=train['loss'] if train else None,
                train_seconds=train['train_seconds'] if train else None,
                **{f'{split}_{key}': value for split, report in (('validation', validation), ('test', test))
                   for key, value in report.items() if key in (*METRICS, 'queries')})


def summarize(root, output):
    taobao = read(root / 'taobao' / 'report.json')
    retail = root / 'retailrocket'
    retail_manifest = read(retail / 'M4' / 'protocol.json')['source']
    rows = []
    for name in ['popularity', *taobao['selected']]:
        train = None if name == 'popularity' else next(
            run for run in taobao['training'] if f"M4_{run['seed']}_epoch{run['epoch']}" == name)
        rows.append(results_row('Taobao', 'M4' if train else 'Popularity', train['seed'] if train else None,
                                train['epoch'] if train else None, train, taobao['validation'][name],
                                aggregate([day[name] for day in taobao['test'].values()])))
    for model in ('M4', 'popularity'):
        names = [13, 42, 73] if model == 'M4' else [13]
        for seed in names:
            r = read(retail / model / f'{model}_{seed}' / 'report.json')
            train = r['log'][r['best_epoch'] - 1] if model == 'M4' else None
            rows.append(results_row('RetailRocket', 'M4' if train else 'Popularity', seed if train else None,
                                    r['best_epoch'] if train else None, train, r['validation'], aggregate(r['test'])))
    for dataset, report in (('Taobao', taobao['split_events']), ('RetailRocket', retail_manifest['sample'])):
        if set(report) != {'train', 'validation', 'test'} or any(not n for n in report.values()):
            raise ValueError(f'Incomplete split manifest for {dataset}')
    summary = []
    for dataset in ('Taobao', 'RetailRocket'):
        for model in ('Popularity', 'M4'):
            group = [row for row in rows if row['dataset'] == dataset and row['model'] == model]
            for split in ('validation', 'test'):
                query_counts = {r[f'{split}_queries'] for r in group}
                if len(query_counts) != 1:
                    raise ValueError(f'Different queries across seeds for {dataset} {model}')
                scores = {metric: [r[f'{split}_{metric}'] for r in group] for metric in METRICS}
                summary.append(dict(dataset=dataset, model=model, split=split, runs=len(group),
                                    queries=query_counts.pop(), **{k: mean(v) for k, v in scores.items()},
                                    ndcg20_sd=stdev(scores[METRICS[0]]) if len(group) > 1 else None))
    output.mkdir(exist_ok=True, parents=True)
    for name, records in [('theo_seed.csv', rows), ('tong_hop.csv', summary)]:
        with (output / name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = DictWriter(stream, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    counts = {'Taobao': taobao['split_events'], 'RetailRocket': retail_manifest['sample']}
    payload = dict(clean_events=counts, runs=rows, summary=summary)
    (output / 'tong_hop.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# Kết quả thực nghiệm toàn bộ dữ liệu sạch', '',
             '| Nguồn | Train | Validation | Test | Tổng |', '|---|---:|---:|---:|---:|']
    for dataset, c in counts.items():
        lines.append(f"| {dataset} | {c['train']:,} | {c['validation']:,} | {c['test']:,} | {sum(c.values()):,} |")
    lines += ['', 'Taobao chia 6/1/2 ngày theo UTC+8. RetailRocket chia 95/14/28 ngày theo UTC. '
              'Mỗi nguồn có danh mục Train riêng. Validation chọn epoch theo NDCG@20. '
              'Test giữ cố định trọng số và chỉ cập nhật lịch sử sau khi chấm từng ngày.', '',
              '| Nguồn | Mô hình | Tập | Truy vấn | NDCG@20 | SD theo seed | Recall@20 | HR@20 |',
              '|---|---|---|---:|---:|---:|---:|---:|']
    for row in summary:
        sd = f"{row['ndcg20_sd']:.6f}" if row['ndcg20_sd'] is not None else '—'
        lines.append(f"| {row['dataset']} | {row['model']} | {row['split']} | {row['queries']:,} | "
                     f"{row['NDCG@20']:.6f} | {sd} | {row['Recall@20']:.6f} | {row['HR@20']:.6f} |")
    lines += ['', '### Diễn giải', '']
    for dataset in counts:
        test = {r['model']: r['NDCG@20'] for r in summary if r['dataset'] == dataset and r['split'] == 'test'}
        lines.append(f"- {dataset}. Chênh lệch NDCG@20 Test của M4 so với Popularity là "
                     f"{test['M4'] - test['Popularity']:+.6f}.")
    lines += ['', 'M4 là mô hình tính điểm theo cặp người dùng–sản phẩm. Mỗi nguồn dùng ba seed 13, 42 và 73, '
              'tối đa hai epoch. Popularity là đối chứng xác định. Taobao tính đặc trưng và lấy mẫu âm theo '
              'phân vùng người dùng rồi gộp loss để cập nhật một lần mỗi ngày Train. '
              'Thời gian huấn luyện ở bảng theo seed của Taobao chỉ tính phần tối ưu trọng số sau khi tạo đặc trưng.', '',
              'Phạm vi kết quả này gồm M4 và Popularity. Các biến thể GNN M0–M3, M5–M8 và các ablation '
              'có giao thức thực nghiệm riêng. Hai nguồn cộng lại có 146 ngày quan sát.', '',
              'Xem [bảng theo seed](theo_seed.csv) và [bảng tổng hợp](tong_hop.csv).', '']
    (output / 'BAO_CAO_TOAN_BO.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    summarize(args.run, args.output)

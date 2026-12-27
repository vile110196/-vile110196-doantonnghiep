"""Full Taobao M4 and Popularity using bounded user partitions and one global catalog."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from .data import encode
from .intent import PairHistory
from .prepare import DAY, SPLITS, START
from .ranking import KS, metrics
from .run import save

SEEDS = (13, 42, 73)
EPOCHS = 2
SHARD_WIDTH = 20_000


def partition(source, work):
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest['users'] != 0 or manifest['sample'] != manifest['full']:
        raise ValueError('Expected the full Taobao Parquet export')
    expected = sum(manifest['sample'].values())
    marker = work / 'partition_manifest.json'
    provenance = dict(input=str(source), samples=expected, shard_width=SHARD_WIDTH)
    if marker.is_file():
        if json.loads(marker.read_text()) != provenance:
            raise ValueError('Existing user partitions refer to different data')
        return manifest
    files = [str(source / split / 'part_0000.parquet') for split in SPLITS]
    work.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        db.execute("SET threads=2; SET memory_limit='700MB'; SET preserve_insertion_order=false")
        db.execute('SET partitioned_write_max_open_files=8')
        db.execute('SET temp_directory = ?', [str(work / 'spill')])
        db.read_parquet(files[0]).create_view('train')
        db.read_parquet(files).create_view('events')
        db.execute('COPY (SELECT DISTINCT item_id FROM train ORDER BY item_id) TO ? (FORMAT PARQUET)',
                   [str(work / 'items.parquet')])
        count = db.execute(f'''COPY (SELECT user_id::INTEGER AS user_id, item_id::INTEGER AS item_id,
            (timestamp-{START})::INTEGER AS seconds,
            CASE behavior WHEN 'pv' THEN 0 WHEN 'fav' THEN 1 WHEN 'cart' THEN 2 WHEN 'buy' THEN 3
                 ELSE -1 END::TINYINT AS behavior,
            user_id // {SHARD_WIDTH} AS shard FROM events)
            TO ? (FORMAT PARQUET, PARTITION_BY (shard))''', [str(work / 'shards')]).fetchall()[0][0]
    if count != expected:
        raise ValueError(f'Expected {expected} events, found {count}')
    save(marker, provenance)
    return manifest


def window_rows(shard, items):
    table = pq.read_table(shard, columns=['user_id', 'item_id', 'seconds', 'behavior'], use_threads=False)
    raw_user, raw_item, stamp, behavior = (column.to_numpy() for column in table.columns)
    if not ((stamp >= 0) & (stamp < 9 * DAY) & (behavior >= 0) & (raw_user > 0)).all():
        raise ValueError(f'Invalid event in {shard}')
    days = stamp // DAY
    users = np.unique(raw_user[days < 6])
    user = encode(users, raw_user) if len(users) else np.full(len(days), -1)
    item = encode(items, raw_item)
    if ((days < 6) & ((item < 0) | (user < 0))).any():
        raise ValueError('An event in Train is outside the Train vocabulary')
    for day in range(9):
        valid = days == day
        eligible = valid & (user >= 0) & (item >= 0)
        edges = torch.from_numpy(np.stack([user[eligible], item[eligible], behavior[eligible],
                                           stamp[eligible]], axis=1))
        # Raw IDs retain distinct out-of-catalog purchase targets in the denominator.
        is_buy = valid & (behavior == 3)
        labels = np.unique(np.stack([raw_user[is_buy], raw_item[is_buy], user[is_buy], item[is_buy]], axis=1), axis=0)
        yield day, int(valid.sum()), len(users), edges, labels


def local_pair_features(history, features, keys):
    idx = torch.searchsorted(history.keys, keys).clamp_max(len(history.keys) - 1)
    return features[idx] * (history.keys[idx] == keys)[:, None]


def sampled_features(history, targets, all_edges, generators):
    u, item = targets[:, 0], targets[:, 1]
    keys = history.keys
    width = history.items
    excluded = (all_edges[:, 0] * width + all_edges[:, 1]).unique(sorted=True)

    def is_positive(key):
        idx = torch.searchsorted(excluded, key).clamp_max(len(excluded) - 1)
        return excluded[idx] == key

    if torch.bincount(excluded // width).max() >= width:
        raise ValueError('A user has no eligible negative item')
    if not len(keys):
        return [np.zeros((len(u), 8), dtype=np.float32) for _ in generators]
    recency = torch.exp((history.last - history.end) / 86400) * (history.last >= 0)
    features = torch.cat([history.freq.log1p(), recency], 1)
    positive = local_pair_features(history, features, u * width + item)
    lo, hi = history.offset[u], history.offset[u + 1]
    result = []
    for rng in generators:
        negative = torch.randint(width, (len(u),), generator=rng)
        bad = is_positive(u * width + negative)
        while bad.any():
            negative[bad] = torch.randint(width, (int(bad.sum()),), generator=rng)
            bad = is_positive(u * width + negative)
        idx = lo + (torch.rand(len(u), generator=rng) * (hi - lo)).long()
        proposed = keys[idx.clamp_max(len(keys) - 1)]
        hard = (lo < hi) & ~is_positive(proposed) & (torch.rand(len(u), generator=rng) < .5)
        choice = torch.where(hard, proposed % width, negative)
        result.append((positive - local_pair_features(history, features, u * width + choice)).numpy())
    return result


def cache_queries(history, labels):
    if not len(labels):
        return {}
    _, first = np.unique(labels[:, 0], return_index=True)
    user = labels[first, 2]
    lo = history.offset[user.clip(min=0)].numpy() if history.users else np.zeros(len(user), dtype=int)
    hi = history.offset[user.clip(min=0) + 1].numpy() if history.users else lo
    sizes = np.where(user >= 0, hi - lo, 0)
    offsets = np.r_[0, sizes.cumsum()]
    ids = np.arange(offsets[-1]) + np.repeat(lo - offsets[:-1], sizes)
    freq = history.freq[ids]
    last = history.last[ids]
    features = torch.cat([freq.log1p(), torch.exp((last - history.end) / 86400) * (last >= 0)], 1)
    return dict(offsets=offsets, items=(history.keys[ids] % history.items).numpy().astype(np.int32),
                features=features.numpy(), targets=labels[:, 3].astype(np.int32),
                target_offsets=np.r_[first, len(labels)], warm=user >= 0)


def cache_features(work, items, manifest):
    cache = work / 'cache'
    cache.mkdir(exist_ok=False)
    pop_days = np.zeros((8, len(items)), dtype=np.int64)
    day_rows = np.zeros(9, dtype=np.int64)
    shards = sorted((work / 'shards').glob('shard=*'), key=lambda p: int(p.name.split('=')[1]))
    for shard in shards:
        sid = int(shard.name.split('=')[1])
        generators = [torch.Generator().manual_seed(seed + 1009 * sid + 104729 * epoch)
                      for seed in SEEDS for epoch in range(EPOCHS)]
        arrays = {}
        for day, n, users, edges, labels in window_rows(shard, items):
            day_rows[day] += n
            if day == 0:
                history = PairHistory(users, len(items))
                history.reset()
            if 0 < day < 6:
                buys = edges[edges[:, 2] == 3]
                if len(buys):
                    for j, values in enumerate(sampled_features(history, buys, edges, generators)):
                        arrays[f'train_{day}_{j}'] = values
            if day >= 6:
                for name, value in cache_queries(history, labels).items():
                    arrays[f'day_{day}_{name}'] = value
            if day < 8:
                np.add.at(pop_days[day], edges[:, 1].numpy(), 1)
                history.advance(edges, day * DAY, (day + 1) * DAY)
        np.savez(cache / f'{sid:03d}.npz', **arrays)
        if sid % 5 == 0:
            print('Cached Taobao user partition', sid, flush=True)
    actual = {name: int(day_rows[a:b].sum()) for name, (a, b) in SPLITS.items()}
    if actual != manifest['sample']:
        raise ValueError(f'Split counts differ from the clean export: {actual}')
    np.save(cache / 'pop.npy', np.cumsum(pop_days, axis=0)[5:])
    save(cache / 'complete.json', dict(daily=day_rows.tolist(), splits=actual, partitions=len(shards)))


def fit_weights(caches):
    runs = []
    for s, seed in enumerate(SEEDS):
        weights = PairHistory(0, 0).weights
        optimizer = torch.optim.Adam([weights], lr=.003, weight_decay=1e-5)
        for epoch in range(EPOCHS):
            started = perf_counter()
            losses, pairs = [], 0
            for day in range(1, 6):
                name = f'train_{day}_{s * EPOCHS + epoch}'
                batches = []
                for path in caches:
                    with np.load(path) as data:
                        if name in data:
                            batches.append(torch.from_numpy(data[name]))
                count = sum(len(batch) for batch in batches)
                if not count:
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss_total = 0.
                for batch in batches:
                    loss = F.softplus(-(batch @ weights)).sum() / count
                    loss.backward()
                    loss_total += loss.item()
                torch.nn.utils.clip_grad_norm_([weights], 5, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss_total)
                pairs += count
            if not losses:
                raise ValueError('No purchase pairs for M4')
            runs.append(dict(seed=seed, epoch=epoch + 1, loss=float(np.mean(losses)),
                             purchase_pairs=pairs, optimizer_steps=len(losses),
                             train_seconds=perf_counter() - started, weights=weights.detach().tolist()))
            print('Fit M4', seed, 'epoch', epoch + 1, 'loss', runs[-1]['loss'], flush=True)
    return runs


class Evaluation:
    def __init__(self, names):
        self.totals = {name: {} for name in names}
        self.counts = {'all': 0, 'warm': 0, 'cold': 0}
        self.targets = self.known = 0

    def observe(self, targets, warm, rankings):
        # OOV targets are distinct by raw item ID even though their encodings are all -1.
        truth = {int(item) for item in targets if item >= 0}
        truth.update(-j - 1 for j in range(len(targets) - len(truth)))
        group = 'warm' if warm else 'cold'
        self.counts['all'] += 1
        self.counts[group] += 1
        self.targets += len(truth)
        self.known += sum(item >= 0 for item in truth)
        for name, ranking in rankings.items():
            scores = {key: value for k in KS for key, value in metrics(ranking, truth, k).items()}
            totals = self.totals[name]
            for metric, value in scores.items():
                for cohort in ('all', group):
                    key = cohort, metric
                    totals[key] = totals.get(key, 0.) + value

    def report(self):
        return {name: dict(queries=self.counts['all'], targets=self.targets, known=self.known,
                           target_coverage=self.known / self.targets,
                           **{metric: value / self.counts['all']
                              for (group, metric), value in totals.items() if group == 'all'},
                           groups={group: dict(queries=self.counts[group], **{
                               metric: value / self.counts[group]
                               for (cohort, metric), value in totals.items() if cohort == group})
                               for group in ('warm', 'cold')})
                for name, totals in self.totals.items()}


def score_day(caches, counts, day, models):
    order = np.argsort(-counts, kind='stable')
    fallback = torch.from_numpy(counts).float().log1p().numpy() * np.float32(1e-6)
    weights = torch.tensor(list(models.values()), dtype=torch.float32)
    # A seen item has at least one nonzero count. This bound permits backfilling
    # only after sorting the seen items while preserving exact full-catalog Top-K.
    if not float(weights.min()) * np.log(2) > float(fallback.max()):
        raise ValueError('Weights do not guarantee exact popularity backfill')
    top_popular = order[:max(KS)].tolist()
    aggregate = Evaluation(['popularity', *models])
    for shard in caches:
        prefix = f'day_{day}_'
        with np.load(shard) as data:
            if prefix + 'targets' not in data:
                continue
            starts, items, features, targets, target_starts, warm = (
                data[prefix + column] for column in
                ('offsets', 'items', 'features', 'targets', 'target_offsets', 'warm'))
        scores = (torch.from_numpy(features) @ weights.T).numpy() + fallback[items, None]
        for i, target in enumerate(warm):
            lo, hi = starts[i:i + 2]
            a, b = target_starts[i:i + 2]
            seen = items[lo:hi]
            rankings = {'popularity': top_popular}
            if not len(seen):
                rankings.update(dict.fromkeys(models, top_popular))
            else:
                append = []
                if len(seen) < max(KS):
                    seen_set = set(seen.tolist())
                    candidates = order[:len(seen) + max(KS)].tolist()
                    append = [item for item in candidates if item not in seen_set][:max(KS) - len(seen)]
                local = np.argsort(-scores[lo:hi], axis=0, kind='stable')[:max(KS)]
                for j, name in enumerate(models):
                    rankings[name] = seen[local[:, j]].tolist() + append
            aggregate.observe(targets[a:b], target, rankings)
    print('Evaluated Taobao day', day, 'queries', aggregate.counts['all'], flush=True)
    return aggregate.report()


def execute(source, output, work):
    torch.set_num_threads(2)
    source = source.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'report.json').exists():
        raise FileExistsError(output / 'report.json')
    manifest = partition(source, work)
    items = pq.read_table(work / 'items.parquet', columns=['item_id']).column(0).to_numpy()
    cache = work / 'cache'
    if not (cache / 'complete.json').is_file():
        cache_features(work, items, manifest)
    layout = json.loads((cache / 'complete.json').read_text())
    paths = sorted(cache.glob('*.npz'))
    pop = np.load(cache / 'pop.npy')
    if len(paths) != layout['partitions'] or layout['splits'] != manifest['sample']:
        raise ValueError('Incomplete event-feature cache')
    weights = fit_weights(paths)
    all_models = {f"M4_{run['seed']}_epoch{run['epoch']}": run['weights'] for run in weights}
    validation = score_day(paths, pop[0], 6, all_models)
    selected = {}
    for seed in SEEDS:
        prefix = f'M4_{seed}_'
        name = max((key for key in all_models if key.startswith(prefix)),
                   key=lambda key: validation[key]['NDCG@20'])
        selected[name] = all_models[name]
    save(output / 'validation.json', dict(training=weights, validation=validation, selected=list(selected)))
    test = {day: score_day(paths, pop[day - 6], day, selected) for day in (7, 8)}
    report = dict(dataset='Taobao', data=str(source), source_sha256=manifest['sha256'],
                  split_events=layout['splits'], day_events=layout['daily'], catalog=len(items),
                  seeds=SEEDS, num_epochs=EPOCHS, history_window_hours=24,
                  train_sampling='One uniform negative excluding all current-window user positives, with up to 50% replacement by eligible prior pairs. Deterministic independent random streams by user shard, seed and epoch.',
                  selection_metric='NDCG@20', training=weights, validation=validation,
                  selected=list(selected), test=test)
    save(output / 'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Full Taobao Parquet output from datn.prepare')
    parser.add_argument('output', type=Path)
    parser.add_argument('--work', type=Path, required=True, help='Location for user partitions and feature cache')
    args = parser.parse_args()
    execute(args.source, args.output, args.work)

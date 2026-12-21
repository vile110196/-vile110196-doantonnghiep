"""Train-only vocabularies, explicit OOV and half-open time buckets."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .prepare import START, DAY, SPLITS, BEHAVIORS


def encode(vocab, values):
    idx = np.searchsorted(vocab, values)
    return np.where(vocab[idx.clip(max=len(vocab)-1)] == values, idx, -1)


class Dataset:
    def __init__(self, root, hours, drop=()):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.start = self.manifest.get("origin_utc",START)
        self.splits = {name:tuple(bounds) for name,bounds in
                       self.manifest.get("split_days",SPLITS).items()}
        bounds = [self.splits[name] for name in ("train","validation","test")]
        if bounds[0][0]!=0 or any(lo>=hi for lo,hi in bounds) or (
                bounds[0][1]!=bounds[1][0] or bounds[1][1]!=bounds[2][0]):
            raise ValueError("Need contiguous chronological Train, Validation and Test ranges")
        self.train_days = self.splits["train"][1]
        self.horizon_seconds = self.splits["test"][1]*DAY
        self.width = hours * 3600
        self.per_day = 24 // hours
        self.drop = drop
        self.windows = {}
        self.load("train")
        self.load("validation")

    def load(self, name):
        path = self.root / name / "part_0000.parquet"
        frame = pq.read_table(path)
        u, i, c, b, t = [frame[col].to_numpy() for col in
                         ("user_id","item_id","category_id","behavior","timestamp")]
        lo, hi = self.splits[name]
        if (len(t) != self.manifest["sample"][name] or
                not ((t >= self.start+lo*DAY) & (t < self.start+hi*DAY)).all()):
            raise ValueError("Unexpected split size or boundary")
        if name == "train":
            self.users = np.unique(u)
            pairs, counts = np.unique(np.stack([i,c],1), axis=0, return_counts=True)
            ordered = pairs[np.lexsort((pairs[:,1], -counts, pairs[:,0]))]
            self.items, first = np.unique(ordered[:,0], return_index=True)
            self.categories, self.cat = np.unique(ordered[first,1], return_inverse=True)
            self.conflicts = int((np.unique(pairs[:,0], return_counts=True)[1]>1).sum())
            if len(self.items) < 2:
                raise ValueError("Need at least two items")
        codes = np.full(len(b), -1, dtype=np.int64)
        for k, label in enumerate(BEHAVIORS):
            codes[b == label] = k
        if (codes < 0).any():
            raise ValueError("Invalid behavior")
        rows = np.stack([encode(self.users,u), encode(self.items,i), codes, t-self.start, u, i], axis=1)
        rows = rows[np.lexsort((i,codes,u,t))]
        offsets = np.searchsorted(rows[:,3], np.arange(lo*self.per_day, hi*self.per_day+1)*self.width)
        for k,(a,z) in enumerate(zip(offsets,offsets[1:]),lo*self.per_day):
            self.windows[k] = torch.from_numpy(rows[a:z].copy()).long()

    def edges(self, k):
        rows = self.windows[k][:,:4]
        mask = (rows[:,:2] >= 0).all(1)
        for code in self.drop:
            mask &= rows[:,2] != code
        return rows[mask]

    def labels(self, day):
        rows = torch.cat([self.windows[k] for k in range(day*self.per_day,(day+1)*self.per_day)])
        labels = {}
        for u,i,b,_,raw_u,raw_i in rows[rows[:,2]==3].tolist():
            labels.setdefault((raw_u,u), {})[raw_i] = i
        return labels

"""Validation-only scoring probes on frozen checkpoints. No changes to training or Test."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import torch
from torch.nn.functional import normalize

from .data import Dataset
from .diagnose import score, write_csv
from .ranking import replay, stable_top
from .run import build


@torch.no_grad()
def probe(root,output,names):
    torch.set_num_threads(2)
    protocol = json.loads((root/"protocol.json").read_text())
    p = protocol["args"]
    d = Dataset(p["data"],p["hours"])
    if d.manifest!=protocol["source"] or p["drop"]:
        raise ValueError("Unexpected input for full 5k probe")
    labels = d.labels(6)
    users = torch.tensor([u for raw,u in labels])
    truths = [set(t) for t in labels.values()]
    rows = []
    for name in names:
        for seed in p["seeds"]:
            folder = root/f"{name}_{seed}"
            cfg = argparse.Namespace(**p,model=name,seed=seed)
            m = build(d,cfg)
            m.load_state_dict(torch.load(folder/"best.pt",map_location="cpu",weights_only=True))
            replay(m,d,6)
            u,i = m.vectors()
            u = u[users]*m.q[3]
            modes = {"dot":(u,i), "cosine":(normalize(u),normalize(i)),
                     "center":(u-m.vectors()[0].mean(0)*m.q[3],i-i.mean(0))}
            # Use all Train users for the centroid, never the set of Validation buyers.
            for mode,(q,items) in modes.items():
                top = []
                size = max(1,min(p["batch"],2000000//len(items)))
                for chunk in q.split(size):
                    top.extend(stable_top(chunk @ items.T,50)[:,:20].tolist())
                freq = Counter(i for seq in top for i in seq)
                metrics = [score(d.items[seq].tolist(),truth) for seq,truth in zip(top,truths)]
                n = len(q)
                cosine = (normalize(q).sum(0).square().sum().item()-n)/(n*(n-1))
                row = dict(model=name,seed=seed,method=mode,unique_items=len(freq),
                           max_users=max(freq.values()),avg_user_cosine=cosine,
                           **{k:mean(r[k] for r in metrics) for k in metrics[0]})
                if mode=="dot":
                    val = json.loads((folder/"report.json").read_text())["validation"]
                    if abs(row["NDCG@20"]-val["NDCG@20"])>1e-10:
                        raise ValueError("Reference score does not match")
                rows.append(row)
                print(name,seed,mode,row["NDCG@20"],row["max_users"],flush=True)
            write_csv(output,rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("names",nargs="+")
    a = parser.parse_args()
    probe(a.root,a.output,a.names)

"""Replay a selected checkpoint and recommend at the beginning of Validation."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
import torch

from .data import Dataset
from .prepare import BEHAVIORS
from .ranking import replay, recommend
from .run import build, parser


@torch.no_grad()
def restore(folder, data_path=None):
    protocol = json.loads((folder.parent/"protocol.json").read_text())
    report = json.loads((folder/"report.json").read_text())
    cfg = parser().parse_args(["data","out"])
    vars(cfg).update(report["config"])
    cfg.device = "cpu"
    d = Dataset(data_path or cfg.data,cfg.hours,[BEHAVIORS.index(b) for b in cfg.drop])
    if d.manifest["sha256"] != protocol["source"]["sha256"]:
        raise ValueError("Source mismatch")
    with np.load(folder.parent/"mapping.npz") as mapping:
        for name in mapping.files:
            if not np.array_equal(mapping[name],getattr(d,name)):
                raise ValueError("Mapping mismatch")
    m = build(d,cfg)
    m.load_state_dict(torch.load(folder/"best.pt",weights_only=True,map_location="cpu"))
    return m,d


@torch.no_grad()
def predict(folder, data_path=None, user=None, k=10,day=None):
    m,d = restore(folder,data_path)
    cfg = m.cfg
    day = d.train_days if day is None else day
    first_test,last_test = d.splits["test"]
    if not d.train_days<=day<last_test:
        raise ValueError(f"Supported day offsets: {d.train_days} to {last_test-1}")
    if day>first_test and not cfg.frozen:
        d.load("test")
    history_day = d.train_days if cfg.frozen else day
    replay(m,d,history_day)
    if user is None:
        user = int(d.users[0])
    uid = int(np.searchsorted(d.users,user))
    if uid>=len(d.users) or d.users[uid]!=user:
        uid = -1
    rows,_ = recommend(m,d,[(user,uid)],history_day)
    history = []
    for window in range(history_day*d.per_day):
        edges = d.edges(window)
        for _,i,b,t in edges[edges[:,0]==uid].tolist():
            history.append(dict(day=t//86400,item=int(d.items[i]),behavior=BEHAVIORS[b]))
    zone = timezone.utc if "origin_utc" in d.manifest else timezone(timedelta(hours=8))
    cutoff = datetime.fromtimestamp(d.start+day*86400,tz=zone).isoformat()
    return dict(user=user,model=cfg.model,cutoff=cutoff,
                fallback=uid<0,items=d.items[rows[0][1][:k]].tolist(),history=history)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--data")
    p.add_argument("--user",type=int)
    p.add_argument("--day",type=int,help="Zero-based day offset. Defaults to the first Validation day.")
    p.add_argument("-k",type=int,choices=range(1,51),default=10)
    args = p.parse_args()
    torch.set_num_threads(2)
    result = predict(args.folder,args.data,args.user,args.k,args.day)
    result.pop("history")
    print(json.dumps(result,indent=2))

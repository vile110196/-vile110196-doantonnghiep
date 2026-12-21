"""Aggregate independent runs only if their query sets and catalog match."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def compare(roots,output,split,reference):
    groups = {}
    protocol = read(roots[0]/"protocol.json")
    with np.load(roots[0]/"mapping.npz") as mapping:
        expected = {k:mapping[k] for k in mapping.files}
    queries = None
    for root in roots:
        info = read(root/"protocol.json")
        if info["source"]["sha256"]!=protocol["source"]["sha256"]:
            raise ValueError("Different source")
        for field in ("origin_utc","split_days"):
            if info["source"].get(field)!=protocol["source"].get(field):
                raise ValueError("Different chronological ranges")
        with np.load(root/"mapping.npz") as mapping:
            if not all(np.array_equal(v,mapping[k]) for k,v in expected.items()):
                raise ValueError("Different catalog")
        for path in sorted(root.glob("*/report.json")):
            report = read(path)
            cfg = report["config"]
            if cfg["frozen"]!=protocol["args"]["frozen"]:
                raise ValueError("Frozen and rolling evaluation must be reported separately")
            tag = f"{root.name}/{cfg['model']}"
            runs = groups.setdefault(tag,{})
            if cfg["seed"] in runs:
                raise ValueError(f"Duplicate {tag}")
            files = ["validation"] if split=="validation" else [
                f"day{day['day']}" for day in report["test"]]
            records = [(day,row) for day in files for row in read(path.parent/f"{day}_queries.json")]
            keys = [(day,r.get("day"),r["user"],r["targets"],r["known"]) for day,r in records]
            if queries is None:
                queries = keys
            if keys!=queries:
                raise ValueError("Query mismatch")
            runs[cfg["seed"]] = {k:mean(r[k] for _,r in records) for k in records[0][1] if "@" in k}
    base = groups[reference]
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run","split","queries","metric","mean","sd","delta_vs_"+reference,
                         *[f"seed{s}" for s in sorted(base)]])
        for tag,runs in groups.items():
            if set(runs)!=set(base):
                raise ValueError("Seeds do not match")
            for key in next(iter(base.values())):
                values = [runs[s][key] for s in sorted(base)]
                delta = mean(runs[s][key]-base[s][key] for s in base)
                writer.writerow([tag,split,len(queries),key,mean(values),
                                 stdev(values) if len(values)>1 else "",delta,*values])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roots",nargs="+",type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--reference",required=True,help="folder/model")
    p.add_argument("--split",choices=["test","validation"],default="validation")
    args = p.parse_args()
    compare(args.roots,args.output,args.split,args.reference)

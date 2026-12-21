"""Audit external results and publish aggregate CPU and sensitivity evidence."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import shutil

import duckdb
import numpy as np

from .audit5k import paired_interval, validate
from .diagnose import write_csv
from .prepare import DAY
from .retailrocket import ORIGINS
from .sensitivity import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs"
EVIDENCE = ROOT/"evidence"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def publish_graph_scale():
    rows = []
    for n in (5,20,50):
        folder = OUT/f"scale_m0_{n}k"
        protocol = read(folder/"protocol.json")
        run = read(folder/"M0_13"/"report.json")
        assert protocol["users"]==n*1000 and run["config"]["dim"]==8
        assert len(run["log"])==1 and run["log"][0]["optimizer"]["steps"]==6
        val = run["validation"]
        rows.append(dict(users=protocol["users"],items=protocol["items"],
            train_events=protocol["source"]["sample"]["train"],
            train_seconds=run["log"][0]["train_seconds"], predict_seconds=val["seconds"],
            peak_mib=run["process_peak_bytes"]/2**20, queries=val["queries"], coverage=val["target_coverage"],
            ndcg20=val["NDCG@20"], dimension=8, epochs=1, seed=13))
    write_csv(EVIDENCE/"scale_m0.csv",rows)


def split_truth(data, manifest):
    """Label sets and history membership computed separately from Dataset."""
    origin = manifest["origin_utc"]
    catalog = set()
    history = defaultdict(set)
    truths,groups = {},{}
    with duckdb.connect() as db:
        db.execute("SET threads=1")
        for split in ("train","validation","test"):
            db.read_parquet(str(data/split/"part_0000.parquet")).create_view("events",replace=True)
            n,first,last = db.execute("SELECT count(*),min(timestamp),max(timestamp) FROM events").fetchone()
            a,b = {"train":(0,6),"validation":(6,7),"test":(7,9)}[split]
            assert n==manifest["sample"][split] and origin+a*DAY<=first<=last<origin+b*DAY
            for day in range(a,b):
                start,end = origin+day*DAY,origin+(day+1)*DAY
                if day>=6:
                    target = defaultdict(set)
                    for u,i in db.execute("""SELECT DISTINCT user_id,item_id FROM events
                                           WHERE behavior='buy' AND timestamp>=? AND timestamp<?""",
                                          [start,end]).fetchall():
                        target[u].add(i)
                    truths[day] = dict(target)
                    groups[day] = {u:("repeat" if items.intersection(history[u]) else
                                     "discovery" if items.intersection(catalog) else "outside_catalog")
                                   for u,items in target.items()}
                pairs = db.execute("""SELECT DISTINCT user_id,item_id FROM events
                                     WHERE timestamp>=? AND timestamp<?""",[start,end]).fetchall()
                for u,i in pairs:
                    if day<6:
                        catalog.add(i)
                    if i in catalog:
                        history[u].add(i)
    return truths,groups,catalog


def publish_retailrocket():
    rows,slices,intervals,protocols = [],[],[],[]
    labels = {6:"validation",7:"day7",8:"day8"}
    for date in ORIGINS:
        folder = OUT/f"rr_{date}"
        protocol = read(folder/"protocol.json")
        assert protocol["args"]["models"]==["M4","M0","M8"]
        assert protocol["args"]["seeds"]==[13,42,73] and protocol["args"]["test"]
        data = ROOT/"data"/"retailrocket"/date
        manifest = read(data/"manifest.json")
        assert protocol["source"]==manifest
        protocols.append(protocol)
        truth,groups,catalog = split_truth(data,manifest)
        with np.load(folder/"mapping.npz") as mapping:
            assert catalog==set(mapping["items"].tolist())
        vectors = defaultdict(lambda:defaultdict(list))
        for model in protocol["args"]["models"]:
            for seed in protocol["args"]["seeds"]:
                run = folder/f"{model}_{seed}"
                r = read(run/"report.json")
                best = max(r["log"],key=lambda e:e["validation"]["NDCG@20"])
                assert best["epoch"]==r["best_epoch"]
                assert (run/"best.pt").stat().st_size>0
                for day,summary in enumerate([r["validation"],*r["test"]],6):
                    split = labels[day]
                    records = read(run/(split+"_queries.json"))
                    validate(records,truth[day],catalog,summary)
                    rows.append(dict(origin=date,users=protocol["users"],items=protocol["items"],
                        model=model,seed=seed,split=split,best_epoch=r["best_epoch"],queries=len(records),
                        targets=summary["targets"],known=summary["known"],ndcg20=summary["NDCG@20"],
                        recall20=summary["Recall@20"],hr20=summary["HR@20"]))
                    for group in ("repeat","discovery","outside_catalog"):
                        points = [x["NDCG@20"] for x in records if groups[day][x["user"]]==group]
                        slices.append(dict(origin=date,model=model,seed=seed,split=split,group=group,
                                           queries=len(points),ndcg20=mean(points) if points else None))
                    if day>6:
                        for x in records:
                            vectors[model][split,x["user"]].append(x["NDCG@20"])
        intervals.extend(dict(origin=date,**row) for row in paired_interval(vectors,"M4"))
    folder = EVIDENCE/"retailrocket"
    folder.mkdir(exist_ok=True)
    write_csv(folder/"daily.csv",rows)
    write_csv(folder/"slices.csv",slices)
    write_csv(folder/"paired.csv",intervals)
    (folder/"protocols.json").write_text(json.dumps(protocols,indent=2),encoding="utf8")
    print("Audited RetailRocket:",len(rows)//3,"runs,",sum(row["queries"] for row in rows),"query observations")


def publish_sensitivity():
    root = OUT/"sensitivity5k"
    path = root/"paired.csv"
    with path.open(encoding="utf8",newline="") as source:
        rows = [row for row in csv.DictReader(source) if row["metric"]=="NDCG@20"]
    assert len(rows)==len(VARIANTS) and all(r["split"]=="validation" for r in rows)
    folder = EVIDENCE/"sensitivity5k"
    folder.mkdir(exist_ok=True)
    for name in ("paired.csv","resources.csv"):
        shutil.copyfile(root/name,folder/name)


if __name__=="__main__":
    publish_graph_scale()
    publish_retailrocket()
    publish_sensitivity()

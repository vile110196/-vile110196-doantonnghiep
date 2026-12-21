"""Check the locked 5k matrix and summarize daily and query-level evidence."""
import argparse
import json
import math
from collections import Counter, defaultdict
from statistics import mean
from pathlib import Path

import numpy as np
import duckdb

from .diagnose import load_validation, score, write_csv

MODELS = ("popularity","mf","lightgcn","mbgcn","tgn","M0","M1","M2","M3")
SEEDS = (13,42,73)
DAYS = ("validation","day7","day8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(test,msg):
    if not test:
        raise ValueError(msg)


def actual(data):
    result = defaultdict(lambda: defaultdict(set))
    with duckdb.connect() as db:
        db.execute("SET threads=1")
        for split in ("validation","test"):
            db.read_parquet(str(data/split/"part_0000.parquet")).create_view("events",replace=True)
            for u,i,day in db.execute("""SELECT DISTINCT user_id,item_id,
                    (timestamp-1511539200)//86400 FROM events WHERE behavior='buy' """).fetchall():
                result[DAYS[day-6]][u].add(i)
    return result


def validate(records,truth,items,report):
    require(len(records)==report["queries"]==len(truth),"query count")
    require({r["user"] for r in records}==set(truth),"user set")
    for r in records:
        t = truth[r["user"]]
        require(set(r["targets"])==t and r["known"]==len(t.intersection(items)),"ground truth")
        top = set(r["top20"])
        require(len(top)==20 and top<=items,"invalid top20")
        for key,v in score(r["top20"],t).items():
            require(math.isclose(v,r[key],abs_tol=1e-12),key)
    for k in ("NDCG@20","HR@20","Recall@20"):
        require(math.isclose(mean(r[k] for r in records),report[k],abs_tol=1e-12),"metric mismatch")


def profile(records,hist):
    overlap = cart = 0
    users_with_seen = 0
    counts = Counter()
    slices = defaultdict(list)
    for r in records:
        prior = hist[r["user"]]
        seen = set(r["top20"]).intersection(prior)
        counts.update(r["top20"])
        overlap += len(seen)
        users_with_seen += bool(seen)
        cart += sum(prior[i][2] for i in seen)
        group = "repeat" if set(r["targets"]).intersection(prior) else "discovery" if r["known"] else "oov"
        slices[group].append(r["NDCG@20"])
    return dict(unique_items=len(counts),most_common_count=counts.most_common(1)[0][1],
                seen_slots=overlap,cart_slots=cart,users_with_seen=users_with_seen,
                repeat_queries=len(slices["repeat"]),repeat_ndcg=mean(slices["repeat"]),
                discovery_queries=len(slices["discovery"]),discovery_ndcg=mean(slices["discovery"]))


def paired_interval(values,reference="M0"):
    # Resample users as clusters across both days. Treat the 3 seeds as fixed paired runs.
    keys = list(values[reference])
    users,inv = np.unique([u for d,u in keys],return_inverse=True)
    weights = np.bincount(inv)
    means = {name:np.array([mean(table[k]) for k in keys]) for name,table in values.items()}
    rng = np.random.default_rng(2026)
    boot = rng.integers(0,len(users),size=(2000,len(users)),dtype=np.int32)
    denom = weights[boot].sum(axis=1)
    rows = []
    for name,vector in means.items():
        diff = vector-means[reference]
        sums = np.bincount(inv,weights=diff)
        low,high = np.quantile(sums[boot].sum(axis=1)/denom,[.025,.975])
        rows.append(dict(model=name,unique_users=len(users),queries=len(keys),delta=float(diff.mean()),
                         lower=low,upper=high))
    return rows


def audit(data,root,out,partial=False):
    out.mkdir(parents=True,exist_ok=True)
    protocol = read(root/"protocol.json")
    require(protocol["source"]==read(data/"manifest.json"),"source changed")
    require(protocol["users"]==5000,"wrong cohort")
    with np.load(root/"mapping.npz") as mapping:
        items = set(mapping["items"].tolist())
    _,hist,freq,_ = load_validation(data)
    require(items==set(freq),"train catalog mismatch")
    truth = actual(data)
    daily,profiles,training = [],[],[]
    values = defaultdict(lambda:defaultdict(list))
    for model in protocol["args"]["models"]:
        for seed in protocol["args"]["seeds"]:
            folder = root/f"{model}_{seed}"
            if partial and not (folder/"report.json").exists():
                continue
            report = read(folder/"report.json")
            cfg = report["config"]
            expected = dict(protocol["args"],model=model,seed=seed)
            if model in ("M7","M8"):
                expected["location"] = "both"
            require(cfg==expected,"configuration mismatch")
            require((folder/"best.pt").stat().st_size>0,"checkpoint missing")
            log = report["log"]
            best = max(log,key=lambda e:e["validation"]["NDCG@20"])
            require(best["epoch"]==report["best_epoch"] and best["validation"]==report["validation"],
                    "validation selection")
            require(all(math.isfinite(e["loss"]) for e in log),"invalid loss")
            training.append(dict(model=model,seed=seed,epochs=len(log),best_epoch=best["epoch"],
                                 loss_start=log[0]["loss"],loss_end=log[-1]["loss"],
                                 optimizer_steps=sum((e.get("optimizer") or {}).get(
                                     "steps",int(model!="popularity")) for e in log),
                                 train_seconds=sum(e["train_seconds"] for e in log),
                                 process_peak_bytes=report["process_peak_bytes"]))
            for day,summary in zip(DAYS,[report["validation"],*report["test"]],strict=True):
                records = read(folder/(day+"_queries.json"))
                validate(records,truth[day],items,summary)
                daily.append(dict(model=model,seed=seed,split=day,queries=len(records),
                                  known=summary["known"],targets=summary["targets"],
                                  hits=sum(r["HR@20"] for r in records),seconds=summary["seconds"],
                                  **{k:v for k,v in summary.items() if "@" in k}))
                if day=="validation":
                    profiles.append(dict(model=model,seed=seed,**profile(records,hist)))
                else:
                    for r in records:
                        values[model][day,r["user"]].append(r["NDCG@20"])
    write_csv(out/"daily.csv",daily)
    write_csv(out/"training.csv",training)
    write_csv(out/"validation_profile.csv",profiles)
    if not partial:
        write_csv(out/"paired_vs_M0.csv",paired_interval(values))
        if "M4" in values:
            write_csv(out/"paired_vs_M4.csv",paired_interval(values,"M4"))
    print("Verified",len(training),"runs and",sum(d["queries"] for d in daily),"queries")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for key in ("data","root","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--partial",action="store_true")
    a = p.parse_args()
    audit(a.data,a.root,a.out,a.partial)

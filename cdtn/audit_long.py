"""Verify long-calendar checkpoints, labels and NDCG/Recall/HR@20."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import math
from pathlib import Path
from statistics import mean

import duckdb
import numpy as np

from .audit5k import paired_interval, validate
from .compare import read
from .diagnose import write_csv
from .prepare import DAY


def truth_by_day(db,path,origin,first,last):
    db.read_parquet(str(path)).create_view("events",replace=True)
    truths = {day:defaultdict(set) for day in range(first,last)}
    for u,i,d in db.execute("""
        SELECT DISTINCT user_id,item_id,(timestamp-?)//86400 AS day
        FROM events WHERE behavior='buy'
        """,[origin]).fetchall():
        truths[d][u].add(i)
    return {d:dict(q) for d,q in truths.items() if q}


def audit(run,data,out):
    manifest = read(data/"manifest.json")
    protocol = read(run/"protocol.json")
    if manifest!=protocol["source"] or "split_days" not in manifest:
        raise ValueError("Wrong dataset or long-calendar manifest")
    origin = manifest["origin_utc"]
    out.mkdir(parents=True,exist_ok=True)
    with np.load(run/"mapping.npz") as mapping:
        catalog = set(mapping["items"].tolist())
        users = set(mapping["users"].tolist())
    splits = ("validation","test")
    daily,summary,slices,weeks = [],[],[],[]
    with duckdb.connect() as db:
        db.execute("SET threads=1")
        db.read_parquet(str(data/"train"/"part_0000.parquet")).create_view("train")
        [(train_users,train_items)] = db.execute(
            "SELECT count(DISTINCT user_id),count(DISTINCT item_id) FROM train").fetchall()
        assert train_users==len(users) and train_items==len(catalog)
        truths = {s:truth_by_day(db,data/s/"part_0000.parquet",origin,*manifest["split_days"][s])
                  for s in splits}
    for model in protocol["args"]["models"]:
        for seed in protocol["args"]["seeds"]:
            folder = run/f"{model}_{seed}"
            result = read(folder/"report.json")
            assert (folder/"best.pt").stat().st_size>0
            assert result["best_epoch"]==max(result["log"],key=lambda e:e["validation"]["NDCG@20"])["epoch"]
            all_val = read(folder/"validation_queries.json")
            for mode in splits:
                validation = result["validation"]
                results = validation.get("daily",[validation]) if mode=="validation" else result["test"]
                expected = truths[mode]
                assert [r["day"] for r in results]==list(sorted(expected))
                query_records = []
                split_start = manifest["split_days"][mode][0]
                by_week = defaultdict(list)
                for record in results:
                    day = record["day"]
                    week_start = split_start+7*((day-split_start)//7)
                    by_week[week_start].append(record)
                    queries = ([r for r in all_val if r.get("day",day)==day] if mode=="validation"
                               else read(folder/f"day{day}_queries.json"))
                    validate(queries,expected[day],catalog,record)
                    daily.append(dict(model=model,seed=seed,split=mode,
                                      date_utc=datetime.fromtimestamp(origin+day*DAY,timezone.utc).date().isoformat(),
                                      queries=record["queries"],targets=record["targets"],
                                      known_targets=record["known"],ndcg20=record["NDCG@20"],
                                      recall20=record["Recall@20"],hr20=record["HR@20"]))
                    query_records.extend(queries)
                for week,records in sorted(by_week.items()):
                    n = sum(r["queries"] for r in records)
                    weeks.append(dict(model=model,seed=seed,split=mode,
                        from_utc=datetime.fromtimestamp(origin+week*DAY,timezone.utc).date().isoformat(),
                        queries=n,days_scored=len(records),
                        ndcg20=sum(r["queries"]*r["NDCG@20"] for r in records)/n,
                        recall20=sum(r["queries"]*r["Recall@20"] for r in records)/n,
                        hr20=sum(r["queries"]*r["HR@20"] for r in records)/n))
                score = mean(r["NDCG@20"] for r in query_records)
                if mode=="validation":
                    assert math.isclose(score,result["validation"]["NDCG@20"],abs_tol=1e-12)
                summary.append(dict(model=model,seed=seed,split=mode,days=len(results),
                                    queries=len(query_records),cold_users_queries=sum(
                                        r["user"] not in users for r in query_records),
                                    targets=sum(len(r["targets"]) for r in query_records),
                                    known_targets=sum(r["known"] for r in query_records),
                                    ndcg20=score,recall20=mean(r["Recall@20"] for r in query_records),
                                    hr20=mean(r["HR@20"] for r in query_records)))
                for known,group in ((True,"in_train"),(False,"outside_train")):
                    rows = [r for r in query_records if (r["user"] in users)==known]
                    if rows:
                        slices.append(dict(model=model,seed=seed,split=mode,group=group,
                                           queries=len(rows),ndcg20=mean(r["NDCG@20"] for r in rows),
                                           recall20=mean(r["Recall@20"] for r in rows),
                                           hr20=mean(r["HR@20"] for r in rows)))
    write_csv(out/"by_day.csv",daily)
    write_csv(out/"summary.csv",summary)
    write_csv(out/"user_slices.csv",slices)
    write_csv(out/"by_week.csv",weeks)
    print("Verified",sum(row["queries"] for row in summary),"query observations")


def compare_to_popularity(run,reference,out):
    protocol = read(run/"protocol.json")
    control = read(reference/"protocol.json")
    if (protocol["source"]!=control["source"] or
            any(protocol["args"][key]!=control["args"][key] for key in ("frozen","hours","drop")) or
            control["args"]["models"]!=["popularity"] or len(control["args"]["seeds"])!=1):
        raise ValueError("Need the matching chronological Popularity control")
    vectors = defaultdict(lambda:defaultdict(list))
    expected = None
    for root,settings in ((reference,control),(run,protocol)):
        for model in settings["args"]["models"]:
            for seed in settings["args"]["seeds"]:
                folder = root/f"{model}_{seed}"
                report = read(folder/"report.json")
                matched = {}
                for day in report["test"]:
                    d = day["day"]
                    for row in read(folder/f"day{d}_queries.json"):
                        key = d,row["user"]
                        matched[key] = row["targets"]
                        vectors[model][key].append(row["NDCG@20"])
                if expected is None:
                    expected = matched
                elif matched!=expected:
                    raise ValueError("Test queries differ")
    write_csv(out/"paired_vs_popularity.csv",paired_interval(vectors,"popularity"))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("run","data","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--reference",type=Path)
    a = p.parse_args()
    audit(a.run,a.data,a.output)
    if a.reference is not None:
        compare_to_popularity(a.run,a.reference,a.output)

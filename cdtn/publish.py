"""Publish aggregate evidence for the extended experiment without query identifiers."""
import csv
import json
import shutil
from pathlib import Path

from .diagnose import write_csv
from .suite import PAIRS


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def publish(root):
    evidence = root/"evidence"
    outputs = root/"outputs"
    full5k = evidence/"full5k"
    full5k.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(outputs/"full5k"/"summary.json",full5k/"summary.json")
    phase2 = evidence/"phase2"
    phase2.mkdir(exist_ok=True)
    for name in ("summary.json","protocol.json"):
        shutil.copyfile(outputs/"phase2"/name,phase2/name)
    scale = []
    for n,folder in [(5,"scale5k_m4"),(20,"scale20k"),(50,"scale50k")]:
        run = outputs/folder
        protocol = read(run/"protocol.json")
        report = read(run/"M4_13"/"report.json")
        validation = report["validation"]
        assert protocol["users"]==n*1000 and protocol["args"]["seeds"]==[13]
        scale.append(dict(users=protocol["users"],items=protocol["items"],
            train_events=protocol["source"]["sample"]["train"],prepare_seconds=protocol["source"]["elapsed"],
            train_seconds=report["log"][0]["train_seconds"],predict_seconds=validation["seconds"],
            peak_mib=report["process_peak_bytes"]/2**20,queries=validation["queries"],
            coverage=validation["target_coverage"],ndcg20=validation["NDCG@20"]))
    write_csv(evidence/"scale_m4.csv",scale)

    out = evidence/"ablation5k"
    out.mkdir(exist_ok=True)
    for name,(model,variants) in PAIRS.items():
        group = outputs/"ablation5k"/name
        for variant in variants:
            run = group/variant
            p = read(run/"protocol.json")
            assert p["users"]==5000 and p["args"]["models"]==[model]
            assert p["args"]["seeds"]==[13,42,73] and p["args"]["epochs"]==1 and not p["args"]["test"]
            for seed in p["args"]["seeds"]:
                r = read(run/f"{model}_{seed}"/"report.json")
                assert len(r["log"])==1 and r["validation"]["queries"]==712
        merged = group/"paired.csv"
        with merged.open(encoding="utf8",newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["metric"]=="NDCG@20"]
        assert len(rows)==len(variants)
        shutil.copyfile(merged,out/f"{name}.csv")
    print("Published scale benchmark and",sum(len(variants) for _,variants in PAIRS.values()),"ablation variants")


if __name__=="__main__":
    publish(Path(__file__).resolve().parents[1])

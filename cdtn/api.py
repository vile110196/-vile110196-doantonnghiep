"""Local, read-only demo. Run from tamb with python -m cdtn.api."""
import csv
from collections import defaultdict
import json
import threading
from functools import lru_cache
from pathlib import Path
from statistics import mean

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
import torch

from .demo import predict

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT/"dashboard"
app = FastAPI(title="TAMB-DGNN • Taobao")
app.state.data_root = ROOT/"data"/"5k"
app.state.output_root = ROOT/"outputs"
lock = threading.Lock()


def available():
    runs = {}
    for phase in ["full5k","phase2"]:
        for f in sorted((app.state.output_root/phase).glob("*/report.json")):
            if (f.parent/"best.pt").is_file():
                runs[phase+"/"+f.parent.name] = f.parent
    return runs


def csv_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def external_metrics():
    matrix = csv_rows(ROOT/"evidence/repro_e2e/retailrocket/scoreboard.csv")
    if matrix:
        return [dict(origin="137 ngày · Test 28 ngày",model=row["model"],
                     queries=int(row["queries"]),ndcg=float(row["NDCG@20"]))
                for row in matrix if row["split"]=="test"]
    by_seed = defaultdict(list)
    for row in csv_rows(ROOT/"evidence/retailrocket/daily.csv"):
        if row["split"]!="validation":
            by_seed[row["origin"],row["model"],row["seed"]].append(row)
    group = defaultdict(list)
    for (origin,model,_),days in sorted(by_seed.items()):
        n = sum(int(row["queries"]) for row in days)
        score = sum(float(row["ndcg20"])*int(row["queries"]) for row in days)/n
        group[origin,model,n].append(score)
    return [dict(origin=origin,model=model,queries=n,ndcg=mean(scores))
            for (origin,model,n),scores in group.items()]


@app.get("/api/results")
def results():
    results = {}
    for phase in ["full5k","phase2"]:
        path = app.state.output_root/phase/"summary.json"
        if not path.exists() and app.state.output_root == ROOT/"outputs":
            path = ROOT/"evidence"/phase/"summary.json"
        if path.exists():
            results[phase] = json.loads(path.read_text(encoding="utf8"))
    ablation = []
    published = ROOT/"evidence"/"ablation5k"
    paths = sorted(published.glob("*.csv"))
    cohort = "5.000 · 3 seed"
    if not paths:
        paths = [ROOT/"evidence"/(group+".csv") for group in ["base","decay","windows","memory","reader"]]
        cohort = "500 · 1 seed"
    for path in paths:
        ablation.extend(dict(group=path.stem,variant=r["run"],ndcg=float(r["mean"]),cohort=cohort)
                        for r in csv_rows(path) if r["metric"]=="NDCG@20")
    scale = []
    for model in ("M0","M4"):
        for row in csv_rows(ROOT/"evidence"/f"scale_{model.lower()}.csv"):
            scale.append(dict(model=model,**row))
    return dict(runs=list(available()),metrics=results,ablation=ablation,
                external=external_metrics(),scale=scale)


@lru_cache(maxsize=48)
def _recommend(folder,data_root,user,k,day):
    return predict(folder,data_root,user,k,day)


@app.get("/api/recommend")
def recommend(run:str="phase2/M4_13",user:int=Query(138,ge=1,le=2147483647),
              k:int=Query(10,ge=1,le=50),day:int=Query(6,ge=6,le=8)):
    folder = available().get(run)
    if folder is None:
        raise HTTPException(404,"Không tìm thấy checkpoint cục bộ")
    with lock:
        torch.set_num_threads(2)
        return _recommend(folder,app.state.data_root,user,k,day)


@app.get("/")
def home():
    return FileResponse(STATIC/"index.html")


@app.get("/assets/{name}")
def assets(name:str):
    files={"app.js":STATIC/"app.js","style.css":STATIC/"style.css",
           "react.js":STATIC/"node_modules/react/umd/react.production.min.js",
           "dom.js":STATIC/"node_modules/react-dom/umd/react-dom.production.min.js"}
    if name not in files or not files[name].is_file():
        raise HTTPException(404,"Thiếu tài nguyên. Chạy npm ci --prefix dashboard")
    return FileResponse(files[name])


if __name__=="__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=app.state.data_root)
    parser.add_argument("--outputs",type=Path,default=app.state.output_root)
    parser.add_argument("--port",type=int,default=8765)
    args = parser.parse_args()
    app.state.data_root = args.data.resolve()
    app.state.output_root = args.outputs.resolve()
    uvicorn.run(app,host="127.0.0.1",port=args.port)

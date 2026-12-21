"""Run and audit the full RetailRocket 95/14/28 comparison."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

import numpy as np

from .audit5k import paired_interval
from .audit_long import audit
from .compare import read
from .diagnose import write_csv

BASELINES = ("popularity","mf","lightgcn","mbgcn","tgn")
VARIANTS = tuple(f"M{i}" for i in range(9))
MODELS = (*BASELINES,*VARIANTS)
SEEDS = (13,42,73)
SPLITS = {"train":[0,95],"validation":[95,109],"test":[109,137]}
DATES = ("2015-05-04","2015-08-07","2015-08-21","2015-09-18")


def schedule(model):
    return "epoch" if model in BASELINES else "snapshot"


def data_manifest(data):
    manifest = read(data/"manifest.json")
    if (manifest.get("split_days")!=SPLITS or manifest.get("start_date")!=DATES[0] or
            manifest.get("dataset")!="RetailRocket" or manifest.get("selection") is not None):
        raise ValueError("Expected the complete RetailRocket 95/14/28 protocol")
    if any(r["multiplicity_mismatched_keys"] for r in manifest["reports"].values()):
        raise ValueError("Data failed verification")
    return manifest


def train(data,root,models):
    data_manifest(data)
    failures = []
    for model in models:
        output = root/model
        resume = ["--resume"] if (output/"protocol.json").is_file() else []
        cmd = [sys.executable,"-u","-m","cdtn.run",data.as_posix(),output.as_posix(),
               "--models",model,"--update",schedule(model),"--seeds",*map(str,SEEDS),
               "--epochs","2","--dim","8","--batch","65536","--test",*resume]
        print("RetailRocket matrix:",model,flush=True)
        result = subprocess.run(cmd,check=False)
        if result.returncode:
            failures.append((model,result.returncode))
    if failures:
        raise SystemExit(f"Failed workers: {failures}")


def csv_rows(path):
    with path.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def report_markdown(scores,pairs):
    label = dict(mf="BPR-MF",lightgcn="LightGCN",mbgcn="MBGCN rút gọn",tgn="TGN-style",
                 popularity="Popularity")
    def name(model):
        return label.get(model,model)
    def fmt(value):
        return f"{value:.6f}".replace(".",",")
    val = {r["model"]:r for r in scores if r["split"]=="validation"}
    test = sorted((r for r in scores if r["split"]=="test"),key=lambda r:-r["NDCG@20"])
    best_val = max(val.values(),key=lambda r:r["NDCG@20"])
    rows = [
        "# So sánh M0–M8 và baseline trên RetailRocket",
        "",
        "Train 95 ngày, Validation 14 ngày và Test 28 ngày. Toàn bộ mô hình dùng cùng danh mục Train "
        "với 204.130 sản phẩm. Test có 2.396 truy vấn người–ngày của 2.156 người, trong đó "
        "2.051 truy vấn thuộc người chưa có trong Train. Cả 14 mô hình có kết quả với seed 13, 42 và 73.",
        "",
        "| Mô hình | NDCG@20 Validation | NDCG@20 Test ± SD | Recall@20 Test | HR@20 Test |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in test:
        m = r["model"]
        rows.append(f"| {name(m)} | {fmt(val[m]['NDCG@20'])} | "
                    f"{fmt(r['NDCG@20'])} ± {fmt(r['NDCG@20_sd'])} | "
                    f"{fmt(r['Recall@20'])} | {fmt(r['HR@20'])} |")
    highest = test[0]
    rows.extend([
        "",
        f"{name(best_val['model'])} đứng đầu Validation. {name(highest['model'])} có NDCG@20 Test "
        f"cao nhất trong các lượt đã chạy, đạt {fmt(highest['NDCG@20'])}. "
        "Xếp hạng Test mô tả kết quả sau khi đã chọn checkpoint bằng Validation.",
        "",
        "## Giao thức",
        "",
        "- Embedding 8 chiều cho mô hình có embedding, một lớp, một head, cửa sổ 24 giờ, "
        "learning rate 0,003 và tối đa hai epoch. M4 học điểm theo cặp. Popularity dùng độ phổ biến từ tiền tố.",
        "- M0–M8 dùng lịch cập nhật theo snapshot. Baseline học dùng lịch cập nhật theo epoch của mã gốc. "
        "Đây là phép so sánh dưới ngân sách CPU đã định, với khả năng hội tụ khác nhau giữa các mô hình.",
        "- Bộ nhớ được nạp từ sự kiện trước mốc dự đoán. Chấm mỗi ngày rồi mới đưa ngày đó vào lịch sử. "
        "Giữ trọng số cố định khi chấm. Đích ngoài danh mục vẫn tính vào mẫu số. "
        "Người ngoài Train dùng cùng quy tắc dự phòng theo độ phổ biến.",
        "- MBGCN là bản rút gọn và TGN-style là đối chứng dựa trên sự kiện của dự án. "
        "Các bậc tự do này và thời gian huấn luyện ngắn giới hạn kết luận về kiến trúc.",
        "- Log tài nguyên đo theo tiến trình. Một số mô hình chạy song song, vì vậy thời gian trong ma trận "
        "phản ánh lượt chạy thực tế với tải máy tại thời điểm đo.",
        "",
        "## Khoảng bất định ghép cặp trên Test",
        "",
        "Chênh lệch NDCG@20 dùng trung bình qua ba seed cố định, bootstrap 2.000 lần theo cụm người dùng. "
        "Mỗi lần lấy lại toàn bộ ngày chấm của người được chọn. Khoảng 95% có tính thăm dò và chưa hiệu chỉnh đa so sánh.",
        "",
        "| Đối chiếu | Chênh lệch | Cận dưới | Cận trên |",
        "|---|---:|---:|---:|",
    ])
    for p in pairs:
        if (p["model"],p["reference"]) in (("M4","popularity"),("M8","M4"),("M1","M0"),("M3","M0")):
            rows.append(f"| {name(p['model'])} − {name(p['reference'])} | {fmt(p['delta'])} | "
                        f"{fmt(p['lower'])} | {fmt(p['upper'])} |")
    rows.extend(["","Xem các tệp kế bên để lấy kết quả từng seed, từng tuần, nhóm người dùng và log tài nguyên.",""])
    return "\n".join(rows)


def audit_matrix(data,root,out):
    manifest = data_manifest(data)
    out.mkdir(parents=True,exist_ok=True)
    metric_rows, grouped_rows, weeks, resources, reports = [],[],[],[],[]
    vectors = defaultdict(lambda:defaultdict(list))
    expected = None
    shared_settings = None
    with np.load(root/"popularity"/"mapping.npz") as mapping:
        vocab = {k:mapping[k] for k in mapping.files}
    for model in MODELS:
        folder = root/model
        p = read(folder/"protocol.json")
        cfg = p["args"]
        shared = {key:value for key,value in cfg.items() if key not in ("out","update","models")}
        if shared_settings is None:
            shared_settings = shared
        elif shared_settings!=shared:
            raise ValueError(f"Non-model settings changed: {model}")
        if (p["source"]!=manifest or tuple(cfg["seeds"])!=SEEDS or cfg["models"]!=[model] or
                cfg["epochs"]!=2 or cfg["dim"]!=8 or cfg["hours"]!=24 or cfg["drop"] or
                cfg["frozen"] or not cfg["test"] or cfg["update"]!=schedule(model)):
            raise ValueError(f"Different training or evaluation protocol: {model}")
        with np.load(folder/"mapping.npz") as mapping:
            if not all(np.array_equal(v,mapping[k]) for k,v in vocab.items()):
                raise ValueError(f"Different Train catalog: {model}")
        audited = out/"audit"/model
        audit(folder,data,audited)
        metric_rows.extend(csv_rows(audited/"summary.csv"))
        grouped_rows.extend(csv_rows(audited/"user_slices.csv"))
        weeks.extend(csv_rows(audited/"by_week.csv"))
        for seed in SEEDS:
            run = folder/f"{model}_{seed}"
            report = read(run/"report.json")
            reports.append(report)
            log = report["log"]
            resources.append(dict(model=model,seed=seed,epochs=len(log),best_epoch=report["best_epoch"],
                                  train_seconds=sum(row["train_seconds"] for row in log),
                                  optimizer_steps=sum((row.get("optimizer") or {}).get(
                                      "steps",int(model!="popularity")) for row in log),
                                  peak_mib=(report["process_peak_bytes"] or 0)/2**20))
            truth = {}
            for day in report["test"]:
                for row in read(run/f"day{day['day']}_queries.json"):
                    key = day["day"],row["user"]
                    truth[key] = set(row["targets"])
                    vectors[model][key].append(row["NDCG@20"])
            if expected is None:
                expected = truth
            elif expected!=truth:
                raise ValueError(f"Different Test predictions universe: {model} seed {seed}")
    write_csv(out/"by_seed.csv",metric_rows)
    write_csv(out/"by_week.csv",weeks)
    write_csv(out/"by_user_group.csv",grouped_rows)
    write_csv(out/"resources.csv",resources)
    pairs = []
    for base in ("popularity","M0","M4"):
        pairs.extend(dict(reference=base,**r) for r in paired_interval(vectors,base) if r["model"]!=base)
    write_csv(out/"paired_test.csv",pairs)

    # Confirm displayed means using both per-day metrics and independent audit.
    from .run import summarize
    summary = summarize(reports)
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    scores = []
    for split in ("validation","test"):
        for model in MODELS:
            row = dict(split=split,model=model,seeds=len(SEEDS))
            audit_rows = [s for s in metric_rows if s["split"]==split and s["model"]==model]
            row["queries"] = int(audit_rows[0]["queries"])
            for metric in ("NDCG@10","NDCG@20","NDCG@50","Recall@20","HR@20"):
                stat = summary[model][split][metric]
                row[metric] = stat["mean"]
                row[metric+"_sd"] = stat["std"]
            assert math.isclose(row["NDCG@20"],mean(float(s["ndcg20"]) for s in audit_rows),abs_tol=1e-12)
            scores.append(row)
    write_csv(out/"scoreboard.csv",scores)
    (out/"BAO_CAO_MA_TRAN.md").write_text(report_markdown(scores,pairs),encoding="utf8")
    print("Verified",len(reports),"runs and",len(expected),"shared Test queries",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command",choices=["train","audit"])
    p.add_argument("data",type=Path)
    p.add_argument("run_root",type=Path)
    p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    p.add_argument("--evidence",type=Path,default=Path("evidence/retailrocket_137d/matrix"))
    a = p.parse_args()
    if a.command=="train":
        train(a.data,a.run_root,a.models)
    else:
        audit_matrix(a.data,a.run_root,a.evidence)

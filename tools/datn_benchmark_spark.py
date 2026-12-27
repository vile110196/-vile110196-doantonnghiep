"""Repeat a baseline/optimized PySpark export on identical Taobao input and audit every output."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
from statistics import mean, median, stdev
import subprocess
import sys
import tempfile
from threading import Event, Thread

import duckdb
import psutil

from datn.prepare import DAY, SPLITS, START, VALID, spark_export

COLUMNS = dict(user_id="BIGINT", item_id="BIGINT", category_id="BIGINT",
               behavior="VARCHAR", timestamp="BIGINT")


def csv_view(db, path):
    db.read_csv(str(path), header=False, columns=COLUMNS, delimiter=",").create_view("raw")


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare_export(raw, parquet):
    with duckdb.connect() as db:
        db.execute("SET threads=2; SET memory_limit='400MB'; SET preserve_insertion_order=false")
        csv_view(db, raw)
        db.read_parquet(str(parquet / "*.parquet")).create_view("actual")
        bounds = " ".join(f"WHEN timestamp < {START + end * DAY} THEN '{name}'"
                          for name, (_, end) in SPLITS.items())
        rows = db.execute(f"""SELECT part, sum(expected), sum(actual), sum(abs(expected-actual)) FROM (
            SELECT user_id, item_id, category_id, behavior, timestamp,
                   CASE {bounds} ELSE 'outside' END part,
                   count(*) FILTER (WHERE source=0) expected, count(*) FILTER (WHERE source=1) actual
            FROM (SELECT *, 0 source FROM raw WHERE {VALID}
                  UNION ALL SELECT *, 1 source FROM actual) GROUP BY ALL
            ) GROUP BY part ORDER BY part""").fetchall()
    if {row[0] for row in rows} != set(SPLITS) or any(r[1] != r[2] or r[3] for r in rows):
        raise ValueError(f"Spark export differs from the filtered CSV: {rows}")
    return {name: int(expected) for name, expected, _, _ in rows}


def worker(raw, output, variant, heap):
    process = psutil.Process()
    stop = Event()
    peak = 0

    def sample_memory():
        nonlocal peak
        while not stop.is_set():
            rss = 0
            for child in [process, *process.children(recursive=True)]:
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            peak = max(peak, rss)
            stop.wait(.1)

    monitor = Thread(target=sample_memory, daemon=True)
    monitor.start()
    profile = {}
    try:
        spark_export(raw, output / "parquet", variant=variant, profile=profile, driver_memory=heap)
    finally:
        stop.set()
        monitor.join()
    profile["peak_tree_rss_mib"] = peak / (2 ** 20)
    (output / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")


def benchmark(raw, output, modulo, repeats, heap):
    if modulo < 1 or repeats < 2:
        raise ValueError("Use a positive sampling modulo and repeat at least twice")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with tempfile.TemporaryDirectory(prefix="work_", dir=output) as work:
        work = Path(work)
        sample = raw
        if modulo != 1:
            sample = work / "input.csv"
            with duckdb.connect() as db:
                db.execute("SET threads=2; SET memory_limit='400MB'")
                csv_view(db, raw)
                db.execute(f"COPY (SELECT * FROM raw WHERE user_id % {modulo} = 0) TO ? (HEADER false)",
                           [str(sample)])
        dataset = dict(raw_sha256=file_sha256(raw), input_sha256=file_sha256(sample), input_bytes=sample.stat().st_size,
                       user_modulo=modulo, repeats=repeats, spark_master="local[2]", driver_heap=heap,
                       python=platform.python_version(), os=platform.platform(), logical_cores=psutil.cpu_count(),
                       physical_memory_mib=psutil.virtual_memory().total / 2**20)
        (output / "config.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")
        for run in range(1, repeats + 1):
            order = ("baseline", "optimized") if run % 2 else ("optimized", "baseline")
            for variant in order:
                print(f"Benchmark {run}/{repeats}: {variant}", flush=True)
                with tempfile.TemporaryDirectory(prefix=f"{variant}_", dir=work) as attempt:
                    attempt = Path(attempt)
                    subprocess.run([sys.executable, "-u", "-m", "tools.datn_benchmark_spark", str(sample), str(attempt),
                                    "--worker", variant, "--heap", heap], check=True)
                    row = json.loads((attempt / "profile.json").read_text(encoding="utf-8"))
                    split_counts = compare_export(sample, attempt / "parquet")
                    if sum(split_counts.values()) != row["clean_rows"]:
                        raise ValueError("The audited row count differs from Spark")
                    rows.append(dict(run=run, **row, **split_counts, multiset_mismatch=0))
                    write_reports(output, dataset, rows)
    return rows


def write_reports(output, dataset, rows):
    with (output / "runs.csv").open("w", encoding="utf-8", newline="") as stream:
        keys = [key for key in rows[0] if key != "behavior"]
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    stages = ("inspect_seconds", "export_seconds", "spark_total_seconds", "peak_tree_rss_mib", "parquet_files")
    summary = {}
    for variant in ("baseline", "optimized"):
        group = [r for r in rows if r["variant"] == variant]
        if group:
            summary[variant] = {key: dict(mean=mean(values), median=median(values),
                                          sd=stdev(values) if len(group) > 1 else None)
                                for key in stages if (values := [r[key] for r in group])}
    result = dict(config=dataset, runs=rows, summary=summary)
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--modulo", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--heap", default="512m")
    parser.add_argument("--worker", choices=("baseline", "optimized"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.raw, args.output, args.worker, args.heap)
    else:
        benchmark(args.raw.resolve(), args.output.resolve(), args.modulo, args.repeats, args.heap)

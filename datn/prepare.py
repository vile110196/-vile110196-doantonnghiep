"""Audit the raw file, split by time, then sample users exclusively from Train."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import duckdb

START = 1511539200
DAY = 86400
BEHAVIORS = ("pv", "fav", "cart", "buy")
SPLITS = {"train": (0, 6), "validation": (6, 7), "test": (7, 9)}
EXPECTED = [100150807, 61795767, 10859436, 27440028]
SCHEMA = "user_id BIGINT,item_id BIGINT,category_id BIGINT,behavior STRING,timestamp BIGINT"
VALID = f"""user_id > 0 AND item_id > 0 AND category_id > 0
AND behavior IN ('pv','fav','cart','buy')
AND timestamp >= {START} AND timestamp < {START + 9 * DAY}"""


def _write_arrow_batches(clean, output, batches_per_file):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pyspark.sql.pandas.conversion import _load_from_socket, ArrowCollectSerializer

    output.mkdir()
    # Spark streams Arrow batches followed by order metadata. The timestamps
    # determine event order downstream, so the driver never needs a full collect.
    port, secret, server = clean._jdf.collectAsArrowToPython()
    writer = None
    index = 0
    try:
        for batch in _load_from_socket((port, secret), ArrowCollectSerializer()):
            if not isinstance(batch, pa.RecordBatch):
                continue
            if index % batches_per_file == 0:
                if writer is not None:
                    writer.close()
                writer = pq.ParquetWriter(output / f"part_{index // batches_per_file:05d}.parquet", batch.schema)
            writer.write_batch(batch)
            index += 1
            if index % 250 == 0:
                print("Parquet batches", index, flush=True)
    finally:
        try:
            if writer is not None:
                writer.close()
        finally:
            server.getResult()


def spark_export(raw, output, *, variant="baseline", profile=None, driver_memory=None):
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    if variant not in ("baseline", "optimized"):
        raise ValueError(f"Unknown Spark export variant: {variant}")
    if not os.environ.get("JAVA_HOME"):
        from jdk4py import JAVA_HOME
        os.environ["JAVA_HOME"] = str(JAVA_HOME)
    os.environ["PYSPARK_PYTHON"] = sys.executable
    started = time.perf_counter()
    builder = (SparkSession.builder.master("local[2]").appName("Taobao")
               .config("spark.sql.session.timeZone", "Asia/Shanghai")
               .config("spark.driver.maxResultSize", "6g")
               .config("spark.sql.files.maxPartitionBytes", "16777216")
               .config("spark.sql.execution.arrow.maxRecordsPerBatch", "65536")
               .config("spark.ui.showConsoleProgress", "false")
               .config("spark.ui.enabled", "false"))
    if driver_memory:
        builder = builder.config("spark.driver.memory", driver_memory)
    spark = builder.getOrCreate()
    startup = time.perf_counter() - started
    try:
        inspect_start = time.perf_counter()
        source = spark.read.schema(SCHEMA).option("mode", "FAILFAST").csv(raw.resolve().as_uri())
        clean = source.filter(VALID)
        if variant == "optimized":
            stats = source.groupBy(F.when(F.expr(VALID), F.col("behavior")).alias("behavior")).count().collect()
            n = sum(row["count"] for row in stats)
        else:
            n = source.count()
            stats = clean.groupBy("behavior").count().collect()
        behavior = {row["behavior"]: row["count"] for row in stats if row["behavior"] is not None}
        print("Clean behavior counts:", dict(sorted(behavior.items())), flush=True)
        inspect_seconds = time.perf_counter() - inspect_start

        export_start = time.perf_counter()
        use_arrow = sys.platform == "win32" and not os.environ.get("HADOOP_HOME")
        if use_arrow:
            _write_arrow_batches(clean, output, 8 if variant == "optimized" else 1)
        else:
            clean.write.parquet(output.resolve().as_uri())
        export_seconds = time.perf_counter() - export_start
        version = spark.version
    finally:
        spark.stop()
    if profile is not None:
        files = list(output.glob("*.parquet"))
        profile.update(spark_version=version, variant=variant, input_rows=n, clean_rows=sum(behavior.values()),
                       behavior=behavior, parquet_files=len(files), parquet_bytes=sum(p.stat().st_size for p in files),
                       startup_seconds=startup, inspect_seconds=inspect_seconds, export_seconds=export_seconds,
                       spark_total_seconds=time.perf_counter() - started, arrow_batches_per_file=(
                           (8 if variant == "optimized" else 1) if use_arrow else None))
    return n


def prepare(raw, out, users, engine="duckdb", strict=False, *, spark_variant="baseline"):
    started = time.perf_counter()
    if users < 0:
        raise ValueError("users must be nonnegative")
    out.mkdir(parents=True, exist_ok=False)
    if engine=="cache":
        source = json.loads((raw.parent/"manifest.json").read_text())
        if raw.name!="raw.parquet" or source["engine"]!="duckdb":
            raise ValueError("Expected raw.parquet produced by the DuckDB run")
        digest = source["sha256"]
    else:
        with raw.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with duckdb.connect() as db:
        db.execute("SET threads=3; SET memory_limit='2GB'; SET preserve_insertion_order=false")
        if engine == "spark":
            spark_export_path = out / "spark_clean"
            count = spark_export(raw, spark_export_path, variant=spark_variant)
            db.read_parquet(str(spark_export_path / "*.parquet")).create_view("events")
        elif engine=="cache":
            db.read_parquet(str(raw)).create_view("events")
            count = db.execute("SELECT count(*) FROM events").fetchone()[0]
        else:
            db.read_csv(str(raw), header=False, columns=dict(
                user_id="BIGINT", item_id="BIGINT", category_id="BIGINT",
                behavior="VARCHAR", timestamp="BIGINT"), delimiter=",").create_view("source")
            path = str(out / "raw.parquet")
            db.execute("COPY source TO ? (FORMAT PARQUET)", [path])
            db.read_parquet(path).create_view("events")
            count = db.execute("SELECT count(*) FROM events").fetchone()[0]
        db.execute(f"CREATE VIEW clean AS SELECT *, (timestamp-{START}) // {DAY} AS d FROM events WHERE {VALID}")
        rows = db.execute("SELECT d,behavior,count(*) FROM clean GROUP BY 1,2 ORDER BY 1,2").fetchall()
        counts = [count] + [sum(n for day, _, n in rows if a <= day < b) for a,b in SPLITS.values()]
        print(counts, flush=True)
        if strict and counts != EXPECTED:
            raise ValueError(f"Unexpected source or dates: {counts}")
        # Stable deterministic ordering independent of physical row order.
        limit = f"LIMIT {users}" if users else ""
        if users:
            db.execute(f"""CREATE TEMP TABLE cohort AS SELECT DISTINCT user_id FROM clean
                        WHERE d < 6 ORDER BY md5(user_id::VARCHAR), user_id {limit}""")
        sample = {}
        for name, (a, b) in SPLITS.items():
            folder = out / name
            folder.mkdir()
            join = "SEMI JOIN cohort USING(user_id)" if users else ""
            sql = f"SELECT * EXCLUDE(d) FROM clean {join} WHERE d >= {a} AND d < {b}"
            sample[name] = db.execute(f"COPY ({sql}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
                                      [str(folder / "part_0000.parquet")]).fetchone()[0]
        if not sample["train"]:
            raise ValueError("No training events")
        report = dict(sha256=digest, engine=engine, users=users, raw=count, daily=rows,
                      full=dict(zip(SPLITS, counts[1:])), sample=sample,
                      elapsed=time.perf_counter()-started)
        (out / "manifest.json").write_text(json.dumps(report, indent=2))
        print(sample)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--engine", choices=["spark", "duckdb", "cache"], default="duckdb")
    p.add_argument("--spark-variant", choices=("baseline", "optimized"), default="baseline",
                   help="Optimized combines inspection passes and groups Arrow batches into fewer files")
    p.add_argument("--users", type=int, default=5000, help="0 keeps all users including cold users")
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    if args.engine != "spark" and args.spark_variant != "baseline":
        p.error("--spark-variant optimized requires --engine spark")
    prepare(args.raw, args.output, args.users, args.engine, args.strict, spark_variant=args.spark_variant)

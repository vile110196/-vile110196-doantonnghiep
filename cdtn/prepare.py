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


def spark_export(raw, output):
    from pyspark.sql import SparkSession
    if not os.environ.get("JAVA_HOME"):
        from jdk4py import JAVA_HOME
        os.environ["JAVA_HOME"] = str(JAVA_HOME)
    os.environ["PYSPARK_PYTHON"] = sys.executable
    spark = (SparkSession.builder.master("local[2]").appName("Taobao")
             .config("spark.sql.session.timeZone", "Asia/Shanghai")
             .config("spark.driver.maxResultSize", "6g")
             .config("spark.sql.files.maxPartitionBytes","16777216")
             .config("spark.sql.execution.arrow.maxRecordsPerBatch","65536")
             .config("spark.ui.showConsoleProgress","false")
             .config("spark.ui.enabled", "false").getOrCreate())
    try:
        source = spark.read.schema(SCHEMA).option("mode", "FAILFAST").csv(raw.resolve().as_uri())
        n = source.count()
        clean = source.filter(VALID)
        clean.groupBy("behavior").count().show()
        if sys.platform == "win32" and not os.environ.get("HADOOP_HOME"):
            # Hadoop's local writer needs winutils. Bound Python memory per batch.
            import pyarrow as pa
            import pyarrow.parquet as pq
            from pyspark.sql.pandas.conversion import _load_from_socket, ArrowCollectSerializer
            output.mkdir()
            # Spark 3.5.6 streams Arrow batches then order metadata. Event order
            # is reconstructed from timestamps downstream, so no full collect.
            port, secret, server = clean._jdf.collectAsArrowToPython()
            try:
                stream = _load_from_socket((port,secret),ArrowCollectSerializer())
                index = 0
                for batch in stream:
                    if isinstance(batch,pa.RecordBatch):
                        pq.write_table(pa.Table.from_batches([batch]), output/f"part_{index:05d}.parquet")
                        index += 1
                        if index%250==0:
                            print("Parquet batches",index,flush=True)
            finally:
                server.getResult()
        else:
            clean.write.parquet(output.resolve().as_uri())
        return n
    finally:
        spark.stop()


def prepare(raw, out, users, engine="duckdb", strict=False):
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
            count = spark_export(raw, spark_export_path)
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
    p.add_argument("--users", type=int, default=5000, help="0 keeps all users including cold users")
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    prepare(args.raw, args.output, args.users, args.engine, args.strict)

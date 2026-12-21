"""Prepare two fixed nine-day chronological windows from RetailRocket events.csv."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import duckdb

from .prepare import DAY, SPLITS

SOURCE = "https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset"
ORIGINS = ("2015-07-06", "2015-09-07")
EXPECTED_ROWS = 2756101


def load_events(db,raw):
    with raw.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    source = db.read_csv(str(raw),header=True,
        columns=dict(timestamp="BIGINT",visitorid="BIGINT",event="VARCHAR",
                     itemid="BIGINT",transactionid="BIGINT"))
    source.create_view("rr_raw")
    count,bad = db.execute("""SELECT count(*),count(*) FILTER (
        WHERE timestamp IS NULL OR itemid IS NULL OR visitorid IS NULL OR
        event IS NULL OR event NOT IN ('view','addtocart','transaction')) FROM rr_raw""").fetchone()
    if count!=EXPECTED_ROWS or bad:
        raise ValueError(f"Unexpected RetailRocket events.csv: {count} rows, {bad} invalid")
    db.execute("""CREATE TEMP TABLE events AS
        SELECT visitorid AS user_id,itemid AS item_id,1::BIGINT AS category_id,
        CASE event WHEN 'view' THEN 'pv' WHEN 'addtocart' THEN 'cart' ELSE 'buy' END AS behavior,
        timestamp//1000 AS timestamp FROM rr_raw""")
    return digest,count


def prepare(raw, root, max_users=10000):
    if max_users<=0:
        raise ValueError("max_users must be positive")
    with duckdb.connect() as db:
        db.execute("SET threads=2; SET memory_limit='800MB'")
        digest,count = load_events(db,raw)
        # Both dates were fixed before examining model scores or labels.
        for origin in ORIGINS:
            start = int(datetime.fromisoformat(origin).replace(tzinfo=timezone.utc).timestamp())
            folder = root/origin
            folder.mkdir(parents=True,exist_ok=False)
            began = time.perf_counter()
            db.execute("""CREATE OR REPLACE TEMP TABLE cohort AS SELECT user_id FROM events
                WHERE timestamp>=? AND timestamp<? GROUP BY user_id HAVING count(*)>=3
                ORDER BY md5(user_id::VARCHAR),user_id LIMIT ?""",[start,start+6*DAY,max_users])
            users = db.execute("SELECT count(*) FROM cohort").fetchone()[0]
            counts = {}
            for split,(lo,hi) in SPLITS.items():
                split_dir = folder/split
                split_dir.mkdir()
                counts[split] = db.execute("""COPY (
                    SELECT * FROM events SEMI JOIN cohort USING(user_id)
                    WHERE timestamp>=? AND timestamp<?
                    ) TO ? (FORMAT PARQUET,COMPRESSION ZSTD)""",
                    [start+lo*DAY,start+hi*DAY,str(split_dir/"part_0000.parquet")]).fetchone()[0]
            manifest = dict(source=SOURCE,sha256=digest,dataset="RetailRocket",origin_utc=start,
                start_date=origin,timezone="UTC",raw=count,users=users,max_users=max_users,
                minimum_train_events=3,sample=counts,elapsed=time.perf_counter()-began)
            (folder/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
            print(origin,users,counts,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--max-users",type=int,default=10000)
    a = p.parse_args()
    prepare(a.raw,a.output,a.max_users)

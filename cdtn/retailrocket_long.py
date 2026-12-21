"""Publish audited month-scale chronological Parquet splits from RetailRocket."""
import argparse
from datetime import date
from datetime import datetime, timezone
import json
from pathlib import Path

import duckdb

from .prepare import DAY
from .retailrocket import SOURCE, load_events

DATES = ("2015-05-04","2015-08-07","2015-08-21","2015-09-18")
NAMES = ("train","validation","test")


def split_boundaries(dates):
    calendar = [date.fromisoformat(x) for x in dates]
    days = [(d-calendar[0]).days for d in calendar]
    if len(days)!=4 or any(a>=b for a,b in zip(days,days[1:])):
        raise ValueError("Choose four increasing UTC dates")
    origin = int(datetime.fromisoformat(dates[0]).replace(tzinfo=timezone.utc).timestamp())
    return origin,dict(zip(NAMES,zip(days,days[1:])))


def split_summary(db,relation):
    n,users,items,buy,queries,first,last = db.execute(f"""
        SELECT count(*),count(DISTINCT user_id),count(DISTINCT item_id),
        count(*) FILTER(WHERE behavior='buy'),
        count(DISTINCT (user_id,timestamp//{DAY})) FILTER(WHERE behavior='buy'),
        min(timestamp),max(timestamp) FROM {relation}
    """).fetchone()
    return dict(events=n,users=users,items=items,purchases=buy,purchase_user_days=queries,
                first_utc=iso(first),last_utc=iso(last))


def iso(seconds):
    return datetime.fromtimestamp(seconds,timezone.utc).isoformat() if seconds is not None else None


def export_set(db,root,common,cohort):
    root.mkdir(exist_ok=False)
    manifest = dict(common,selection=cohort)
    reports = {}
    samples = {}
    for name,(lo,hi) in common["split_days"].items():
        start = common["origin_utc"]+lo*DAY
        end = common["origin_utc"]+hi*DAY
        join = "SEMI JOIN cohort USING (user_id)" if cohort else ""
        db.execute(f"""CREATE OR REPLACE TEMP VIEW expected AS SELECT * FROM events {join}
                    WHERE timestamp>={start} AND timestamp<{end}""")
        folder = root/name
        folder.mkdir()
        path = str(folder/"part_0000.parquet")
        db.execute("COPY expected TO ? (FORMAT PARQUET,COMPRESSION ZSTD)",[path])
        db.read_parquet(path).create_view("exported",replace=True)
        counts = split_summary(db,"exported")
        mismatch = db.execute("""SELECT count(*) FROM (
            SELECT user_id,item_id,category_id,behavior,timestamp,sum(delta) AS balance
            FROM (SELECT *,1 AS delta FROM expected
                  UNION ALL SELECT *,-1 AS delta FROM exported)
            GROUP BY ALL HAVING sum(delta)<>0)""").fetchone()[0]
        if not counts["events"] or mismatch:
            raise RuntimeError(f"Invalid output for {name}: {counts['events']} events, {mismatch} discrepancies")
        reports[name] = dict(counts,days=hi-lo,from_utc=iso(start),until_utc=iso(end),
                             multiplicity_mismatched_keys=mismatch)
        samples[name] = counts["events"]
        print(root.name,name,counts["events"],counts["purchase_user_days"],flush=True)
    manifest.update(sample=samples,users=reports["train"]["users"],reports=reports)
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    return manifest


def prepare(raw, root, dates=DATES, max_users=10000, min_events=5):
    if min(max_users,min_events)<1:
        raise ValueError("User cap and minimum history must be positive")
    origin,bounds = split_boundaries(dates)
    root.mkdir(parents=True,exist_ok=False)
    with duckdb.connect() as db:
        db.execute("SET threads=2; SET memory_limit='950MB'; SET preserve_insertion_order=false")
        db.execute("SET temp_directory = ?",[str(root/".duckdb_tmp")])
        digest,count = load_events(db,raw)
        source = split_summary(db,"events")
        raw_start,raw_end = db.execute("SELECT min(timestamp),max(timestamp) FROM events").fetchone()
        first_complete = ((raw_start+DAY-1)//DAY)*DAY
        last_complete_end = (raw_end//DAY)*DAY
        if origin<first_complete or origin+bounds["test"][1]*DAY>last_complete_end:
            raise ValueError("Require complete days within the raw source coverage")
        common = dict(source=SOURCE,sha256=digest,dataset="RetailRocket",timezone="UTC",
                      origin_utc=origin,start_date=dates[0],split_days=bounds,raw=count,
                      raw_first_utc=source["first_utc"],raw_last_utc=source["last_utc"])
        full = export_set(db,root/"full",common,None)
        db.execute("""CREATE TEMP TABLE cohort AS SELECT user_id FROM events
            WHERE timestamp>=? AND timestamp<? GROUP BY user_id HAVING count(*)>=?
            ORDER BY md5(user_id::VARCHAR),user_id LIMIT ?""",
            [origin,origin+bounds["train"][1]*DAY,min_events,max_users])
        cohort = export_set(db,root/"sample",common,
                            dict(max_users=max_users,minimum_train_events=min_events,
                                 sort="md5(user_id), user_id",source="train_only"))
        return full,cohort


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--dates",nargs=4,default=DATES,metavar="UTC_DATE")
    p.add_argument("--max-users",type=int,default=10000)
    p.add_argument("--min-events",type=int,default=5)
    a = p.parse_args()
    prepare(a.raw,a.output,a.dates,a.max_users,a.min_events)

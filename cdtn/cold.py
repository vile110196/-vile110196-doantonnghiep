"""Measure true cold-user coverage and a frozen popularity fallback on full Taobao."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path

import duckdb

from .diagnose import score, write_csv
from .prepare import START, DAY


def audit(root, output):
    manifest = json.loads((root/"manifest.json").read_text())
    if manifest["users"]!=0 or manifest["sample"]!=manifest["full"]:
        raise ValueError("Expected full Taobao temporal partitions")
    with duckdb.connect() as db:
        db.execute("SET threads=1; SET memory_limit='700MB'; SET preserve_insertion_order=false")
        db.execute("SET temp_directory = ?",[str(root/".cold_duckdb_temp")])
        for split in ("train","test"):
            db.read_parquet(str(root/split/"*.parquet")).create_view(split)
        db.execute("""CREATE TEMP TABLE train_items AS SELECT item_id,count(*) AS events
                   FROM train GROUP BY item_id""")
        db.execute("CREATE TEMP TABLE train_users AS SELECT DISTINCT user_id FROM train")
        top = [i for (i,) in db.execute(
            "SELECT item_id FROM train_items ORDER BY events DESC,item_id LIMIT 20").fetchall()]
        pairs = db.execute(f"""SELECT ((p.timestamp-{START})//{DAY})::INTEGER AS day,
            p.user_id,p.item_id,tu.user_id IS NOT NULL AS user_known,ti.item_id IS NOT NULL AS item_known
            FROM (SELECT DISTINCT user_id,item_id,
                  {START}+((timestamp-{START})//{DAY})*{DAY} AS timestamp
                  FROM test WHERE behavior='buy') p
            LEFT JOIN train_users tu USING(user_id) LEFT JOIN train_items ti USING(item_id)
            ORDER BY day,p.user_id,p.item_id""").fetchall()
    query_items = defaultdict(set)
    known = defaultdict(int)
    for day,user,item,user_known,item_known in pairs:
        q = day,user,bool(user_known)
        query_items[q].add(item)
        known[q] += int(item_known)
    groups = defaultdict(list)
    for (day,user,user_known),items in query_items.items():
        groups[day,user_known].append((items,known[day,user,user_known]))
    rows = []
    zone = timezone(timedelta(hours=8))
    for (day,user_known),labels in sorted(groups.items()):
        counts = sum(len(items) for items,_ in labels)
        found = sum(k for _,k in labels)
        hit = [score(top,items) for items,_ in labels]
        rows.append(dict(day=datetime.fromtimestamp(START+day*DAY,zone).date().isoformat(),
                         group="train_user" if user_known else "cold_user",
                         queries=len(labels),targets=counts,known_targets=found,
                         no_known_target=sum(k==0 for _,k in labels),
                         target_coverage=found/counts,
                         **{m:sum(s[m] for s in hit)/len(hit) for m in hit[0]}))
    write_csv(output,rows)
    print("Audited",len(query_items),"user-day purchase queries on full Taobao")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    audit(args.data,args.output)

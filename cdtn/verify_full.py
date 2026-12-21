"""Compare raw CSV and final Parquet as multisets, bounded by user partitions."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
import duckdb

from .prepare import START, DAY, SPLITS, VALID


def verify(raw, root, out):
    started = time.perf_counter()
    manifest = json.loads((root/"manifest.json").read_text())
    if manifest["users"] or manifest["engine"]!="spark":
        raise ValueError("Expected full Spark export")
    with raw.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=manifest["sha256"]:
            raise ValueError("Different input")
    with tempfile.TemporaryDirectory(dir=root) as tmp, duckdb.connect() as db:
        db.execute("SET threads=2; SET memory_limit='850MB'; SET preserve_insertion_order=false")
        db.read_csv(str(raw),header=False,columns=dict(user_id="BIGINT",item_id="BIGINT",
                    category_id="BIGINT",behavior="VARCHAR",timestamp="BIGINT"),delimiter=",").create_view("raw")
        sources = []
        for name,(lo,hi) in SPLITS.items():
            db.read_parquet(str(root/name/"*.parquet")).create_view("s_"+name)
            sources.append(f"SELECT *, '{name}' AS part FROM s_{name}")
        expected = f"""SELECT *, CASE WHEN timestamp<{START+6*DAY} THEN 'train'
            WHEN timestamp<{START+7*DAY} THEN 'validation' ELSE 'test' END AS part
            FROM raw WHERE {VALID}"""
        # User ranges give small independent partitions. Grouping uses all original
        # values plus split, not a probabilistic checksum.
        sides = [expected, " UNION ALL ".join(sources)]
        for side,sql in enumerate(sides):
            path = Path(tmp)/str(side)
            db.execute(f"""COPY (SELECT *, user_id//40000 AS bucket FROM ({sql})) TO ?
                           (FORMAT PARQUET, PARTITION_BY (bucket))""",[str(path)])
            print("partitioned",side,flush=True)
        groups = sorted({f.name for f in Path(tmp).glob("*/bucket=*")})
        totals = {}
        mismatches = 0
        for group in groups:
            for side in (0,1):
                files = list((Path(tmp)/str(side)/group).glob("*.parquet"))
                if not files:
                    raise ValueError(f"Missing {group} on side {side}")
                db.read_parquet([str(f) for f in files],hive_partitioning=False).create_view(
                    "side"+str(side),replace=True)
            for part,n,delta in db.execute("""SELECT part,sum(n),sum(abs(balance)) FROM (
                SELECT user_id,item_id,category_id,behavior,timestamp,part,
                count(*) FILTER(WHERE sign=1) AS n,sum(sign) AS balance FROM
                (SELECT *,1 AS sign FROM side0 UNION ALL SELECT *,-1 AS sign FROM side1)
                GROUP BY ALL) GROUP BY part""").fetchall():
                totals[part]=totals.get(part,0)+int(n)
                mismatches+=int(delta)
        if not groups or mismatches or totals!=manifest["full"]:
            raise ValueError((mismatches,totals))
    report = dict(sha256=manifest["sha256"],groups=len(groups),counts=totals,
                  multiplicity_difference=mismatches,seconds=time.perf_counter()-started)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("raw","root","out"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    verify(a.raw,a.root,a.out)

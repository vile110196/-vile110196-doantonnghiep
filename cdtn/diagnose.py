"""Validation-only controls. Retain unknown targets in the denominator."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import duckdb
from .prepare import START, DAY


def dcg(n):
    return sum(1/math.log2(i+2) for i in range(min(n,20)))


def score(top,truth):
    positions = [j for j,item in enumerate(top[:20]) if item in truth]
    return {"Recall@20":len(positions)/len(truth),"HR@20":float(bool(positions)),
            "NDCG@20":sum(1/math.log2(j+2) for j in positions)/dcg(len(truth))}


def write_csv(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_validation(data):
    valid = defaultdict(set)
    history = defaultdict(dict)
    freq, events = Counter(),Counter()
    with duckdb.connect() as db:
        db.execute("SET threads=1")
        db.read_parquet(str(data/"validation"/"part_0000.parquet")).create_view("val")
        db.read_parquet(str(data/"train"/"part_0000.parquet")).create_view("train")
        for u,i in db.execute("SELECT DISTINCT user_id,item_id FROM val WHERE behavior='buy'").fetchall():
            valid[u].add(i)
        freq.update(dict(db.execute("SELECT item_id,count(*) FROM train GROUP BY 1").fetchall()))
        events.update(dict(db.execute("SELECT behavior,count(*) FROM train GROUP BY 1").fetchall()))
        query = """SELECT user_id,item_id,max(timestamp),count(*),
                   bool_or(behavior='cart'),bool_or(behavior='fav'),bool_or(behavior='buy')
                   FROM train WHERE user_id IN (SELECT user_id FROM val WHERE behavior='buy')
                   GROUP BY 1,2"""
        for u,i,t,n,cart,fav,buy in db.execute(query).fetchall():
            history[u][i] = (t,n,cart,fav,buy)
    return valid,history,freq,events


def controls(data,out):
    valid,hist,freq,events = load_validation(data)
    popular = sorted(freq,key=lambda i:(-freq[i],i))[:20]
    buckets = Counter()
    caps = []
    rows = defaultdict(list)
    slices = Counter()
    for u,truth in valid.items():
        prior = hist[u]
        known = truth.intersection(freq)
        seen = truth.intersection(prior)
        for item in truth:
            if item not in known:
                buckets["oov"] += 1
            elif item not in seen:
                buckets["known_unseen"] += 1
            else:
                t,n,cart,fav,buy = prior[item]
                buckets["seen"] += 1
                buckets["seen_cart"] += cart
                buckets["seen_fav"] += fav
                buckets["seen_buy"] += buy
                buckets["seen_last_day"] += t>=START+5*DAY
        slices["any_known" if known else "all_oov"] += 1
        slices["any_seen" if seen else "no_seen"] += 1
        caps.append(dcg(len(known))/dcg(len(truth)))
        orders = {
            "popular":popular,
            "recent":sorted(prior,key=lambda i:(-prior[i][0],i)),
            "frequent":sorted(prior,key=lambda i:(-prior[i][1],-prior[i][0],i)),
            "intent":sorted(prior,key=lambda i:(-int(prior[i][2]),-int(prior[i][3]),-prior[i][0],i))
        }
        for name,order in orders.items():
            top = list(dict.fromkeys(order[:20]+popular))[:20]
            rows[name].append(score(top,truth))
    weights = {"pv":.1,"fav":.3,"cart":.5,"buy":1}
    weighted = sum(v*weights[k] for k,v in events.items())
    result = dict(queries=len(valid),targets=sum(map(len,valid.values())),catalog=len(freq),
                  singletons=sum(n==1 for n in freq.values()),events=events,
                  nominal_weight_share={k:v*weights[k]/weighted for k,v in events.items()},
                  target_counts=buckets,query_counts=slices,oracle_ndcg20=mean(caps),
                  random_expected_hits=sum(len(t.intersection(freq)) for t in valid.values())*20/len(freq),
                  controls={k:{m:mean(x[m] for x in v) for m in v[0]} for k,v in rows.items()})
    with duckdb.connect() as db:
        db.execute("SET threads=1")
        db.read_parquet(str(data/"train"/"part_0000.parquet")).create_view("train")
        for node,neighbor in [("user_id","item_id"),("item_id","user_id")]:
            counts = db.execute(f"""WITH g AS (
                SELECT {node},behavior,(timestamp-{START})//{DAY} AS d,
                       count(DISTINCT {neighbor}) AS degree,count(*) AS events
                FROM train GROUP BY 1,2,3)
                SELECT count(*),count(*) FILTER(WHERE degree=1),
                       sum(events) FILTER(WHERE degree=1) FROM g""").fetchone()
            result[node+"_attention"] = dict(groups=counts[0],one_neighbor=counts[1],
                                              events_with_one_neighbor=counts[2])
    out.mkdir(parents=True,exist_ok=True)
    (out/"diagnosis.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    controls(args.data,args.out)

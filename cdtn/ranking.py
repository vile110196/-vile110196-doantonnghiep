"""Full Train catalog ranking. Stable ties by raw item ID ascending."""
import math
import time

import torch

KS = (10,20,50)


def metrics(ranked, labels, k):
    hits = [1/math.log2(j+2) for j,i in enumerate(ranked[:k]) if i in labels]
    ideal = sum(1/math.log2(j+2) for j in range(min(k,len(labels))))
    return {f"Recall@{k}": len(hits)/len(labels), f"HR@{k}": float(bool(hits)),
            f"NDCG@{k}": sum(hits)/ideal}


def mean(rows):
    return {k:sum(row[k] for row in rows)/len(rows) for k in rows[0]} if rows else {}


def step(model,data,k):
    edges = data.edges(k).to(model.initial.device)
    model.advance(edges,k*data.width,(k+1)*data.width)


def replay(model,data,day):
    model.eval()
    model.reset()
    for k in range(day*data.per_day):
        step(model,data,k)


def stable_top(scores,k):
    """Exact partial sort; fall back to full sort when a tie straddles K."""
    lo,hi = torch.aminmax(scores)
    if not (torch.isfinite(lo) and torch.isfinite(hi)):
        raise FloatingPointError("Invalid scores")
    if scores.size(1)<=k:
        return scores.argsort(dim=1,descending=True,stable=True)
    values,ids = scores.topk(k+1,dim=1)
    tied = values[:,k-1]==values[:,k]
    ids = ids[:,:k].sort(dim=1).values
    order = scores.gather(1,ids).argsort(dim=1,descending=True,stable=True)
    result = ids.gather(1,order)
    if tied.any():
        result[tied] = scores[tied].argsort(dim=1,descending=True,stable=True)[:,:k]
    return result


class HistoryCounts:
    """Integer prefix counts shared across consecutive scoring days."""
    def __init__(self,data):
        self.pop = torch.zeros(len(data.items),dtype=torch.long)
        self.freq = torch.zeros(len(data.users),dtype=torch.long)
        self.deep = torch.zeros_like(self.freq)

    def add(self,edges):
        u,i,b,_ = edges.T
        ones = torch.ones_like(u)
        self.pop.index_add_(0,i,ones)
        self.freq.index_add_(0,u,ones)
        self.deep.index_add_(0,u,(b!=0).long())


def recommend(model,data,requests,history_day,counts=None):
    device = model.initial.device
    if counts is None:
        counts = HistoryCounts(data)
        for slot in range(history_day*data.per_day):
            counts.add(data.edges(slot))
    pop = counts.pop.float().to(device)
    freq,deep = counts.freq,counts.deep
    results = []
    lists = model.top_lists(pop,requests,max(KS)) if hasattr(model,"top_lists") else None
    if lists is not None or model.cfg.model=="popularity":
        scorer = None
    elif hasattr(model,"ranking"):
        scorer = model.ranking(pop)
    else:
        users,items = model.vectors()
        def scorer(ids):
            return (users[ids]*model.q[3]) @ items.T
    popular = (stable_top(pop[None],max(KS))[0].tolist()
               if lists is None and (model.cfg.model=="popularity" or any(u<0 for _,u in requests))
               else None)
    size = max(1,min(model.cfg.batch,2000000//len(data.items)))
    for a in range(0,len(requests),size):
        batch = requests[a:a+size]
        if lists is not None:
            top = lists[a:a+size]
        elif model.cfg.model == "popularity":
            top = [popular]*len(batch)
        else:
            warm = [(pos,u) for pos,(_,u) in enumerate(batch) if u>=0]
            top = [popular]*len(batch)
            if warm:
                ids = torch.tensor([u for _,u in warm],device=device)
                predictions = stable_top(scorer(ids),max(KS)).cpu().tolist()
                for (pos,_),prediction in zip(warm,predictions,strict=True):
                    top[pos] = prediction
        for (raw,u),ranked in zip(batch,top):
            group = "cold" if u<0 else "sparse" if freq[u]<10 else "active"
            behavior = "cold" if u<0 else "pv_only" if not deep[u] else "mixed"
            results.append((raw,ranked,group,behavior))
    return results,pop.cpu()


@torch.no_grad()
def evaluate(model,data,day,counts=None):
    labels = data.labels(day)
    if not labels:
        raise ValueError(f"No purchase queries for day {day}. Increase cohort size.")
    start = time.perf_counter()
    history_day = getattr(data,"train_days",6) if model.cfg.frozen else day
    recs,pop = recommend(model,data,list(labels),history_day,counts)
    latency = time.perf_counter()-start
    rows,groups,queries = [],{},[]
    seen = set()
    total = covered = popularity = 0
    for ((_,u),truth),(raw,ranked,group,behavior) in zip(labels.items(),recs):
        target = set(truth.values()) - {-1}
        # Unique unknown targets must each count in Recall and IDCG.
        target.update(-j-1 for j in range(len(truth)-len(target)))
        known = sum(i>=0 for i in truth.values())
        total += len(truth)
        covered += known
        row = {}
        for k in KS:
            row.update(metrics(ranked,target,k))
        rows.append(row)
        for name in [group,behavior if behavior!="cold" else "no_history",
                     "has_oov" if known<len(truth) else "all_known"]:
            groups.setdefault(name,[]).append(row)
        seen.update(ranked[:20])
        popularity += pop[ranked[:20]].mean().item()
        queries.append(dict(user=raw,group=group,behavior=behavior,known=known,
                            targets=list(truth),top20=data.items[ranked[:20]].tolist(),**row))
    return dict(day=day,queries=len(rows),targets=total,known=covered,
                target_coverage=covered/total,catalog_coverage20=len(seen)/len(pop),
                popularity20=popularity/len(rows),seconds=latency,qps=len(rows)/latency,
                groups={g:dict(n=len(v),**mean(v)) for g,v in groups.items()},
                **mean(rows)),queries


@torch.no_grad()
def evaluate_days(model,data,first,last):
    """Yield nonempty user-day results after scoring with strictly earlier history."""
    history_day = data.train_days if model.cfg.frozen else first
    model.eval()
    model.reset()
    counts = HistoryCounts(data)

    def observe(slot):
        edges = data.edges(slot)
        counts.add(edges)
        model.advance(edges.to(model.initial.device),slot*data.width,(slot+1)*data.width)

    for slot in range(history_day*data.per_day):
        observe(slot)
    for day in range(first,last):
        if data.labels(day):
            yield evaluate(model,data,day,counts)
        if day+1<last and not model.cfg.frozen:
            for slot in range(day*data.per_day,(day+1)*data.per_day):
                observe(slot)


def evaluate_validation(model,data):
    first,last = data.splits["validation"]
    parts = list(evaluate_days(model,data,first,last))
    if not parts:
        raise ValueError("No purchase queries in Validation")
    if last-first==1:
        return parts[0]
    daily = [report for report,_ in parts]
    records = [dict(day=report["day"],**r) for report,rows in parts for r in rows]
    queries = len(records)
    known = sum(r["known"] for r in daily)
    targets = sum(r["targets"] for r in daily)
    seconds = sum(r["seconds"] for r in daily)
    scores = mean([{k:v for k,v in r.items() if "@" in k} for r in records])
    return dict(queries=queries,known=known,targets=targets,target_coverage=known/targets,
                seconds=seconds,qps=queries/seconds,days_scored=len(daily),
                catalog_coverage20=len({i for r in records for i in r["top20"]})/len(data.items),
                daily=daily,**scores),records

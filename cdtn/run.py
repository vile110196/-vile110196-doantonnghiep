"""Fit on Train, select by Validation NDCG@20, optionally evaluate held-out days."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from filelock import FileLock
from torch.nn import functional as F

from .baselines import Baseline
from .data import Dataset
from .model import TAMB
from .intent import Improved, IntentOnly, snapshot_epoch
from .prepare import BEHAVIORS
from .ranking import evaluate_days, evaluate_validation, step

MODELS = ["popularity","mf","lightgcn","mbgcn","tgn","M0","M1","M2","M3"]
NEW = ["M4","M5","M6","M7","M8"]


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--resume",action="store_true",help="Keep completed runs and archive incomplete attempts")
    p.add_argument("--models",nargs="+",choices=MODELS+NEW,default=MODELS)
    p.add_argument("--update",choices=["epoch","snapshot"],default="epoch")
    p.add_argument("--seeds",type=int,nargs="+",default=[13,42,73])
    p.add_argument("--hours",type=int,choices=[6,12,24],default=24)
    p.add_argument("--dim",type=int,default=32)
    p.add_argument("--layers",type=int,choices=[1,2,3],default=1)
    p.add_argument("--heads",type=int,choices=[1,2,4],default=1)
    p.add_argument("--length",type=int,choices=[10,20,30],default=10)
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--patience",type=int,default=2)
    p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--negatives",type=int,default=1)
    p.add_argument("--weights",type=float,nargs=4,default=[.1,.3,.5,1.])
    p.add_argument("--drop",nargs="+",choices=BEHAVIORS[:3],default=[])
    p.add_argument("--location",choices=["attention","message","both"],default="attention")
    p.add_argument("--decay",choices=["auto","none","behavior","personal","context"],default="auto")
    p.add_argument("--fusion",choices=["attention","fixed","uniform"],default="attention")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--reader",choices=["off","early","separate"],default="off")
    p.add_argument("--budget",type=int,default=10)
    p.add_argument("--cross",action="store_true")
    for flag in ["no-time","no-gru","no-gate","no-state","no-context","shared","frozen","test"]:
        p.add_argument("--"+flag,action="store_true")
    return p


def sample(edges, catalog, generator, negatives):
    # Exclude every positive of this user in the target window, across behaviors.
    u,i = edges[:,:2].T
    keys = (u*catalog+i).unique(sorted=True)
    valid = torch.bincount(keys//catalog)[u] < catalog
    edges = edges[valid].repeat_interleave(negatives,0)
    neg = torch.randint(catalog,(len(edges),),generator=generator)
    for _ in range(16):
        key = edges[:,0]*catalog+neg
        bad = keys[torch.searchsorted(keys,key).clamp_max(len(keys)-1)] == key
        if not bad.any():
            return edges,neg
        neg[bad] = torch.randint(catalog,(int(bad.sum()),),generator=generator)
    for j in bad.nonzero().flatten().tolist():
        uid = edges[j,0]
        pool = torch.ones(catalog,dtype=torch.bool)
        pool[keys[keys//catalog==uid]%catalog] = False
        allowed = pool.nonzero().flatten()
        neg[j] = allowed[torch.randint(len(allowed),(1,),generator=generator)[0]]
    return edges,neg


def train_epoch(model,data,opt,rng):
    cfg = model.cfg
    if cfg.update=="snapshot":
        return snapshot_epoch(model,data,opt,rng,sample)
    model.train()
    model.reset()
    opt.zero_grad(set_to_none=True)
    total = n = 0
    stateful = cfg.model=="tgn" or cfg.model.startswith("M")
    seen = torch.zeros(len(model.initial),dtype=torch.bool,device=cfg.device) if stateful else None
    weights = model.initial.new_tensor(cfg.weights)
    windows = getattr(data,"train_days",6)*data.per_day
    for k in range(windows):
        if k:
            step(model,data,k-1)
            if stateful:
                old = data.edges(k-1)
                seen[old[:,0]] = True
                seen[old[:,1]+model.nu] = True
        rows = data.edges(k)
        if not len(rows):
            continue
        rows,neg = sample(rows,len(data.items),rng,cfg.negatives)
        if not len(rows):
            continue
        users,items = model.vectors()
        losses = []
        for batch,ns in zip(rows.split(cfg.batch),neg.split(cfg.batch)):
            u,i,b,_ = batch.to(cfg.device).T
            margin = (users[u]*model.q[b]*(items[i]-items[ns.to(cfg.device)])).sum(1)
            losses.append((weights[b]*F.softplus(-margin)).sum())
        loss = sum(losses)/len(rows)
        if not torch.isfinite(loss):
            raise FloatingPointError("BPR")
        (loss/windows).backward()
        total += loss.item()
        n += 1
        # Truncated backpropagation through one snapshot. Parameters stay fixed throughout replay.
        if stateful:
            if k:
                mask = seen[:,None].clone()
                model.memory = torch.where(mask,model.memory.detach(),model.initial)
                model.output = torch.where(mask,model.output.detach(),model.initial)
    if not n:
        raise ValueError("No BPR pairs")
    torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
    opt.step()
    return total/n


def save(path, obj):
    temporary = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    temporary.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")
    temporary.replace(path)


def build(data,cfg):
    if cfg.model in NEW:
        if cfg.update!="snapshot":
            raise ValueError("M4–M8 require --update snapshot")
        return (IntentOnly if cfg.model=="M4" else Improved)(data,cfg).to(cfg.device)
    cls = TAMB if cfg.model.startswith("M") else Baseline
    return cls(data,cfg).to(cfg.device)


def fit(data,cfg,folder):
    folder.mkdir(parents=True,exist_ok=False)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = torch.Generator().manual_seed(cfg.seed)
    model = build(data,cfg)
    opt = torch.optim.Adam(model.parameters(),lr=cfg.lr,weight_decay=1e-5)
    log = []
    best = -1
    checkpoint = folder/"best.pt"
    for epoch in range(1, (1 if cfg.model=="popularity" else cfg.epochs)+1):
        before = time.perf_counter()
        loss = train_epoch(model,data,opt,rng) if cfg.model!="popularity" else 0
        elapsed = time.perf_counter()-before
        val,queries = evaluate_validation(model,data)
        log.append(dict(epoch=epoch,loss=loss,train_seconds=elapsed,
                        optimizer=getattr(model,"optim_stats",None),
                        events_per_sec=data.manifest["sample"]["train"]/elapsed if loss else None,
                        validation=val))
        score = val["NDCG@20"]
        print(cfg.model,cfg.seed,"epoch",epoch,"val",score,"train_s",round(elapsed,2),flush=True)
        if score>best:
            best,best_epoch = score,epoch
            torch.save(model.state_dict(),checkpoint)
            save(folder/"validation_queries.json",queries)
        elif epoch-best_epoch >= cfg.patience:
            break
    model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location=cfg.device))
    report = dict(config=vars(cfg),best_epoch=best_epoch,log=log,validation=log[best_epoch-1]["validation"])
    with torch.no_grad():
        check,_ = evaluate_validation(model,data)
        if abs(check["NDCG@20"]-best)>1e-9:
            raise RuntimeError("Checkpoint replay mismatch")
        if cfg.test:
            report["test"] = []
            first,last = data.splits["test"]
            for result,queries in evaluate_days(model,data,first,last):
                report["test"].append(result)
                save(folder/f"day{result['day']}_queries.json",queries)
            if not report["test"]:
                raise ValueError("No purchase queries in Test")
        report["snapshots"] = model.stats
        if getattr(model,"reader",None) is not None:
            report["reader"] = model.reader.stats
    mem = psutil.Process().memory_info()
    report["process_peak_bytes"] = getattr(mem,"peak_wset",None)
    save(folder/"report.json",report)
    print(cfg.model,cfg.seed,best_epoch,best,flush=True)
    return report


def summarize(reports):
    result = {}
    for name in dict.fromkeys(r["config"]["model"] for r in reports):
        group = [r for r in reports if r["config"]["model"]==name]
        summary = {}
        for split in ["validation"]+(["test"] if "test" in group[0] else []):
            rows = [[r[split]] if split=="validation" else r[split] for r in group]
            stats = {}
            for key in rows[0][0]:
                if "@" not in key:
                    continue
                values = [sum(d[key]*d["queries"] for d in days)/sum(d["queries"] for d in days)
                          for days in rows]
                stats[key] = dict(mean=float(np.mean(values)),std=float(np.std(values,ddof=1))
                                  if len(values)>1 else None,seeds=values)
            summary[split] = stats
        result[name] = summary
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    resume = vars(args).pop("resume")
    if any(m in NEW for m in args.models) and args.update!="snapshot":
        raise ValueError("Use --update snapshot with M4–M8")
    if args.update=="snapshot" and any(not m.startswith("M") for m in args.models):
        raise ValueError("Snapshot optimizer supports M0–M8")
    if args.budget<1 or (args.cross and (args.reader=="off" or args.budget<3)):
        raise ValueError("Cross paths need an active reader and at least 3 edges")
    if args.reader!="off" and any(not m.startswith("M") for m in args.models):
        raise ValueError("Select only M0-M3 when using the history reader")
    if (args.dim%args.heads or min(args.dim,args.epochs,args.batch,args.negatives,args.lr,args.patience)<=0
            or min(args.weights)<0 or args.weights[3]<=0 or len(set(args.seeds))!=len(args.seeds)):
        raise ValueError("Invalid dimensions, training parameters or duplicate seeds")
    out = Path(args.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out.parent/f".{out.name}.lock")):
        execute(args,resume,out)


def execute(args,resume,out):
    torch.set_num_threads(2)
    data = Dataset(args.data,args.hours,[BEHAVIORS.index(b) for b in args.drop])
    if args.test:
        data.load("test")
    protocol = dict(source=data.manifest,users=len(data.users),items=len(data.items),
                    conflicts=data.conflicts,torch=str(torch.__version__),args=vars(args))
    mapping = dict(users=data.users,items=data.items,categories=data.categories,cat=data.cat)
    if resume:
        if json.loads((out/"protocol.json").read_text())!=protocol:
            raise ValueError("Resume settings differ from the saved protocol")
        with np.load(out/"mapping.npz") as saved:
            if any(not np.array_equal(value,saved[name]) for name,value in mapping.items()):
                raise ValueError("Resume mapping differs")
    else:
        out.mkdir(parents=True,exist_ok=False)
        np.savez(out/"mapping.npz",**mapping)
        save(out/"protocol.json",protocol)
    reports = []
    for name in args.models:
        for seed in args.seeds:
            cfg = argparse.Namespace(**vars(args),model=name,seed=seed)
            if name in ("M7","M8"):
                cfg.location = "both"
            folder = out/f"{name}_{seed}"
            report = folder/"report.json"
            if resume and report.is_file():
                old = json.loads(report.read_text())
                expected_files = ["best.pt","validation_queries.json"]
                if cfg.test and not old.get("test"):
                    raise ValueError(f"Missing Test scores: {folder}")
                expected_files.extend(f"day{row['day']}_queries.json" for row in old.get("test",[]))
                if old["config"]!=vars(cfg) or not all((folder/f).is_file() for f in expected_files):
                    raise ValueError(f"Inconsistent saved run: {folder}")
                reports.append(old)
            else:
                if resume and folder.exists():
                    archived = out/"incomplete"
                    archived.mkdir(exist_ok=True)
                    folder.rename(archived/f"{folder.name}_{time.time_ns()}")
                reports.append(fit(data,cfg,folder))
            save(out/"summary.json",summarize(reports))


if __name__ == "__main__":
    main()

"""Idempotent parallel execution with persistent manifests and attempt accounting."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gc
import json
import multiprocessing
from pathlib import Path
import random
import time
import traceback

import psutil
import torch

from .class_branches import run_arm
from .data import load_data
from .matrix_design import discovery,initial
from .matrix_train import EXP,OUT,ROOT,read,train_job
from .train import hash_json,now,save_json


def branch_path(source,gain):
    return Path("runs/coverage-branches")/source["source_id"]/f"x{gain}"


def handler(task):
    if "branch" in task:
        source,gain=task["branch"]
        data,_,info=load_data(source["cell"]["config"])
        result=run_arm(source,gain,data,info["classes"],branch_path(source,gain))
    else:
        cfg=task["config"]
        if cfg["dataset"]=="octmnist":
            from .matrix_oct import oct_data
            result=train_job(cfg,fixture=oct_data(cfg))
        else:
            result=train_job(cfg)
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return result["steps"]


def queue(stage,cells,branches=(),workers=None):
    rng=random.Random(63279)
    tasks={}
    for r in sorted(cells,key=lambda x:x["seed"]):
        tasks[r["id"]]=r
    order=list(tasks)
    rng.shuffle(order)
    order.sort(key=lambda key:tasks[key]["seed"])
    for b in branches:
        for gain in (1,2,5):
            key=b["source_id"]+f"-x{gain}"
            tasks[key]=dict(branch=(b,gain))
            order.insert(0,key)
    if workers is None:
        workers=read(OUT/"concurrency.json")["workers"]
        if any(c["config"]["arch"]=="resnet18" for c in cells):
            workers=min(workers,read(OUT/"resnet-hardware.json")["workers"])
    def done(k):
        t=tasks[k]
        folder=branch_path(*t["branch"]) if "branch" in t else ROOT/k
        path=folder/"summary.json"
        return path.exists() and read(path)["status"]=="complete"
    pending=[k for k in order if not done(k)]
    batch_file=OUT/(stage+"-batch.json")
    if not pending and batch_file.exists() and not read(batch_file)["missing"]:
        print(stage,"already complete",flush=True)
        return
    log_path=OUT/(stage+"-queue.jsonl")
    def log(**fields):
        with log_path.open("a") as f:
            f.write(json.dumps(dict(time=now(),**fields))+"\n")
    log(event="launch",logical=len(cells)+3*len(branches),physical=len(tasks),pending=len(pending),workers=workers)
    print(stage,len(pending),"pending,",workers,"workers",flush=True)
    errors={}
    start=time.monotonic()
    tick=0
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        inflight={}
        while pending or inflight:
            free=psutil.virtual_memory().available
            while pending and len(inflight)<workers and (not inflight or free>18*2**30):
                k=pending.pop(0)
                inflight[pool.submit(handler,tasks[k])]=k
                log(event="start",id=k,occupancy=len(inflight),available_bytes=free)
            for fut in wait(inflight,return_when=FIRST_COMPLETED).done:
                k=inflight.pop(fut)
                try:
                    steps=fut.result()
                    log(event="complete",id=k,steps=steps)
                except Exception:
                    errors.setdefault(k,[]).append(traceback.format_exc())
                    log(event="failure",id=k,error=errors[k][-1])
                    print("Failure",k,errors[k][-1][-500:],flush=True)
                    if len(errors[k])==1:
                        pending.append(k)
                tick+=1
                if tick%10==0 or not inflight and not pending:
                    print(stage,tick,"attempts finished,",len(pending)+len(inflight),"outstanding",flush=True)
    missing=[k for k in order if not done(k)]
    if batch_file.exists():
        with (OUT/(stage+"-prior-batches.jsonl")).open("a") as f:
            f.write(json.dumps(read(batch_file))+"\n")
    save_json(batch_file,dict(ended=now(),workers=workers,logical=len(cells)+3*len(branches),
              physical=len(tasks),queue_seconds=time.monotonic()-start,missing=missing,failed_attempts=sum(map(len,errors.values()))))
    if missing:
        raise RuntimeError(f"Incomplete {stage}: {missing}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("development","selection","transfer","ablation","timing"))
    stage=parser.parse_args().stage
    if stage=="development":
        d=discovery()
        queue(stage,initial("screen")+initial("calibration"),d["sources"])
    else:
        from .matrix_selection import next_stage
        queue(stage,next_stage(stage),workers=1 if stage=="timing" else None)


if __name__=="__main__":
    main()

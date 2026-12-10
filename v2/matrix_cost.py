"""Reconcile elapsed Mac occupation with per-process times and failed attempts."""
from collections import defaultdict
from datetime import datetime
import json

from .matrix_train import OUT,ROOT,read
from .train import save_json


def seconds(value):
    return datetime.fromisoformat(value).timestamp()


def run():
    full=read(OUT/"full-batch.json")
    stop=seconds(full["ended"])
    intervals=[(stop-full["queue_seconds"],stop)]
    batches={"full":dict(queue_seconds=full["queue_seconds"],rounds=1,failed_attempts=len(full["failures"]))}
    for stage in ("development","selection","transfer","ablation","timing"):
        rounds=[];start=end=None;fail=0;free=[]
        for line in (OUT/(stage+"-queue.jsonl")).read_text().splitlines():
            r=json.loads(line);t=seconds(r["time"])
            if r["event"]=="launch":
                if start is not None:
                    rounds.append((start,end))
                start=t
            if r["event"]=="failure":
                fail+=1
            if "available_bytes" in r:
                free.append(r["available_bytes"])
            end=t
        if start is not None:
            rounds.append((start,end))
        intervals.extend(rounds)
        batches[stage]=dict(queue_seconds=sum(b-a for a,b in rounds),rounds=len(rounds),failed_attempts=fail,
                            min_available_gib_at_dispatch=min(free)/2**30 if free else None)
    merged=[]
    for start,stop in sorted(intervals):
        if merged and start<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(merged[-1][1],stop))
        else:
            merged.append((start,stop))
    phase=defaultdict(float);setup=0.;failed_seconds=0.;failed_count=0;terminal_fail=0
    for cp in ROOT.glob("*/summary.json"):
        rec=read(cp)
        if rec["status"]=="complete":
            setup+=rec["last_setup_seconds"]
            for k,v in rec["times"].items():
                phase[k]+=v
        else:
            terminal_fail+=1
        f=cp.with_name("failures.jsonl")
        for line in f.read_text().splitlines() if f.exists() else []:
            failed_count+=1
            failed_seconds+=json.loads(line)["seconds"]
    res=dict(by_queue=batches,queue_union_wall_seconds=sum(b-a for a,b in merged),
             first_to_last_seconds=merged[-1][1]-merged[0][0],expanded_whole_policy_active_components_seconds=dict(phase),
             expanded_whole_policy_final_attempt_setup_seconds=setup,raw_failed_attempts=failed_count,
             raw_failed_attempt_seconds=failed_seconds,unrecovered_whole_policy_runs=terminal_fail,
             scope="queue union excludes periods between queues, input preparation, benchmarks, replays, analyses and manuscript work")
    save_json(OUT/"operating-cost.json",res)
    return res


if __name__=="__main__":
    print(run())

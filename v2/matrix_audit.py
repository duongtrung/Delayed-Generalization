"""Verify split identity, integer outcomes, paired trajectories and causal forks."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .class_branches import load_state,matching_state
from .data import digest,index_digest
from .events import characterize
from .matrix_design import discovery
from .matrix_queue import branch_path
from .matrix_selection import outcome
from .matrix_train import EXP,OUT,ROOT,code_hash,read
from .report import table
from .train import hash_json,save_json,trajectory


def verify_branch():
    d=discovery()
    all_cells=read("experiments/v2-e1/manifest.json")["cells"]
    alarms=[]
    for cell in all_cells:
        rows=trajectory(Path(cell["directory"]))
        a=next(x for x in d["alarms"] if x["id"]==cell["run_id"])
        e=characterize(rows,d["targets"][a["setting"]])
        first=a["entries"][0] if a["entries"] else None
        h=e["balanced_event"]
        alarms.append(a|dict(phenotype=e["phenotype"],target_onset=h["onset"] if h else None,
              lead=h["onset"]-first if h and first is not None else None,
              missed_recovery=e["phenotype"]=="recoverable_delay" and (first is None or first>=h["onset"]),
              remaining_followup=5000-first if first is not None else None))
    table(OUT/"alarm-replay.csv",alarms)
    stats=[];checks=[]
    for source in d["sources"]:
        original=Path(source["cell"]["directory"])
        raw=trajectory(original)
        prefix=[r for r in raw if r["step"]<=source["start"]]
        for gain in (1,2,5):
            folder=branch_path(source,gain)
            rows=trajectory(folder)
            assert [r["step"] for r in rows]==list(range(source["start"]+100,source["end"]+1,100))
            for r in rows:
                step=r["step"]
                fn=f"{step:06}.pt"
                base=load_state(original/"checkpoints"/fn)
                arm=load_state(folder/"checkpoints"/fn)
                same_stream=all(matching_state(arm[n],base[n]) for n in ("sampler","torch_rng","mps_rng"))
                assert same_stream
                exact=None
                if gain==1:
                    same_curves=all(r[k]["confusion"]==raw[step//100][k]["confusion"] for k in ("probe","control","score"))
                    exact=same_curves and all(matching_state(arm[k],base[k]) for k in ("network","optimizer"))
                    assert exact
                checks.append(dict(source=source["source_id"],gain=gain,step=step,same_sampler_rng=same_stream,untreated_exact=exact))
            whole=prefix+[r|dict(seconds=prefix[-1]["seconds"]+r["seconds"]) for r in rows]
            e=characterize(whole,d["targets"][source["setting"]])
            end=e["balanced_event"]
            ref=next(r for r in rows if r["step"]==min(source["start"]+500,source["end"]))
            stats.append(dict(source=source["source_id"],setting=source["setting"],seed=source["cell"]["config"]["seed"],
                     forced=source["forced"],gain=gain,start=source["start"],horizon=source["end"],hit=bool(end),
                     confirm=end["confirm"] if end else None,restricted=e["restricted_steps"],pulse_end_norm=ref["weight_norm"],
                     pulse_end_balanced=ref["score"]["balanced"],terminal_balanced=rows[-1]["score"]["balanced"],
                     nominal_since_fork=rows[-1]["nominal_dose"],**read(folder/"summary.json")))
    table(OUT/"fork-checks.csv",checks);table(OUT/"fork-outcomes.csv",stats)
    return dict(sources=len(d["sources"]),arms=len(stats),checks=len(checks),updates=sum(r["steps"] for r in stats))


def raw_check(c):
    p=ROOT/c["id"]
    cfg=read(p/"config.json")
    assert cfg==c["config"] and hash_json(cfg)[:20]==c["id"]
    info=read(p/"runtime.json")
    assert info["source_sha256"]==code_hash()
    split=info["split"]
    if cfg["dataset"]=="octmnist":
        from .matrix_oct import adapter_identity
        assert all(split[k]==v for k,v in adapter_identity().items())
    with np.load(p/"indices.npz",allow_pickle=False) as ix:
        assert all(index_digest(ix[k])==v for k,v in split["hashes"].items())
        assert not np.intersect1d(ix["control"],ix["score"]).size
        assert set(ix["probe"])<=set(ix["train"]) and split["shared_control_score_groups"]==0
    seq=trajectory(p)
    assert [r["step"] for r in seq]==list(range(0,cfg["budget"]+1,cfg["every"]))
    last=-1;old_dose=0
    for r in seq:
        assert r["seconds"]>last and math.isfinite(r["weight_norm"]) and r["presentations"]==r["step"]*cfg["batch"]
        assert r["nominal"]>=old_dose and (p/"checkpoints"/f"{r['step']:06}.pt").is_file()
        last,old_dose=r["seconds"],r["nominal"]
        for key in ("probe","control","score"):
            m=r[key]
            if m is None:
                assert cfg["monitor"]=="ordinary" and key!="score" and r["step"]%500
                continue
            count=np.asarray(m["confusion"])
            support=count.sum(1)
            assert count.dtype.kind in "iu" and (count>=0).all() and np.array_equal(support,split["supports"][key])
            assert np.allclose(m["recall"],count.diagonal()/support,atol=1e-12,rtol=0)
            assert abs(m["balanced"]-(count.diagonal()/support).mean())<=1e-12 and m["accuracy"]==count.trace()/support.sum()
    result=read(p/"summary.json")
    assert result["steps"]==seq[-1]["step"] and result["status"]=="complete" and result["final_balanced"]==seq[-1]["score"]["balanced"]
    return seq


def onset(values,level):
    valid=np.asarray(values)>=level
    hits=np.flatnonzero(valid[:-2]&valid[1:-1]&valid[2:])
    return int(hits[0]) if len(hits) else None


def verify_stage(stage):
    manifest=EXP/(stage+".json")
    doc=read(manifest)["spec"]["payload"]
    assert doc["source_sha256"]==code_hash()
    checked={}; counts={}; paired={};class_rows=[];outcomes=[]
    for c in doc["cells"]:
        group=(c["setting"],c["seed"])
        summary=read(ROOT/c["id"]/"summary.json")
        identity=tuple(summary[k] for k in ("split_sha256","initial_sha256","sampler_sha256","augmentation_sha256"))
        assert paired.setdefault(group,identity)==identity
        if c["id"] not in checked:
            seq=raw_check(c)
            classes=len(seq[0]["score"]["recall"]);counts[c["id"]]=len(seq)
            local=[]
            if c["config"]["monitor"]!="ordinary":
                for k in range(classes):
                    indexes={}
                    for part in ("probe","score"):
                        correct=[r[part]["confusion"][k][k] for r in seq]
                        support=sum(seq[0][part]["confusion"][k])
                        ix=onset(4*np.array(correct),3*support)
                        indexes[part]=seq[ix]["step"] if ix is not None else None
                    p,s=indexes["probe"],indexes["score"]
                    local.append(dict(class_id=k,train_onset=p,score_onset=s,
                                      signed_lag=s-p if p is not None and s is not None else None))
            checked[c["id"]]=local
        for point in checked[c["id"]]:
            class_rows.append({k:c[k] for k in ("id","method","setting","seed")}|point)
        if c["targets"] is not None:
            r=outcome(c)
            seq=trajectory(ROOT/c["id"])
            b=onset([np.mean(np.diag(m)/np.array(m).sum(1)) for m in (x["score"]["confusion"] for x in seq)],
                    c["targets"]["balanced"]["value"])
            assert r["confirm"]==(seq[b+2]["step"] if b is not None else None)
            outcomes.append(r)
    table(OUT/(stage+"-per-class.csv"),class_rows)
    table(OUT/(stage+"-outcomes.csv"),outcomes)
    record=dict(stage=stage,manifest_sha256=digest(manifest),physical=len(checked),logical=len(doc["cells"]),
                observations=sum(counts.values()),paired_seed_settings=len(paired),steps=sum(read(ROOT/k/"summary.json")["steps"] for k in checked),
                summed_active_seconds=sum(read(ROOT/k/"summary.json")["seconds"] for k in checked))
    save_json(OUT/(stage+"-audit.json"),record)
    print(stage,record,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("forks","screen","calibration","selection","ablation","transfer","timing"))
    s=p.parse_args().stage
    if s=="forks":
        print(verify_branch())
    else:
        verify_stage(s)

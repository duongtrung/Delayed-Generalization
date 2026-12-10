"""Paired seed-level inference, nominal dose and compute ledger for E2–E4."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from .matrix_design import CORE,EXTRA,SETTINGS,discovery
from .matrix_selection import CONVENTIONAL
from .matrix_train import EXP,OUT,ROOT,read
from .data import SOURCE_CLASSES
from .report import table
from .train import now,save_json


def load_rows(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def percentile(v):
    return [float(x) for x in np.percentile(v,[2.5,97.5])]


def pairs(rows,method,ref,seed):
    by={m:{int(r["seed"]):r for r in rows if r["method"]==m} for m in (method,ref)}
    assert set(by[method])==set(by[ref])
    seeds=sorted(by[ref])
    A=[by[method][i] for i in seeds];B=[by[ref][i] for i in seeds]
    for a,b in zip(A,B,strict=True):
        assert all(a[t]==b[t] for t in ("steps","order","initial","split","augmentation"))
    def values(rr,key):
        return np.array([float(r[key]) for r in rr])
    x,y=values(A,"restricted"),values(B,"restricted")
    t,u=values(A,"restricted_seconds"),values(B,"restricted_seconds")
    q=values(A,"terminal")-values(B,"terminal")
    rng=np.random.default_rng(seed)
    sample=rng.integers(0,len(seeds),(20000,len(seeds)))
    sx=1-x[sample].mean(1)/y[sample].mean(1)
    st=1-t[sample].mean(1)/u[sample].mean(1)
    sq=q[sample].mean(1)
    low,high=percentile(sq)
    both=np.logical_and(values(A,"hit"),values(B,"hit"))
    return dict(method=method,reference=ref,seeds=len(seeds),hits=int(values(A,"hit").sum()),
          reference_hits=int(values(B,"hit").sum()),time_hits=int(values(A,"time_hit").sum()),
          reference_time_hits=int(values(B,"time_hit").sum()),steps=x.mean(),reference_steps=y.mean(),
          step_saving=1-x.mean()/y.mean(),step_ci_low=percentile(sx)[0],step_ci_high=percentile(sx)[1],
          seconds=t.mean(),reference_seconds=u.mean(),time_saving=1-t.mean()/u.mean(),
          time_ci_low=percentile(st)[0],time_ci_high=percentile(st)[1],
          paired_terminal_difference=q.mean(),quality_ci_low=low,quality_ci_high=high,
          validation_quality="above margin" if low>-.01 else "below margin" if high<-.01 else "uncertain",
          mean_terminal=values(A,"terminal").mean(),reference_terminal=values(B,"terminal").mean(),
          jointly_successful=int(both.sum()),joint_step_ratio=float(y[both].mean()/x[both].mean()) if both.any() else None,
          pulses=values(A,"activations").sum(),treated=values(A,"treated").mean(),mean_excess_dose=values(A,"excess").mean(),
          reference_mean_excess_dose=values(B,"excess").mean(),aliases=sum(a["id"]==b["id"] for a,b in zip(A,B)))


def ledger():
    registries=("screen","calibration","selection","transfer","ablation","timing")
    seen=set()
    items=[];attempts=[]
    for stage in registries:
        cells=read(EXP/(stage+".json"))["spec"]["payload"]["cells"]
        keys={c["id"] for c in cells}
        ids=keys-seen
        seen|=keys
        records=[read(ROOT/k/"summary.json") for k in ids]
        for k in ids:
            p=ROOT/k/"failures.jsonl"
            if p.exists():
                attempts.extend(dict(stage=stage,id=k,**json.loads(s)) for s in p.open())
        items.append(dict(phase=stage,logical=len(cells),new_physical=len(ids),steps=sum(r["steps"] for r in records),
                          presentations=sum(r["presentations"] for r in records),active_seconds=sum(r["seconds"] for r in records)))
    e1=read("results/v2-e1/full-decision.json")
    items.insert(0,dict(phase="full E1",logical=12,new_physical=12,steps=e1["steps"],
                       presentations=e1["presentations"],active_seconds=e1["training_seconds"]))
    forks=load_rows("fork-outcomes.csv")
    items.insert(1,dict(phase="aggregate forks",logical=len(forks),new_physical=len(forks),steps=sum(int(r["steps"]) for r in forks),
                        presentations=sum(int(r["presentations"]) for r in forks),active_seconds=sum(float(r["active_seconds"]) for r in forks)))
    for batch in ("development","selection","transfer","ablation","timing"):
        with (OUT/(batch+"-queue.jsonl")).open() as f:
            for ln in f:
                r=json.loads(ln)
                if r["event"]=="failure":
                    attempts.append(dict(stage=batch,queue_attempt=r))
    for r in load_rows("fork-outcomes.csv"):
        p=Path("runs/coverage-branches")/r["source"]/("x"+r["gain"])/"failures.jsonl"
        if p.exists():
            attempts.extend(dict(stage="aggregate forks",**json.loads(s)) for s in p.open())
    table(OUT/"compute.csv",items)
    save_json(OUT/"failures.json",attempts)
    return items


def class_summary():
    names=dict(SOURCE_CLASSES,octmnist=("CNV","DME","DRUSEN","NORMAL"),pneumoniamnist=("NORMAL","PNEUMONIA"),
               cifar10=("airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"))
    all_groups=[]
    for stage in ("selection","transfer","ablation"):
        grouped={}
        for r in load_rows(stage+"-per-class.csv"):
            key=(r["setting"],r["method"],int(r["class_id"]))
            grouped.setdefault(key,[]).append(r)
        for (setting,method,k),members in grouped.items():
            finite=[int(r["signed_lag"]) for r in members if r["signed_lag"]!=""]
            all_groups.append(dict(stage=stage,setting=setting,method=method,class_id=k,
                class_name=names[SETTINGS[setting][0]][k],seeds=len(members),finite_lags=len(finite),
                train_first=sum(x>0 for x in finite),ties=finite.count(0),score_first=sum(x<0 for x in finite),
                train_only=sum(bool(r["train_onset"]) and not r["score_onset"] for r in members),
                score_only=sum(bool(r["score_onset"]) and not r["train_onset"] for r in members),
                neither=sum(not r["score_onset"] and not r["train_onset"] for r in members),
                median_finite_lag=float(np.median(finite)) if finite else None))
    table(OUT/"class-summary.csv",all_groups)


def run():
    d=discovery()
    dec=read(EXP/"selection-decision.json")["spec"]["payload"]
    gain=dec["transfer_controller_gain"]
    locks=read(EXP/"comparator-lock.json")["spec"]["payload"]
    from .matrix_selection import policies,locked_method
    contrasts=[];seed_effects=[]
    for stage in ("selection","transfer","ablation","timing"):
        rows=load_rows(stage+"-outcomes.csv")
        for setting in sorted(set(r["setting"] for r in rows)):
            batch=[r for r in rows if r["setting"]==setting]
            available=sorted({r["method"] for r in batch})
            if stage=="transfer":
                key=setting if setting in locks else "pooled"
                best=locked_method(key,locks,policies(key,locks,(gain,)))
                refs=["default","fixed",best] if best in available else ["default","fixed"]
                if f"matched{gain}" in available:
                    refs.append(f"matched{gain}")
            elif stage=="ablation":
                refs=["reference"]
            elif stage=="timing":
                refs=["conventional","ordinary-cadence"]
            else:
                refs=["default",dec["references"][setting],"matched5","matched2","reactive"]
            for ref in dict.fromkeys(refs):
                for m in available:
                    if m!=ref:
                        contrasts.append(dict(stage=stage,setting=setting,**pairs(batch,m,ref,306149)))
                        tested={r["seed"]:r for r in batch if r["method"]==m}
                        base={r["seed"]:r for r in batch if r["method"]==ref}
                        for seed in sorted(tested):
                            a,b=tested[seed],base[seed]
                            seed_effects.append(dict(stage=stage,setting=setting,seed=seed,method=m,reference=ref,
                                id=a["id"],reference_id=b["id"],hit=a["hit"],reference_hit=b["hit"],
                                confirm=a["confirm"],reference_confirm=b["confirm"],restricted=a["restricted"],
                                reference_restricted=b["restricted"],steps_saved=int(b["restricted"])-int(a["restricted"]),
                                seconds_saved=float(b["restricted_seconds"])-float(a["restricted_seconds"]),
                                terminal_difference=float(a["terminal"])-float(b["terminal"]),dose_difference=float(a["nominal"])-float(b["nominal"])))
    table(OUT/"paired-contrasts.csv",contrasts)
    table(OUT/"seed-effects.csv",seed_effects)
    dose=[]
    for stage in ("selection","transfer","ablation"):
        rows=load_rows(stage+"-outcomes.csv")
        for k in sorted({r["setting"] for r in rows}):
            for g in ((2,5) if stage=="selection" else (gain,)):
                a,b=(("reference","matched") if stage=="ablation" else (f"daar{g}",f"matched{g}"))
                aa=[float(r["excess"]) for r in rows if r["setting"]==k and r["method"]==a]
                bb=[float(r["excess"]) for r in rows if r["setting"]==k and r["method"]==b]
                if aa and bb:
                    diff=mean(bb)-mean(aa)
                    positive=mean(aa)>1e-10
                    dose.append(dict(stage=stage,setting=k,gain=g,controller=mean(aa),schedule=mean(bb),
                                difference=diff,relative=diff/mean(aa) if positive else None,
                                comparable=abs(diff)<=.20*mean(aa)+1e-10 if positive else abs(diff)<1e-10))
    table(OUT/"nominal-dose.csv",dose)
    class_summary()
    items=ledger()
    totals={k:sum(r[k] for r in items) for k in ("logical","new_physical","steps","presentations","active_seconds")}
    save_json(OUT/"final.json",dict(completed=now(),totals=totals,selection=dec,delayed_settings=d["qualified"],
              seed_bootstrap=20000,methodological_scope="validation only; fresh-seed uncertainty on fixed validation images"))
    return contrasts,items


if __name__=="__main__":
    run()

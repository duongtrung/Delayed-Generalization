"""Expand the prospective setting, trial and seed lists into immutable jobs."""
import json
import math
from pathlib import Path
from statistics import median,mean

from .data import digest
from .events import calibrate
from .matrix_policy import decide,new_state
from .matrix_train import EXP,OUT,ROOT,code_hash,read
from .train import hash_json,now,save_json,trajectory

DSETS={"P":"pathmnist","D":"dermamnist"}
SETTINGS={f"{k}{i}":(v,64,"cnn",f"S{i}") for k,v in DSETS.items() for i in range(1,5)}
SETTINGS.update(N28=("pneumoniamnist",28,"resnet18","S2"),CF=("cifar10",32,"cnn","S1"),
                O64=("octmnist",64,"cnn","S2"),O28=("octmnist",28,"cnn","S2"),
                N64=("pneumoniamnist",64,"cnn","S2"),PM=("pathmnist",28,"mlp","S2"),D28=("dermamnist",28,"cnn","S2"))
CORE=("P2","D4","N28","CF")
EXTRA=("O64","O28","N64","PM","D28")
TRANSFER=("N28","CF",*EXTRA)
ACTIVE=("daar","gap","loss")


def spec(family="fixed",lr=.001,decay=.01,**args):
    return dict(family=family,lr=lr,decay=decay,**args)


TRIALS={
    "default":spec(),"fixed-low":spec(decay=.001),"fixed-high":spec(decay=.1),
    "lr-low":spec(lr=.0003),"lr-high":spec(lr=.003),
    "pulse-1000x2":spec("schedule",onset=1000,duration=500,gain=2),
    "pulse-1000x5":spec("schedule",onset=1000,duration=500,gain=5),
    "pulse-500x5":spec("schedule",onset=500,duration=500,gain=5),
    "ema98x2":spec("grokfast",alpha=.98,gain=2),"ema98x1":spec("grokfast",alpha=.98,gain=1),
    "ema95x2":spec("grokfast",alpha=.95,gain=2),"cosine":spec("cosine"),
    **{f"gh-{f}":spec("ghiasi",factor=f) for f in (.01,.1,1.)},
    **{f"{k}{g}":spec(k,gain=g) for k in ("gap","loss","daar") for g in (2,5)}}


def freeze(name,payload):
    path=EXP/(name+".json")
    obj=dict(protocol_sha256=digest(EXP/"POLICIES.md"),payload=payload)
    if path.exists():
        old=read(path)
        if old["spec"]!=obj:
            raise ValueError(f"Freeze conflict for {name}")
    else:
        save_json(path,dict(created=now(),spec=obj))
    return payload


def config(setting,seed,policy,budget=None,target=None,monitor="common"):
    ds,size,arch,scenario=SETTINGS[setting]
    return dict(dataset=ds,size=size,arch=arch,scenario=scenario,scale=4 if scenario in ("S3","S4") else 1,
                seed=seed,device="mps",augmentation="horizontal_flip" if setting=="CF" else "none",
                batch=32 if arch=="resnet18" else 128,eval_batch=128,every=100,
                budget=budget or (2000 if arch=="resnet18" else 5000),policy=policy,monitor=monitor,
                target=target if policy["family"] in ACTIVE else None)


def cell(setting,seed,method,policy,targets=None,budget=None,monitor="common"):
    cfg=config(setting,seed,policy,budget,targets["balanced"]["value"] if targets else None,monitor)
    return dict(setting=setting,seed=seed,method=method,config=cfg,id=hash_json(cfg)[:20],targets=targets)


def jobs(stage,cells):
    return freeze(stage,dict(source_sha256=code_hash(),cells=cells))["cells"]


def e1_info():
    frozen=read("experiments/v2-e1/manifest.json")["cells"]
    cohorts={g:read(f"results/v2-e1/{g}-decision.json")["settings"] for g in ("scarce","full")}
    targets={g:read(f"results/v2-e1/{g}/targets.json") for g in cohorts}
    settings={}
    qualified=[]
    for group,items in cohorts.items():
        for r in items:
            key=r["dataset"][0].upper()+r["scenario"][1]
            settings[key]=targets[group][r["dataset"]]
            if r["recoverable"]>=2:
                qualified.append(key)
    qualified.sort(key=lambda k:(SETTINGS[k][3] in ("S3","S4"),k))
    chosen=qualified[:1]
    if chosen:
        other=[k for k in qualified[1:] if k[0]!=chosen[0][0]]
        chosen+=(other or qualified[1:])[:1]
    for fallback in ("P2","D4"):
        if len(chosen)<2 and fallback not in chosen:
            chosen.append(fallback)
    ordinary=next(k for k in ("D1","P1","D2") if k not in chosen)
    return frozen,settings,qualified,chosen+[ordinary]


def discovery():
    cells,targets,qualified,settings=e1_info()
    alarms=[]
    sources=[]
    for c in cells:
        cfg=c["config"]
        key=cfg["dataset"][0].upper()+cfg["scenario"][1]
        rows=trajectory(Path(c["directory"]))
        state=new_state()
        entries=[]
        treated=0
        for r in rows:
            out=decide(state,TRIALS["daar5"],r["step"],r["probe"]["accuracy"],r["control"],
                       targets[key]["balanced"]["value"])
            if out["active"] and r["step"]<cfg["budget"]:
                treated+=cfg["every"]
            if out["event"]=="enter" and r["step"]<cfg["budget"]:
                entries.append(r["step"])
        first=entries[0] if entries else None
        alarms.append(dict(id=c["run_id"],setting=key,seed=cfg["seed"],entries=entries,treated=treated))
        forced=key==settings[-1] and cfg["seed"]==11
        if (key in settings[:2] and first is not None) or forced:
            start=first
            if forced:
                fits=[r["probe"]["accuracy"] for r in rows]
                start=next((min(rows[i]["step"],3000) for i in range(2,len(rows)) if min(fits[i-2:i+1])>=.98),1000)
            p=Path(c["directory"])/"checkpoints"/f"{start:06}.pt"
            sources.append(dict(source_id=c["run_id"]+f"-u{start}",cell=c,setting=key,forced=forced,start=start,
                                end=min(start+2000,cfg["budget"]),pulse_updates=500,checkpoint=str(p),checkpoint_sha256=digest(p)))
    return freeze("development-sources",dict(targets=targets,qualified=qualified,settings=settings,alarms=alarms,sources=sources))


def matched(alarms,gain):
    starts=[r["entries"][0] for r in alarms if r["entries"]]
    dose=mean(r["treated"] for r in alarms)
    if not starts or not dose:
        return spec()
    duration=max(100,min(1000,int(100*math.floor(dose/100+.5))))
    onset=int(100*math.floor(median(starts)/100+.5))
    extra=dose*(-math.log1p(-.001*.01*gain)+math.log1p(-.001*.01))
    coefficient=-math.expm1(math.log1p(-.001*.01)-extra/duration)/.001
    return spec("schedule",onset=onset,duration=duration,gain=coefficient/.01)


def initial(stage):
    if stage=="calibration":
        return jobs(stage,[cell(k,seed,"default",TRIALS["default"]) for k in TRANSFER for seed in (71,72,73)])
    d=discovery()
    return jobs(stage,[cell(k,seed,name,s,d["targets"][k],2000) for k in d["settings"]
                       for seed in (11,22,33) for name,s in TRIALS.items()])


def transfer_targets():
    rows=initial("calibration")
    output={}
    for key in TRANSFER:
        paths=[ROOT/r["id"] for r in rows if r["setting"]==key]
        if any(read(p/"summary.json")["status"]!="complete" for p in paths):
            raise ValueError("Calibration is incomplete")
        prev=[trajectory(p) for p in paths]
        support=read(paths[0]/"runtime.json")["split"]["supports"]["score"]
        output[key]=calibrate(prev,len(support),max(support)/sum(support))
    return freeze("transfer-targets",output)

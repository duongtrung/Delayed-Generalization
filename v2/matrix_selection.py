"""Use earlier cohorts to lock whole policies, transfer controls and ablations."""
from functools import lru_cache
import math
from statistics import mean

from .events import characterize,milestone
from .matrix_design import ACTIVE,CORE,EXTRA,SETTINGS,TRIALS,cell,discovery,freeze,initial,jobs,matched,spec,transfer_targets
from .matrix_train import EXP,OUT,ROOT,read
from .report import table
from .train import hash_json,save_json,trajectory

FAMILIES={"fixed":("fixed",),"active-schedule":("schedule",),"grokfast":("grokfast",),
          "norm-adaptive":("ghiasi",),"reactive":("gap","loss"),"gap-only":("gap",),"loss-only":("loss",)}
CONVENTIONAL=("default","fixed","active-schedule","grokfast","norm-adaptive","cosine")


@lru_cache(maxsize=1024)
def events(run,target_balanced,target_accuracy,informative):
    p=ROOT/run
    summary=read(p/"summary.json")
    if summary["status"]!="complete":
        raise ValueError(f"Unfinished run {run}")
    cfg=read(p/"config.json")
    rows=trajectory(p)
    B=cfg["budget"]
    H=2400 if cfg["arch"]=="resnet18" else 480 if B==2000 else 1200
    target=dict(balanced=dict(value=target_balanced,informative=informative),accuracy=dict(value=target_accuracy))
    if cfg["monitor"]=="ordinary":
        hit=milestone(rows,"score","balanced",target_balanced)
        e=dict(phenotype="ordinary monitoring cadence",fit=None,balanced_event=hit,signed_onset_delay=None)
    else:
        e=characterize(rows,target)
        hit=e["balanced_event"]
    t=hit["confirm_seconds"] if hit else None
    failed=p/"failures.jsonl"
    return dict(status="complete",id=run,steps=B,hit=int(hit is not None),time_hit=int(t is not None and t<=H),
                onset=hit["onset"] if hit else None,confirm=hit["confirm"] if hit else None,
                confirm_seconds=t,fit_onset=e["fit"]["onset"] if e["fit"] else None,
                signed_lag=e["signed_onset_delay"],phenotype=e["phenotype"],restricted=hit["confirm"] if hit else B,
                restricted_seconds=min(t,H) if t is not None else H,horizon_seconds=H,seconds=summary["seconds"],
                terminal=rows[-1]["score"]["balanced"],terminal_accuracy=rows[-1]["score"]["accuracy"],
                last_weight_norm=rows[-1]["weight_norm"],nominal=rows[-1]["nominal"],
                excess=rows[-1]["nominal"]+B*math.log1p(-.001*.01),
                treated=sum(cfg["every"] for r in rows[:-1] if r["decision"]["active"]),
                activations=sum(r["decision"]["event"]=="enter" for r in rows[:-1]),
                failed_attempts=len(failed.read_text().splitlines()) if failed.exists() else 0,
                split=summary["split_sha256"],initial=summary["initial_sha256"],order=summary["sampler_sha256"],
                augmentation=summary["augmentation_sha256"])


def outcome(c):
    tg=c["targets"]
    return {k:c[k] for k in ("setting","method","seed")}|events(c["id"],tg["balanced"]["value"],
                                    tg["accuracy"]["value"],tg["balanced"]["informative"])


def aggregate(rows):
    return dict(hits=sum(r["hit"] for r in rows),n=len(rows),quality=mean(r["terminal"] for r in rows),
                steps=mean(r["restricted"] for r in rows),seconds=mean(r["restricted_seconds"] for r in rows),
                time_hits=sum(r["time_hit"] for r in rows))


def pick(rows,settings,ids):
    rows_by={(k,m):aggregate([r for r in rows if r["setting"]==k and r["method"]==m])
             for k in settings for m in set(ids)|{"default"}}
    ranks=[]
    for m in sorted(ids):
        pairs=[(rows_by[k,m],rows_by[k,"default"]) for k in settings]
        acceptable=all(a["hits"]>=b["hits"] and a["quality"]>=b["quality"]-.01 for a,b in pairs)
        steps=mean(a["steps"]/max(1,b["steps"]) for a,b in pairs)
        seconds=mean(a["seconds"]/max(1e-8,b["seconds"]) for a,b in pairs)
        missed=sum(max(0,b["hits"]-a["hits"]) for a,b in pairs)
        quality=mean(a["quality"]-b["quality"] for a,b in pairs)
        ranks.append((not acceptable,0 if acceptable else missed,0. if acceptable else -quality,steps,seconds,m))
    rank=min(ranks)
    return dict(id=rank[-1],guarded=not rank[0])


def screen_lock():
    frozen_path=EXP/"comparator-lock.json"
    if frozen_path.exists():
        return read(frozen_path)["spec"]["payload"]
    d=discovery()
    rows=[outcome(c) for c in initial("screen")]
    result={}
    for key in (*d["settings"],"pooled"):
        settings=d["settings"] if key=="pooled" else [key]
        winners={role:pick(rows,settings,[m for m,s in TRIALS.items() if s["family"] in families])
                 for role,families in FAMILIES.items()}
        allowed={"default","cosine"}|{winners[m]["id"] for m in CONVENTIONAL if m not in ("default","cosine")}
        winners["conventional"]=pick(rows,settings,allowed)
        alarms=[a for a in d["alarms"] if a["setting"] in settings]
        result[key]=dict(winners=winners,matched={str(g):matched(alarms,g) for g in (2,5)})
    table(OUT/"screen-outcomes.csv",rows)
    return freeze("comparator-lock",result)


def policies(key,locks,gains):
    w=locks[key]["winners"]
    result={k:TRIALS[w[k]["id"]] for k in ("fixed","active-schedule","grokfast","norm-adaptive","reactive")}
    result.update(default=TRIALS["default"],cosine=TRIALS["cosine"])
    for g in gains:
        result[f"daar{g}"]=TRIALS[f"daar{g}"]
        result[f"matched{g}"]=locks[key]["matched"][str(g)]
    return result


def selection_cells():
    d=discovery()
    locks=screen_lock()
    return jobs("selection",[cell(k,i,m,p,d["targets"][k]) for k in d["settings"] for i in (41,42,43)
                            for m,p in policies(k,locks,(2,5)).items()])


def locked_method(k,locks,methods):
    chosen=TRIALS[locks[k]["winners"]["conventional"]["id"]]
    return next(m for m in CONVENTIONAL if m in methods and methods[m]==chosen)


def compare(a,b):
    return 1-a/b if b else 0.


def selection_decision():
    path=EXP/"selection-decision.json"
    if path.exists():
        return read(path)["spec"]["payload"]
    d=discovery()
    rows=[outcome(c) for c in selection_cells()]
    locks=screen_lock()
    ks=d["settings"]
    refs={k:locked_method(k,locks,policies(k,locks,(2,5))) for k in ks}
    stats={(k,m):aggregate([r for r in rows if r["setting"]==k and r["method"]==m]) for k in ks for m in set(r["method"] for r in rows)}
    details=[]
    effects={}
    for m in sorted({r["method"] for r in rows}):
        changes=[]
        guard=True
        ordinary_ok=True
        for k in ks:
            a,b=stats[k,m],stats[k,refs[k]]
            effect=compare(a["steps"],b["steps"])
            wall=compare(a["seconds"],b["seconds"])
            good=a["hits"]>=b["hits"] and a["quality"]>=b["quality"]-.01
            guard &= good
            if k==ks[-1]:
                ordinary_ok=effect>=-.05 and wall>=-.05
            changes.append((effect,wall))
            details.append(dict(setting=k,method=m,reference=refs[k],step_change=effect,time_change=wall,
                                quality_delta=a["quality"]-b["quality"],hit_delta=a["hits"]-b["hits"],guard=good,**a))
        effects[m]=dict(guard=guard,ordinary_ok=ordinary_ok,steps=mean(x[0] for x in changes[:2]),
                        time=mean(x[1] for x in changes[:2]),each_step=[x[0] for x in changes[:2]])
    gains=[]
    reasons={}
    for g in (2,5):
        m=f"daar{g}"
        e=effects[m]
        reasons[m]=[]
        def require(ok,label):
            if not ok:
                reasons[m].append(label)
        require(all(k in d["qualified"] for k in ks[:2]) and any(SETTINGS[k][3] in ("S1","S2") for k in ks[:2]),"two qualifying delays including standard")
        require(e["guard"] and e["ordinary_ok"],"success, terminal quality and ordinary cost guardrails")
        require(e["steps"]>=.20 and min(e["each_step"])>0,"20% equally weighted step improvement and positive in both settings")
        require(e["time"]>0,"positive parallel time advantage")
        require(all(stats[k,m]["steps"]<stats[k,f"matched{g}"]["steps"] for k in ks[:2]),"earlier than matched timing in each setting")
        require(mean(compare(stats[k,m]["steps"],stats[k,"reactive"]["steps"]) for k in ks[:2])>0,"positive advantage over simple control")
        require(not any(effects[b]["guard"] and effects[b]["steps"]>=e["steps"] and effects[b]["time"]>=e["time"]
                        for b in CONVENTIONAL),"no equally effective conventional alternative")
        if not reasons[m]:
            gains.append(g)
    acceptable=[m for m in CONVENTIONAL if effects[m]["guard"] and effects[m]["ordinary_ok"]]
    conventional=sorted(acceptable,key=lambda m:(-effects[m]["steps"],-effects[m]["time"],CONVENTIONAL.index(m)))
    if gains:
        top=max(effects[f"daar{g}"]["steps"] for g in gains)
        gain=min((g for g in gains if effects[f"daar{g}"]["steps"]>=top-.02),key=lambda g:(-effects[f"daar{g}"]["time"],g))
        selected=f"daar{gain}";family="daar"
    else:
        gain=5
        selected=conventional[0] if conventional else None
        family="conventional" if selected else None
    result=dict(selected_family=family,selected=selected,transfer_controller_gain=gain,
                transfer_role="selected" if gains else "exploratory reference",qualified_settings=d["qualified"],
                references=refs,conventional_order=conventional,reasons=reasons,effects=effects)
    table(OUT/"selection-outcomes.csv",rows);table(OUT/"selection-comparisons.csv",details)
    return freeze("selection-decision",result)


def next_stage(stage):
    if stage=="selection":
        return selection_cells()
    d=discovery()
    locks=screen_lock()
    decision=selection_decision()
    g=decision["transfer_controller_gain"]
    tg=d["targets"]|transfer_targets()
    rows=[]
    if stage=="transfer":
        for k in (*CORE,*EXTRA):
            bank=policies(k if k in locks else "pooled",locks,(g,))
            if k in EXTRA:
                strongest=locked_method("pooled",locks,bank)
                bank={m:bank[m] for m in dict.fromkeys(("default","fixed",f"daar{g}",strongest))}
            for i in range(101,106):
                rows.extend(cell(k,i,m,p,tg[k]) for m,p in bank.items())
    elif stage=="ablation":
        for k in d["settings"]:
            bank=policies(k,locks,(g,))
            ref=bank[f"daar{g}"]
            arms={"reference":ref,"default":bank["default"],"matched":bank[f"matched{g}"],
                  "active-schedule":bank["active-schedule"],"always":spec("always",gain=g),
                  "other-gain":spec("daar",gain=2 if g==5 else 5),"short-pulse":ref|dict(duration=300),
                  "wider-band":ref|dict(band=.02),**{f"no-{v}":ref|dict(omit=v) for v in ("fit","gap","plateau")}}
            for i in (111,112,113):
                rows.extend(cell(k,i,m,p,tg[k]) for m,p in arms.items())
    elif stage=="timing":
        for k in d["settings"]:
            bank=policies(k,locks,(g,))
            strong=TRIALS[locks[k]["winners"]["conventional"]["id"]]
            rows.extend([cell(k,151,"reference",bank[f"daar{g}"],tg[k]),
                         cell(k,151,"conventional",strong,tg[k]),
                         cell(k,151,"ordinary-cadence",strong,tg[k],monitor="ordinary")])
    else:
        raise ValueError(stage)
    return jobs(stage,rows)

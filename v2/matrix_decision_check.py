"""Recompute bounded controller transitions from integer training/control counts."""
from fractions import Fraction as Q
from pathlib import Path

from .matrix_train import EXP,OUT,ROOT,read
from .train import save_json,trajectory


def rates(confusion):
    support=[sum(row) for row in confusion]
    correct=[r[i] for i,r in enumerate(confusion)]
    return Q(sum(correct),sum(support)),sum((Q(c,n) for c,n in zip(correct,support)),Q())/len(support)


def independently_replay(cfg,rows):
    spec=cfg["policy"];fam=spec["family"];step_size=cfg["every"]
    hist=[];ever_hit=False;in_pulse=False;count=0;expiry=0;earliest=0;treated=0
    up=down=loss_patience=0;best=None;mismatches=[]
    for r in rows:
        step=r["step"]
        train,_=rates(r["probe"]["confusion"]);raw,balanced=rates(r["control"]["confusion"])
        gap=train-raw
        hist.append((train,balanced))
        p=(sum(v[1] for v in hist[-3:])-sum(v[1] for v in hist[-6:-3]))/3 if len(hist)>=6 else None
        fit=len(hist)>=3 and min(v[0] for v in hist[-3:])>=Q(98,100)
        if len(hist)>=3 and all(float(v[1])>=cfg["target"] for v in hist[-3:]):
            ever_hit=True
        loss=r["control"]["loss"]
        improved=best is None or loss<=best-.001
        if improved:
            best=loss;loss_patience=0
        else:
            loss_patience+=1
        just_released=False
        if in_pulse:
            treated+=step_size
            improving=(gap<Q(5,100)) if fam=="gap" else (gap<Q(5,100) or p is not None and p>Q(1,100))
            down=down+1 if improving else 0
            release=step>=expiry or ever_hit
            if fam=="loss":
                release|=improved
            elif fam=="gap":
                release|=down>=2
            else:
                release|=train<Q(95,100) or p is not None and p<Q(-2,100) or down>=2
            if release:
                in_pulse=False;just_released=True;up=down=0;earliest=step+3*step_size
        if not (in_pulse or just_released or ever_hit) and count<2 and step>=earliest:
            if fam=="loss":
                eligible=loss_patience>=2;required=1
            elif fam=="gap":
                eligible=gap>=Q(1,10);required=2
            else:
                omit=spec.get("omit")
                band=Q(str(spec.get("band",.01)))
                eligible=(fit or omit=="fit") and (gap>=Q(1,10) or omit=="gap") and (omit=="plateau" or p is not None and abs(p)<=band)
                required=2
            up=up+1 if eligible else 0
            if up>=required:
                in_pulse=True;count+=1;up=down=0
                expiry=step+min(1000-treated,spec.get("duration",500))
        observed=r["decision"]
        if not (in_pulse==observed["active"] and treated==observed["treated"] and count==observed["pulses"]):
            mismatches.append(dict(step=step,expected_active=in_pulse,recorded_active=observed["active"],
                                   expected_pulses=count,recorded_pulses=observed["pulses"],gap=str(gap),progress=str(p)))
    return mismatches


def run(stages):
    checks={};size=0
    for stage in stages:
        cells=read(EXP/(stage+".json"))["spec"]["payload"]["cells"]
        for c in cells:
            if c["id"] in checks or c["config"]["policy"]["family"] not in ("daar","gap","loss"):
                continue
            rr=trajectory(ROOT/c["id"])
            size+=len(rr)
            checks[c["id"]]=independently_replay(c["config"],rr)
    output=dict(physical=len(checks),checks=size,disagreements={k:v for k,v in checks.items() if v})
    save_json(OUT/("controller-replay-"+"-".join(stages)+".json"),output)
    print(output["physical"],"policies,",size,"checks,",len(output["disagreements"]),"runs with differences",flush=True)
    return output


if __name__=="__main__":
    import sys
    run(sys.argv[1:] or ["screen","selection","ablation","transfer","timing"])

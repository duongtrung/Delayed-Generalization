"""Audit and analyze the preregistered PathMNIST class-recall replication."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import binomtest
import torch

from .characterization import class_milestones, verify_pairs
from .class_protocol import (AGGREGATE_TARGET, CLASSES, ORDINARY, SEEDS, aggregate_alarm,
                             class_alarm, class_event, paired_decision)
from .class_study import EXPERIMENT, MANIFEST, OUT, PILOT, locked_manifest, read
from .data import digest, load_data
from .events import characterize
from .report import audit, table
from .train import make_network, save_json, trajectory


GROUPS = CLASSES | ORDINARY
SENSITIVITIES = ((Fraction(7,10),3), (Fraction(4,5),3), (Fraction(3,4),2), (Fraction(3,4),4))


def discovery_cells():
    return [c for c in read(PILOT)["cells"] if c["batch_group"]=="scarce" and c["config"]["dataset"]=="pathmnist"]


def identify(cell):
    return dict(run_id=cell["run_id"],seed=cell["config"]["seed"],scale=cell["config"]["scale"])


def alarm_timing(alarm, event):
    if alarm is None: return "missed_positive_lag" if event["order"]=="train_first" else "no_alarm"
    if event["score_confirm"] is None: return "unresolved"
    if alarm<event["score_onset"]: return "before_onset"
    if alarm<event["score_confirm"]: return "during_streak"
    return "at_or_after_confirmation"


def alarms(cell, rows, cohort):
    # Strip scoring before passing a trajectory to either decision function.
    inputs=[{k:r[k] for k in ("step","probe","control")} for r in rows]
    original=aggregate_alarm(inputs)
    records=[]
    for name,k in GROUPS.items():
        event=class_event(rows,k)
        first=class_alarm(inputs,k)
        for detector,at in (("class",first),("aggregate",original)):
            records.append(dict(**identify(cell),cohort=cohort,class_name=name,detector=detector,alarm=at,
                                order=event["order"],score_onset=event["score_onset"],score_confirm=event["score_confirm"],
                                timing=alarm_timing(at,event),
                                lead_to_onset=event["score_onset"]-at if at is not None and event["score_onset"] is not None else None))
    return records


def discovery_replay():
    OUT.mkdir(parents=True,exist_ok=True)
    records=[]
    for c in discovery_cells():
        records.extend(alarms(c,trajectory(Path(c["directory"])),"discovery"))
    table(OUT/"discovery-alarms.csv",records)
    return records


def ordered_confidence(successes,total):
    lo,hi=binomtest(successes,total).proportion_ci(confidence_level=.95,method="exact")
    return [float(lo),float(hi)]


def spread(values):
    return dict(n=len(values),median=median(values),min=min(values),max=max(values)) if values else dict(n=0,median=None,min=None,max=None)


def classification(events):
    primary=[r for r in events if r["class_name"] in CLASSES]
    decision=paired_decision(primary)
    decision["by_scale"]=[]
    for name in GROUPS:
        for scale in (1,4):
            group=[r for r in events if (r["class_name"],r["scale"])==(name,scale)]
            positive=[r for r in group if r.get("order")=="train_first"]
            lags=[r["lag"] for r in group if r.get("lag") is not None]
            decision["by_scale"].append(dict(class_name=name,scale=scale,assigned=len(group),
                orders=dict(Counter(r.get("order","technical_failure") for r in group)),
                finite_lags=spread(lags),positive_lags=spread([r["lag"] for r in positive]),
                positive_ci95=ordered_confidence(len(positive),len(group)),
                long_lags=sum(r["lag"]>=500 for r in positive),
                retained_training_among_positives=sum(r["train_stayed_above"] for r in positive),
                retained_scoring_among_positives=sum(r["final_retained"] for r in positive),
                final_scoring_recall=spread([r["final_score"] for r in group if r["status"]=="complete"])))
        if name in CLASSES:
            s=decision["classes"][name]
            s["ci95"]=ordered_confidence(s["joint_positive"],s["assigned"])
    return decision


def integrity_index(cells):
    lines=[]
    for c in cells:
        directory=Path(c["directory"])
        files=[p for p in directory.iterdir() if p.suffix in (".json",".jsonl",".npz")]
        files.extend((directory/"observations").glob("*.json"))
        files.extend((directory/"checkpoints").glob("*.pt"))
        lines.extend(f"{digest(p)}  {p}" for p in sorted(files))
    path=OUT/"raw-sha256sums.txt"
    content="\n".join(lines)+"\n"
    if path.exists() and path.read_text()!=content:
        raise ValueError("A raw baseline file changed since the completed audit")
    if not path.exists():path.write_text(content)
    return dict(files=len(lines),sha256=digest(path))


def analyze():
    doc=locked_manifest()
    cells=doc["cells"]
    if not all((Path(c["directory"])/"summary.json").is_file() for c in cells):
        raise RuntimeError("The fixed baseline cohort is still running")
    OUT.mkdir(parents=True,exist_ok=True)
    timings=discovery_replay()
    data_ref=read("results/v2-e1/data-audit.json")["pathmnist"]
    original_hashes=data_ref["subsets"]["11"]["hashes"]
    targets=read("results/v2-e1/scarce/targets.json")["pathmnist"]
    if targets["balanced"]["value"]!=AGGREGATE_TARGET: raise ValueError("Aggregate target drift")
    summaries,events,curves,sensitivity,failures=[],[],[],[],[]
    for c in cells:
        run,rows,info=audit(c,doc)
        key=identify(c)
        directory=Path(c["directory"])
        failure_file=directory/"failures.jsonl"
        failed=[json.loads(line) for line in failure_file.read_text().splitlines()] if failure_file.exists() else []
        failures.extend(key|f for f in failed)
        summary=key|dict(status=run["status"],failed_attempts=len(failed))
        summaries.append(summary)
        if rows is None:
            events.extend(key|dict(status=run["status"],class_name=name) for name in GROUPS)
            continue
        if any(info["hashes"][k]!=original_hashes[k] for k in ("control","score")):
            raise ValueError("Changed validation halves")
        with np.load(directory/"indices.npz",allow_pickle=False) as ix:
            if len(np.unique(ix["train"]))!=1000 or not np.array_equal(ix["train"],ix["probe"]):
                raise ValueError("Training subset/probe mismatch")
        if info["archive_md5"]!=data_ref["release"]["archive_md5"]:raise ValueError("Changed data release")
        aggregate=characterize(rows,targets)
        score=aggregate["balanced_event"]
        summary.update(steps=run["steps"],seconds=run["seconds"],setup_seconds=run["last_setup_seconds"],
                       presentations=run["presentations"],grid_points=len(rows),subset_hash=info["hashes"]["train"],
                       **{k+"_seconds":v for k,v in run["times"].items()},
                       final_train=run["final_train"],final_score_raw=run["final_accuracy"],
                       final_score_balanced=run["final_balanced"],initial_weight_norm=rows[0]["weight_norm"],
                       final_weight_norm=rows[-1]["weight_norm"],aggregate_phenotype=aggregate["phenotype"],
                       restricted_steps=aggregate["restricted_steps"],target_confirm=score["confirm"] if score else None,
                       target_confirm_seconds=score["confirm_seconds"] if score else None,
                       signed_delay=aggregate["signed_onset_delay"])
        independent=class_milestones(rows,"pathmnist")
        for name,k in GROUPS.items():
            e=class_event(rows,k)
            checked=independent[k]
            for new,old in (("train_onset","train_onset"),("train_confirm","train_confirm"),
                            ("score_onset","score_onset"),("score_confirm","score_confirm"),("lag","signed_onset_delay")):
                if e[new]!=checked[old]:raise ValueError(f"Independent count calculation differs for {key} {name}")
            events.append(key|dict(class_name=name,status="complete",class_id=k,train_support=info["supports"]["probe"][k],
                                   score_support=info["supports"]["score"][k],**e))
            if name in CLASSES:
                for threshold,p in SENSITIVITIES:
                    se=class_event(rows,k,threshold,p)
                    sensitivity.append(key|dict(class_name=name,status="complete",threshold=str(threshold),
                                                persistence=p,**se))
            for r in rows:
                point=key|dict(class_name=name,step=r["step"],seconds=r["seconds"],presentations=r["presentations"],
                               weight_norm=r["weight_norm"],score_balanced=r["score"]["balanced"])
                for part in ("probe","control","score"):
                    conf=r[part]["confusion"][k]
                    point.update({part+"_correct":conf[k],part+"_support":sum(conf),
                                  part+"_recall":r[part]["recall"][k],part+"_margin":r[part]["mean_margin_by_class"][k]})
                curves.append(point)
        timings.extend(alarms(c,rows,"replication"))
    pairs=verify_pairs(cells,summaries)
    subset_hashes={r["subset_hash"] for r in summaries if r["status"]=="complete"}
    discovery_hashes={s["hashes"]["train"] for s in data_ref["subsets"].values()}
    completed_seeds={r["seed"] for r in summaries if r["status"]=="complete"}
    if len(subset_hashes)!=len(completed_seeds) or subset_hashes.intersection(discovery_hashes):
        raise ValueError("Fresh seeds did not produce fresh training allocations")
    decision=classification(events)
    decision.update(manifest_sha256=digest(MANIFEST),source_sha256=doc["source_sha256"],
                    completed=sum(r["status"]=="complete" for r in summaries),planned=len(cells),
                    steps=sum(r.get("steps",0) for r in summaries),presentations=sum(r.get("presentations",0) for r in summaries),
                    evaluation_points=sum(r.get("grid_points",0) for r in summaries),failed_attempts=len(failures),
                    seconds=sum(r.get("seconds",0) for r in summaries),raw_integrity=integrity_index(cells))
    if decision["completed"]==len(cells):
        decision["sensitivity"]={}
        for threshold,p in SENSITIVITIES:
            subset=[r for r in sensitivity if r["threshold"]==str(threshold) and r["persistence"]==p]
            decision["sensitivity"][f"{threshold}-p{p}"]=paired_decision(subset)
    comparison=[]
    for seed in SEEDS:
        for name in CLASSES:
            a,b=sorted((r for r in events if (r["seed"],r["class_name"])==(seed,name)),key=lambda r:r["scale"])
            both=a.get("lag") is not None and b.get("lag") is not None
            comparison.append(dict(seed=seed,class_name=name,standard_lag=a.get("lag"),enlarged_lag=b.get("lag"),
                                   enlarged_minus_standard=b["lag"]-a["lag"] if both else None,
                                   both_positive=a.get("order")==b.get("order")=="train_first"))
    for name,records in (("run-summary",summaries),("class-events",events),("class-curves",curves),
                         ("paired-lags",comparison),("sensitivity",sensitivity),("alarms",timings),("pair-integrity",pairs)):
        table(OUT/(name+".csv"),records)
    save_json(OUT/"failures.json",failures)
    save_json(OUT/"decision.json",decision)
    print(decision["gate"],{k:v["joint_positive"] for k,v in decision["classes"].items()},flush=True)
    return decision


@torch.inference_mode()
def replay(device):
    doc=locked_manifest()
    if read(OUT/"decision.json")["manifest_sha256"]!=digest(MANIFEST):
        raise ValueError("Different decision lineage")
    with (OUT/"class-events.csv").open() as f:records=list(csv.DictReader(f))
    checked=[]
    torch.set_num_threads(4)
    for c in doc["cells"]:
        relevant=[r for r in records if r["run_id"]==c["run_id"] and r["class_name"] in CLASSES and r["status"]=="complete"]
        if not relevant:continue
        cfg=c["config"]
        paths={}
        for r in relevant:
            for field,part in (("train_confirm","probe"),("score_confirm","score")):
                if r[field]:paths.setdefault(int(r[field]),set()).add(part)
        paths[cfg["budget"]]=set(("probe","score"))
        data,_,info=load_data(cfg|dict(device=device))
        directory=Path(c["directory"])
        original={r["step"]:r for r in trajectory(directory)}
        net=make_network(info["classes"],cfg["scale"]).to(device).eval()
        for step,parts in sorted(paths.items()):
            state=torch.load(directory/"checkpoints"/f"{step:06}.pt",map_location="cpu",weights_only=False)
            if state["source_sha256"]!=doc["source_sha256"] or state["config_sha256"]!=c["config_sha256"] or state["step"]!=step:
                raise ValueError("Checkpoint lineage mismatch")
            net.load_state_dict(state["network"])
            for part in sorted(parts):
                x,y=data[part]
                pred=torch.cat([net(piece).argmax(1).cpu() for piece in x.split(128)]).numpy()
                counts=np.bincount(y.cpu().numpy()*9+pred,minlength=81).reshape(9,9)
                expected=original[step][part]["confusion"]
                checked.append(dict(**identify(c),step=step,split=part,examples=len(y),
                                    match=bool(np.array_equal(counts,expected)),l1=int(abs(counts-expected).sum())))
    save_json(OUT/f"replay-{device}.json",checked)
    print(sum(r["match"] for r in checked),"/",len(checked),"exact on",device)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("analyze","replay","discovery-alarms"))
    p.add_argument("--device",default="cpu",choices=("cpu","mps"))
    args=p.parse_args()
    if args.action=="analyze":analyze()
    elif args.action=="discovery-alarms":discovery_replay()
    else: replay(args.device)

"""Matched discovery-checkpoint continuations for the registered class-level mechanism test."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import random
from statistics import mean
import time
import traceback

import numpy as np
import torch

from .class_protocol import CLASSES, class_alarm, class_event
from .class_report import discovery_cells, identify
from .class_study import EXPERIMENT, MANIFEST, OUT, locked_manifest, read
from .data import digest, load_data
from .report import table
from .train import (BatchStream, evaluate, hash_json, make_network, now, optimizer,
                    save_json, seed_all, sync, train_interval, trajectory)


PLAN=EXPERIMENT/"mechanism-manifest.json"
RESULTS=OUT/"mechanism"
ROOT=Path("runs/path-class-branches")
DOSES=(1,2,5)


def build_plan():
    doc=locked_manifest()
    decision=read(OUT/"decision.json")
    if decision["manifest_sha256"]!=digest(MANIFEST):raise ValueError("Different baseline decision lineage")
    eligible=decision["eligible_classes"]
    sources={}
    assigned=[]
    for cell in discovery_cells():
        base=Path(cell["directory"])
        rows=trajectory(base)
        history=[{k:r[k] for k in ("step","probe","control")} for r in rows]
        for cls in eligible:
            alarm=class_alarm(history,CLASSES[cls])
            record=identify(cell)|dict(class_name=cls,fork_step=alarm,source_id=None)
            if alarm is not None:
                sid=f"{cell['run_id']}-u{alarm:04}"
                record["source_id"]=sid
                if sid not in sources:
                    state=base/"checkpoints"/f"{alarm:06}.pt"
                    sources[sid]=dict(source_id=sid,cell=cell,start=alarm,end=min(alarm+2000,cell["config"]["budget"]),
                                      pulse_updates=500,checkpoint=str(state),checkpoint_sha256=digest(state),
                                      classes=[])
                sources[sid]["classes"].append(cls)
            assigned.append(record)
    spec=dict(registration_sha256=digest(MANIFEST),decision_sha256=digest(OUT/"decision.json"),
              training_sha256=doc["source_sha256"],implementation_sha256=digest(__file__),
              eligible_classes=eligible,multipliers=list(DOSES),assigned=assigned,sources=list(sources.values()))
    if PLAN.exists():
        existing=read(PLAN)
        if existing["specification"]!=spec:raise ValueError("An existing branch plan differs")
    else:
        save_json(PLAN,dict(created_utc=now(),specification=spec))
        (EXPERIMENT/"mechanism.sha256").write_text(f"{digest(PLAN)}  {PLAN.name}\n")
    if (EXPERIMENT/"mechanism.sha256").read_text().split()[0]!=digest(PLAN):
        raise ValueError("Changed branch manifest")
    return spec


def load_state(path):
    return torch.load(path,weights_only=False,map_location="cpu")


def restore(state, net, opt, stream, device):
    net.load_state_dict(state["network"])
    opt.load_state_dict(state["optimizer"])
    stream.restore(state["sampler"])
    torch.set_rng_state(state["torch_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    if device=="mps":torch.mps.set_rng_state(state["mps_rng"])


def stored_state(step,net,opt,stream,device,identity):
    return dict(step=step,branch_sha256=identity,network=net.state_dict(),optimizer=opt.state_dict(),
                sampler=stream.state(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),
                python_rng=random.getstate(),mps_rng=torch.mps.get_rng_state() if device=="mps" else None)


def decay_for_interval(cfg, start, previous, pulse, multiplier):
    return cfg["decay"]*(multiplier if previous<start+pulse else 1)


def run_arm(source, multiplier, data, classes, directory, *, stop_at=None):
    cfg=source["cell"]["config"]
    record=dict(source_id=source["source_id"],start=source["start"],end=source["end"],
                pulse_updates=source["pulse_updates"],multiplier=multiplier,checkpoint_sha256=source["checkpoint_sha256"],
                config_sha256=source["cell"]["config_sha256"],config=cfg)
    identity=hash_json(record)
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/"active.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config_path=directory/"config.json"
        if config_path.exists() and read(config_path)!=record:
            raise ValueError("Existing branch has a different specification")
        if not config_path.exists():save_json(config_path,record)
        summary_path=directory/"summary.json"
        if summary_path.exists() and read(summary_path)["status"]=="complete":return read(summary_path)
        started=now()
        tick=time.perf_counter()
        step=source["start"]
        try:
            seed_all(cfg["seed"],cfg["device"])
            net=make_network(classes,cfg["scale"]).to(cfg["device"])
            opt=optimizer(net,cfg)
            stream=BatchStream(len(data["train"][1]),cfg["seed"]+20000)
            rows=trajectory(directory)
            cpdir=directory/"checkpoints"
            cpdir.mkdir(exist_ok=True)
            elapsed=train_seconds=monitor_seconds=io_seconds=nominal=0.
            if rows:
                last=rows[-1];step=last["step"]
                state=load_state(cpdir/f"{step:06}.pt")
                if state["branch_sha256"]!=identity or state["step"]!=step:raise ValueError("Changed branch checkpoint")
                elapsed=last["active_after_save"]
                train_seconds=last["training_seconds"];monitor_seconds=last["monitor_seconds"]
                io_seconds=last["io_seconds"];nominal=last["nominal_dose"]
            else:
                if digest(source["checkpoint"])!=source["checkpoint_sha256"]:raise ValueError("Changed source checkpoint")
                state=load_state(source["checkpoint"])
                if state["config_sha256"]!=record["config_sha256"] or state["step"]!=step:
                    raise ValueError("Invalid source checkpoint lineage")
            restore(state,net,opt,stream,cfg["device"])
            sync(cfg["device"])
            setup=time.perf_counter()-tick
            active=time.perf_counter()
            for step in range(step+cfg["every"],source["end"]+1,cfg["every"]):
                previous=step-cfg["every"]
                decay=decay_for_interval(cfg,source["start"],previous,source["pulse_updates"],multiplier)
                opt.param_groups[0]["weight_decay"]=decay
                if opt.param_groups[1]["weight_decay"]!=0:raise ValueError("Excluded bias group received decay")
                section=time.perf_counter()
                loss,changes=train_interval(net,opt,stream,data["train"],cfg,cfg["every"])
                sync(cfg["device"])
                train_seconds+=time.perf_counter()-section
                section=time.perf_counter()
                metrics={part:evaluate(net,data[part],cfg["eval_batch"]) for part in ("probe","control","score")}
                sync(cfg["device"])
                monitor_seconds+=time.perf_counter()-section
                nominal-=cfg["every"]*math.log1p(-cfg["lr"]*decay)
                row=dict(step=step,seconds=elapsed+time.perf_counter()-active,**metrics,interval_training_loss=loss,
                         last_update=changes,weight_norm=math.sqrt(sum(v["weight_l2"]**2 for v in changes.values())),
                         applied_decay=decay,excluded_decay=0.,lr=cfg["lr"],nominal_dose=nominal,
                         presentations_since_fork=(step-source["start"])*cfg["batch"],training_seconds=train_seconds,
                         monitor_seconds=monitor_seconds)
                section=time.perf_counter()
                checkpoint=cpdir/f"{step:06}.pt"
                temporary=checkpoint.with_suffix(".tmp")
                torch.save(stored_state(step,net,opt,stream,cfg["device"],identity),temporary)
                temporary.replace(checkpoint)
                io_seconds+=time.perf_counter()-section
                row.update(active_after_save=elapsed+time.perf_counter()-active,io_seconds=io_seconds)
                save_json(directory/"observations"/f"{step:06}.json",row)
                rows.append(row)
                if stop_at==step and step<source["end"]:return None
            expected=list(range(source["start"]+cfg["every"],source["end"]+1,cfg["every"]))
            if [r["step"] for r in rows]!=expected:raise ValueError("Incomplete branch evaluation grid")
            result=dict(status="complete",branch_sha256=identity,started_this_attempt=started,ended=now(),
                        steps=source["end"]-source["start"],presentations=(source["end"]-source["start"])*cfg["batch"],
                        nominal_dose=nominal,training_seconds=train_seconds,monitor_seconds=monitor_seconds,
                        checkpoint_seconds=io_seconds,active_seconds=rows[-1]["active_after_save"] if rows else 0.,
                        last_setup_seconds=setup,observations=len(rows))
            save_json(summary_path,result)
            return result
        except BaseException:
            error=dict(status="failed",started=started,ended=now(),last_attempted_step=step,
                       attempt_seconds=time.perf_counter()-tick,error=traceback.format_exc())
            save_json(summary_path,error)
            with (directory/"failures.jsonl").open("a") as out:out.write(json.dumps(error)+"\n")
            raise


def arm_path(source,multiplier):
    return ROOT/source["source_id"]/f"decay-x{multiplier}"


def execute():
    plan=build_plan()
    cached_id=None
    for i,source in enumerate(plan["sources"]):
        cell=source["cell"]
        if cell["run_id"]!=cached_id:
            data,_,info=load_data(cell["config"]);cached_id=cell["run_id"]
        order=DOSES[i%3:]+DOSES[:i%3]
        for multiplier in order:
            result=run_arm(source,multiplier,data,info["classes"],arm_path(source,multiplier))
            print(source["source_id"],"decay ×",multiplier,result["steps"],"updates",flush=True)


def matching_state(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(matching_state(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return type(b) is type(a) and len(a)==len(b) and all(matching_state(x,y) for x,y in zip(a,b))
    return a==b


def verify_continuation(source,rows,original):
    original_by_step={r["step"]:r for r in original}
    checks=[]
    for r in rows:
        ref=original_by_step[r["step"]]
        checkpoint=f"{r['step']:06}.pt"
        branch=load_state(arm_path(source,1)/"checkpoints"/checkpoint)
        base=load_state(Path(source["cell"]["directory"])/"checkpoints"/checkpoint)
        checks.append(dict(source_id=source["source_id"],step=r["step"],
                           confusions_exact=all(r[k]["confusion"]==ref[k]["confusion"] for k in ("probe","control","score")),
                           model_exact=matching_state(branch["network"],base["network"]),
                           optimizer_exact=matching_state(branch["optimizer"],base["optimizer"]),
                           sampler_exact=matching_state(branch["sampler"],base["sampler"])))
    return checks


def pulse_contrasts(source, branches):
    """Matched geometry and class quality at expiry and follow-up."""
    sid = source["source_id"]
    states = {dose: {row["step"]: row for row in branches[sid, dose]} for dose in DOSES}
    points = {"pulse_end": min(source["start"] + source["pulse_updates"], source["end"]),
              "followup_end": source["end"]}
    results = []
    for when, step in points.items():
        base = states[1][step]
        for dose in (2, 5):
            pulse = states[dose][step]
            for name in source["classes"]:
                label = CLASSES[name]
                results.append(dict(source_id=sid, class_name=name, seed=source["cell"]["config"]["seed"],
                                    scale=source["cell"]["config"]["scale"], multiplier=dose, point=when, step=step,
                                    extra_nominal_log_shrink=pulse["nominal_dose"] - base["nominal_dose"],
                                    relative_weight_norm=pulse["weight_norm"] / base["weight_norm"] - 1,
                                    scoring_margin_difference=(pulse["score"]["mean_margin_by_class"][label]
                                                               - base["score"]["mean_margin_by_class"][label]),
                                    scoring_balanced_difference=pulse["score"]["balanced"] - base["score"]["balanced"],
                                    training_recall_difference=(pulse["probe"]["recall"][label]
                                                                - base["probe"]["recall"][label])))
    return results


def dose_decision(records,verified):
    results=[]
    for dose in (2,5):
        by_scale=[]
        for scale in (1,4):
            arms=sorted((r for r in records if r["multiplier"]==dose and r["scale"]==scale),key=lambda r:r["seed"])
            base=sorted((r for r in records if r["multiplier"]==1 and r["scale"]==scale),key=lambda r:r["seed"])
            if len(base)!=3 or [r["seed"] for r in base]!=[r["seed"] for r in arms]:
                raise ValueError("Incomplete class mechanism comparison")
            reference=mean(r["restricted_steps"] for r in base)
            tested=mean(r["restricted_steps"] for r in arms)
            by_scale.append(dict(scale=scale,triggered=sum(r["fork_step"] is not None for r in base),
                        base_hits=sum(r["score_confirm"] is not None for r in base),
                        arm_hits=sum(r["score_confirm"] is not None for r in arms),
                        base_mean_steps=reference,arm_mean_steps=tested,
                        step_improvement=1-tested/reference if reference else 0.,
                        macro_difference=mean(y["terminal_macro"]-x["terminal_macro"] for x,y in zip(base,arms)),
                        class_recall_difference=mean(y["terminal_recall"]-x["terminal_recall"] for x,y in zip(base,arms))))
        effect=mean(s["step_improvement"] for s in by_scale)
        enough=all(s["triggered"]>=2 for s in by_scale)
        guardrails=all(s["arm_hits"]>=s["base_hits"] and s["macro_difference"]>=-.01 for s in by_scale)
        qualifies=verified and enough and guardrails and all(s["step_improvement"]>0 for s in by_scale) and effect>=.20
        results.append(dict(multiplier=dose,verified=verified,enough_sources=enough,guardrails=guardrails,
                            equal_scale_step_improvement=effect,qualifies=qualifies,by_scale=by_scale))
    passing=sorted((r for r in results if r["qualifies"]),key=lambda r:(-r["equal_scale_step_improvement"],r["multiplier"]))
    disposition="PASS" if passing else "STOP" if verified and all(r["enough_sources"] for r in results) else "INCONCLUSIVE"
    return dict(gate=disposition,selected_multiplier=passing[0]["multiplier"] if passing else None,doses=results)


def analyze():
    plan=build_plan()
    RESULTS.mkdir(parents=True,exist_ok=True)
    cells={c["run_id"]:c for c in discovery_cells()}
    sources={s["source_id"]:s for s in plan["sources"]}
    original={k:trajectory(Path(c["directory"])) for k,c in cells.items()}
    branches={}
    checks=[];costs=[];captures=[];contrasts=[]
    for sid,source in sources.items():
        for mult in DOSES:
            root=arm_path(source,mult)
            summary=read(root/"summary.json")
            if summary["status"]!="complete":raise RuntimeError(f"Incomplete branch {root}")
            branch=trajectory(root)
            if [r["step"] for r in branch]!=list(range(source["start"]+100,source["end"]+1,100)):
                raise ValueError("Branch has an invalid observation grid")
            cfg=source["cell"]["config"]
            for r in branch:
                if (r["applied_decay"]!=decay_for_interval(cfg,source["start"],r["step"]-100,500,mult)
                        or r["excluded_decay"]!=0 or r["presentations_since_fork"]!=(r["step"]-source["start"])*cfg["batch"]):
                    raise ValueError("Branch schedule or budget mismatch")
                for part in ("probe","control","score"):
                    conf=np.asarray(r[part]["confusion"])
                    if not np.allclose(conf.diagonal()/conf.sum(1),r[part]["recall"],atol=1e-12,rtol=0):
                        raise ValueError("Branch class metrics do not match integer counts")
            if mult==1:checks.extend(verify_continuation(source,branch,original[source["cell"]["run_id"]]))
            branches[sid,mult]=branch
            failure_file=root/"failures.jsonl"
            failures=[json.loads(line) for line in failure_file.read_text().splitlines()] if failure_file.exists() else []
            costs.append(dict(source_id=sid,multiplier=mult,**summary,failed_attempts=len(failures),directory=str(root)))
            for r in branch:
                point = dict(source_id=sid, multiplier=mult, step=r["step"], seconds=r["seconds"],
                             macro=r["score"]["balanced"], weight_norm=r["weight_norm"],
                             decay=r["applied_decay"], nominal_dose=r["nominal_dose"])
                for name, label in CLASSES.items():
                    point[name + "_recall"] = r["score"]["recall"][label]
                    point[name + "_scoring_margin"] = r["score"]["mean_margin_by_class"][label]
                for layer, update in r["last_update"].items():
                    for quantity in ("weight_l2", "relative_radial", "relative_tangential"):
                        point[layer + "_" + quantity] = update[quantity]
                captures.append(point)
        contrasts.extend(pulse_contrasts(source, branches))
    outcomes=[]
    for assigned in plan["assigned"]:
        sid=assigned["source_id"]
        history=original[assigned["run_id"]]
        cls=assigned["class_name"]
        for mult in DOSES:
            if sid is not None:
                prefix=[r for r in history if r["step"]<=assigned["fork_step"]]
                later=branches[sid,mult]
                # Absolute elapsed times here are illustrative; this experiment measures
                # active time of each continuation separately.
                whole=prefix+[r|dict(seconds=prefix[-1]["seconds"]+r["seconds"]) for r in later]
            else:
                whole=history
            event=class_event(whole,CLASSES[cls])
            local_target_seconds=None
            if sid is not None and event["score_confirm"] is not None:
                local_target_seconds=next((r["seconds"] for r in later if r["step"]==event["score_confirm"]),0.)
            outcomes.append(assigned|dict(multiplier=mult,score_confirm=event["score_confirm"],
                        score_onset=event["score_onset"],restricted_steps=event["restricted_steps"],
                        seconds_from_fork_to_confirmation=local_target_seconds,
                        horizon=whole[-1]["step"],terminal_recall=event["final_score"],terminal_macro=whole[-1]["score"]["balanced"]))
    decision={}
    for cls in plan["eligible_classes"]:
        affected={a["source_id"] for a in plan["assigned"] if a["class_name"]==cls and a["source_id"]}
        verified=all(all(c[k] for k in ("model_exact","optimizer_exact","confusions_exact","sampler_exact"))
                     for c in checks if c["source_id"] in affected)
        decision[cls]=dose_decision([r for r in outcomes if r["class_name"]==cls],verified)
    for name,rows in (("continuation-checks",checks),("run-costs",costs),("class-outcomes",outcomes),
                      ("curves",captures),("pulse-effects",contrasts)):
        table(RESULTS/(name+".csv"),rows)
    result=dict(manifest_sha256=digest(PLAN),classes=decision,
                gate="PASS" if any(r["gate"]=="PASS" for r in decision.values()) else
                     "INCONCLUSIVE" if any(r["gate"]=="INCONCLUSIVE" for r in decision.values()) else "STOP",
                sources=len(sources),branches=len(costs),steps=sum(r["steps"] for r in costs),
                presentations=sum(r["presentations"] for r in costs),seconds=sum(r["active_seconds"] for r in costs),
                failed_attempts=sum(r["failed_attempts"] for r in costs),verified_grids=len(checks),
                all_continuations_exact=all(all(c[k] for k in ("model_exact","optimizer_exact","confusions_exact","sampler_exact")) for c in checks) if checks else None)
    save_json(RESULTS/"decision.json",result)
    print(result["gate"],len(costs),"branches",result["steps"],"updates",flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","run","analyze"))
    action=p.parse_args().action
    if action=="plan":print(len(build_plan()["sources"]),"eligible discovery sources")
    elif action=="run":execute()
    else:analyze()

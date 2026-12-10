"""Audit E1 records and evaluate its registered development decision rules offline."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from .events import calibrate,characterize
from .labels import CLASSES
from .study import OUT,EXP,DATASETS
from .train import hash_json,save_json,trajectory
from .data import index_digest,digest
from .characterization import class_milestones, diagnostic_plots, verify_pairs


def table(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader();writer.writerows(rows)


def audit(cell, manifest):
    d=Path(cell["directory"])
    if not (d/"summary.json").exists():raise RuntimeError(f"Unfinished cell {d}")
    cfg=json.loads((d/"config.json").read_text())
    run=json.loads((d/"summary.json").read_text())
    if cfg!=cell["config"] or hash_json(cfg)!=cell["config_sha256"]:raise ValueError(f"Config mismatch {d}")
    if run["status"]!="complete":return run,None,None
    runtime=json.loads((d/"runtime.json").read_text())
    if runtime["source_sha256"]!=manifest["source_sha256"]:raise ValueError(f"Core mismatch {d}")
    rows=trajectory(d); info=runtime["split"]
    with np.load(d/"indices.npz",allow_pickle=False) as ix:
        if np.intersect1d(ix["control"],ix["score"]).size or any(index_digest(ix[k])!=v for k,v in info["hashes"].items()):
            raise ValueError(f"Split mismatch {d}")
    steps=[r["step"] for r in rows]
    if steps!=list(range(0,cfg["budget"]+1,cfg["every"])) or run["steps"]!=steps[-1]:
        raise ValueError(f"Budget mismatch {d}")
    old=0.
    for r in rows:
        s=r["step"]
        if not (d/"checkpoints"/f"{s:06}.pt").is_file() or r["seconds"]<=old or r["presentations"]!=s*cfg["batch"]:
            raise ValueError(f"Checkpoint, timing or presentations mismatch {d} {s}")
        old=r["seconds"]
        for split in ("probe","control","score"):
            m=r[split]; conf=np.asarray(m["confusion"]); support=np.asarray(info["supports"][split])
            if (conf.dtype.kind not in "iu" or np.any(conf<0) or not np.array_equal(conf.sum(1),support)
                    or not np.allclose(m["recall"],conf.diagonal()/support,atol=1e-12,rtol=0)
                    or not np.isclose(m["balanced"],(conf.diagonal()/support).mean(),atol=1e-12,rtol=0)
                    or m["accuracy"]!=conf.trace()/support.sum()):
                raise ValueError(f"Invalid {split} confusion or metrics {d} {s}")
    return run,rows,info


def plots(records,raw,targets,out,*,synthetic=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    specs=[("probe","accuracy","Training accuracy","#37465e"),("control","balanced","Control balanced","#287b52"),
           ("score","balanced","Scoring balanced","#a34413")]
    for domain,axisname in [("step","Optimizer updates"),("seconds","Elapsed seconds")]:
        fig,grid=plt.subplots(4,3,figsize=(12,10),sharey=True,layout="constrained")
        settings=sorted(set((r["dataset"],r["scenario"]) for r in records))
        for i,(ds,scenario) in enumerate(settings):
            selected=sorted((r for r in records if (r["dataset"],r["scenario"])==(ds,scenario)),key=lambda r:r["seed"])
            for j,rec in enumerate(selected):
                ax=grid[i,j]; rows=raw.get(rec["run_id"])
                if not rows:
                    ax.text(.5,.5,rec["status"],ha="center",transform=ax.transAxes);continue
                for part,field,label,color in specs:
                    ax.plot([r[domain] for r in rows],[r[part][field] for r in rows],label=label,c=color,lw=1.5)
                for key,part,field,marker in (("fit_confirm","probe","accuracy","o"),("target_confirm","score","balanced","D")):
                    s=rec[key]
                    if s is not None:
                        r=next(r for r in rows if r["step"]==s)
                        ax.scatter(r[domain],r[part][field],marker=marker,s=25,color="#151515",zorder=4)
                ax.axhline(targets[ds]["balanced"]["value"],ls=":",color="#a34413",lw=.8)
                ax.set_ylim(-.02,1.04);ax.yaxis.set_major_formatter(PercentFormatter(1))
                if not i:ax.set_title(f"Seed {rec['seed']}")
                if not j:ax.set_ylabel(f"{ds} · {scenario}\nAccuracy")
                if i==len(settings)-1:ax.set_xlabel(axisname)
                ax.spines[["top","right"]].set_visible(False)
        title="Synthetic fixture trajectories" if synthetic else "E1 development trajectories at the registered budget"
        fig.suptitle(title+"\nDots and diamonds mark three-reading fit and target confirmations.",fontsize=13)
        handles,labels=grid[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,ncols=3,loc="outside lower center",frameon=False)
        fig.savefig(out/f"curves-{domain}.png",dpi=145);fig.savefig(out/f"curves-{domain}.pdf");plt.close(fig)

    for ds in DATASETS:
        fig,axes=plt.subplots(3,3,figsize=(12,8),sharex=True,sharey=True,layout="constrained")
        dsruns=[r for r in records if r["dataset"]==ds and r["status"]=="complete"]
        if not dsruns:
            plt.close(fig);continue
        for k,ax in enumerate(axes.flat):
            if k>=len(CLASSES[ds]):
                ax.set_visible(False);continue
            for scale,color in ((1,"#365c89"),(4,"#b24b18")):
                runs=[raw[r["run_id"]] for r in dsruns if r["scale"]==scale]
                if not runs:continue
                steps=[a["step"] for a in runs[0]]
                values=np.asarray([[a["score"]["recall"][k] for a in rows] for rows in runs])
                ax.fill_between(steps,values.min(0),values.max(0),color=color,alpha=.12)
                ax.plot(steps,np.median(values,axis=0),color=color,label=f"×{scale}")
            import textwrap
            ax.set_title(textwrap.fill(CLASSES[ds][k],32),fontsize=10)
            ax.set_ylim(-.02,1.03);ax.yaxis.set_major_formatter(PercentFormatter(1))
            if k%3==0:ax.set_ylabel("Scoring recall")
            if k+3>=len(CLASSES[ds]):ax.set_xlabel("Optimizer updates");ax.tick_params(labelbottom=True)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,ncols=2,loc="outside lower center",frameon=False)
        kind="synthetic fixture seeds" if synthetic else "development seeds"
        fig.suptitle(f"{ds} · Scoring recall by class\nMedian and range across the {kind}")
        fig.savefig(out/f"{ds}-class-recall.png",dpi=145);plt.close(fig)


def analyze(group):
    doc=json.loads((EXP/"manifest.json").read_text())
    if digest(EXP/"DESIGN.md")!=doc["decision_rules_sha256"]:raise ValueError("Decision rules differ")
    cells=[c for c in doc["cells"] if c["batch_group"]==group]
    if len({c["run_id"] for c in cells})!=len(cells) or len({c["directory"] for c in cells})!=len(cells):
        raise ValueError("Duplicate run ID or directory")
    out=OUT/group;out.mkdir(parents=True,exist_ok=True)
    staged={c["run_id"]:audit(c,doc) for c in cells}
    raw={k:v[1] for k,v in staged.items() if v[1] is not None}
    targets={}
    for ds in DATASETS:
        refs=[c for c in cells if c["config"]["dataset"]==ds and c["config"]["scale"]==1]
        complete=[staged[c["run_id"]] for c in refs if c["run_id"] in raw]
        if len(complete)==3:
            support=complete[0][2]["supports"]["score"]
            targets[ds]=calibrate([v[1] for v in complete],len(support),max(support)/sum(support))
    save_json(out/"targets.json",targets)
    summaries,curves,classes,diagnostics,sensitivity,class_events=[],[],[],[],[],[]
    for c in cells:
        name=c["run_id"];cfg=c["config"]
        run,rows,info=staged[name]
        key=dict(run_id=name,dataset=cfg["dataset"],scenario=cfg["scenario"],scale=cfg["scale"],seed=cfg["seed"])
        failure_path=Path(c["directory"])/"failures.jsonl"
        failures=[json.loads(line) for line in failure_path.read_text().splitlines()] if failure_path.exists() else []
        r=dict(**key,status=run["status"],failed_attempts=len(failures),failed_attempt_seconds=sum(f["attempt_seconds"] for f in failures))
        summaries.append(r)
        if rows is None:
            r.update(failure=run.get("error"),phenotype="technical_failure",restricted_steps=cfg["budget"])
            continue
        for d in rows:
            point=dict(**key,step=d["step"],seconds=d["seconds"],presentations=d["presentations"],passes=d["passes"])
            row=dict(**point,weight_norm=d["weight_norm"],lr=d["lr"],decay=d["weight_decay"],
                     interval_training_loss=d["interval_training_loss"],train_control_gap=d["probe"]["accuracy"]-d["control"]["accuracy"])
            for part in ("probe","control","score"):
                for m in ("accuracy","balanced","loss","entropy","centered_logit_rms"):
                    row[part+"_"+m]=d[part][m]
            curves.append(row)
            for k in range(info["classes"]):
                cr=dict(**point,class_id=k)
                for split in ("probe","control","score"):
                    conf=d[split]["confusion"][k]
                    cr.update({split+"_correct":conf[k],split+"_support":sum(conf),
                               split+"_recall":d[split]["recall"][k],split+"_margin":d[split]["mean_margin_by_class"][k]})
                classes.append(cr)
            for layer in d["layer_weight_norms"]:
                diagnostics.append(dict(**point,layer=layer,weight_l2=d["layer_weight_norms"][layer],
                                       **{k:v for k,v in d["last_update"].get(layer,{}).items() if k!="weight_l2"}))
        class_events.extend(key|v for v in class_milestones(rows,cfg["dataset"]))
        t=targets.get(cfg["dataset"])
        r.update(steps=run["steps"],seconds=run["seconds"],presentations=run["presentations"],
                 final_train=run["final_train"],final_score_balanced=run["final_balanced"],final_score_raw=run["final_accuracy"],
                 final_score_loss=rows[-1]["score"]["loss"],initial_weight_norm=rows[0]["weight_norm"],
                 final_weight_norm=rows[-1]["weight_norm"],setup_seconds=run["last_setup_seconds"],
                 **{k+"_seconds":v for k,v in run["times"].items()})
        if not t:
            r.update(phenotype="missing_calibration",fit_confirm=None,target_confirm=None);continue
        e=characterize(rows,t)
        def val(event,key):return (event or {}).get(key)
        r.update(phenotype=e["phenotype"],fit_onset=val(e["fit"],"onset"),fit_confirm=val(e["fit"],"confirm"),
                 fit_onset_seconds=val(e["fit"],"onset_seconds"),target_onset_seconds=val(e["balanced_event"],"onset_seconds"),
                 fit_confirm_seconds=val(e["fit"],"confirm_seconds"),target_onset=val(e["balanced_event"],"onset"),
                 target_confirm=val(e["balanced_event"],"confirm"),target_confirm_seconds=val(e["balanced_event"],"confirm_seconds"),
                 signed_delay=e["signed_onset_delay"],normalized_delay=e["fraction_time_to_target"],
                 raw_target_confirm=val(e["raw_event"],"confirm"),followup=e["observed_steps_after_fit"],
                 restricted_steps=e["restricted_steps"],censored=e["censored"],score_auc=e["score_curve_area"],
                 plateau_start=val(e["plateau"],"start"),plateau_end=val(e["plateau"],"end"),
                 plateau_gain=val(e["plateau"],"recovery_gain"))
        confirmed=e["balanced_event"]
        r["target_presentations"]=confirmed["confirm"]*cfg["batch"] if confirmed else None
        r["target_passes"]=r["target_presentations"]/sum(info["supports"]["train"]) if confirmed else None
        r["signed_delay_seconds"]=(confirmed["onset_seconds"]-e["fit"]["onset_seconds"]
                                   if confirmed and e["fit"] else None)
        for fit,level in ((.95,.90),(.98,.95)):
            v={k:dict(m,value=m["floor"]+level*(m["reference"]-m["floor"])) for k,m in t.items()}
            se=characterize(rows,v,fit)
            sensitivity.append(dict(**key,fit_threshold=fit,attainable_fraction=level,target=v["balanced"]["value"],
                                    phenotype=se["phenotype"],signed_delay=se["signed_onset_delay"],
                                    fit_confirm=val(se["fit"],"confirm"),target_confirm=val(se["balanced_event"],"confirm")))
    for ds in DATASETS:
        group_rows=[r for r in summaries if r["dataset"]==ds]
        completed_times=[r["seconds"] for r in group_rows if r["status"]=="complete"]
        common_horizon=min(completed_times) if completed_times else None
        for r in group_rows:
            r["common_wall_horizon"]=common_horizon
            confirm=r.get("target_confirm_seconds")
            r["restricted_seconds"]=min(confirm,common_horizon) if confirm is not None else common_horizon
            if common_horizon is not None and r["run_id"] in raw:
                measured=raw[r["run_id"]]
                times=[0.,*[p["seconds"] for p in measured]]
                scores=[measured[0]["score"]["balanced"],*[p["score"]["balanced"] for p in measured]]
                grid=[t for t in times if t<common_horizon]+[common_horizon]
                r["score_time_auc"]=float(np.trapezoid(np.interp(grid,times,scores),grid)/common_horizon)
    for r,c in zip(summaries,cells,strict=True):
        save_json(out/"runs"/r["run_id"]/"summary.json",dict(**r,resolved_config=c["config"],source_sha256=doc["source_sha256"],
                  config_sha256=c["config_sha256"],raw_directory=c["directory"],targets=targets.get(r["dataset"])))
    pairs=verify_pairs(cells,summaries)
    for name,rs in (("run-summary",summaries),("curves",curves),("class-curves",classes),("class-milestones",class_events),
                    ("initialization-pairs",pairs),("layer-updates",diagnostics),("sensitivity",sensitivity)):
        table(out/f"{name}.csv",rs)
    settings=[]
    for ds in DATASETS:
        for scale in (1,4):
            sr=[r for r in summaries if r["dataset"]==ds and r["scale"]==scale]
            valid=[r for r in sr if r.get("restricted_steps") is not None]
            srout=dict(dataset=ds,scenario=sr[0]["scenario"],scale=scale,planned=len(sr),complete=sum(r["status"]=="complete" for r in sr),
                       fit=sum(r.get("fit_confirm") is not None for r in sr),hit=sum(r.get("target_confirm") is not None for r in sr),
                       positive_signed=sum((r.get("signed_delay") or 0)>0 for r in sr),
                       recoverable=sum(r.get("phenotype")=="recoverable_delay" for r in sr),
                       median_restricted_steps=median([r["restricted_steps"] for r in valid]) if valid else None,
                       restricted_mean_steps=sum(r["restricted_steps"] for r in valid)/len(valid) if valid else None,
                       common_wall_horizon=sr[0]["common_wall_horizon"],
                       restricted_mean_seconds=sum(r["restricted_seconds"] for r in valid)/len(valid)
                       if valid and sr[0]["common_wall_horizon"] is not None else None)
            settings.append(srout)
    table(out/"settings.csv",settings)
    qualified=[r for r in settings if r["recoverable"]>=2]
    incomplete=(len(targets)!=2 or any(not t["balanced"]["informative"] for t in targets.values())
                or any(r["status"]!="complete" for r in summaries))
    passed=len(qualified)>=2 and any(r["scale"]==1 for r in qualified)
    gate="INCONCLUSIVE" if incomplete else ("PASS" if passed else ("REVISE" if qualified else "STOP"))
    decision=dict(group=group,gate=gate,release_full=bool(qualified) and not incomplete,
                  settings=settings,training_seconds=sum(r.get("seconds",0) for r in summaries),
                  steps=sum(r.get("steps",0) for r in summaries),presentations=sum(r.get("presentations",0) for r in summaries))
    save_json(OUT/(group+"-decision.json"),decision)
    if len(targets)==2:
        plots(summaries,raw,targets,out)
        diagnostic_plots(summaries,raw,out)
    print(json.dumps(decision,indent=2))
    return decision


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group",choices=("scarce","full"),default="scarce")
    analyze(p.parse_args().group)

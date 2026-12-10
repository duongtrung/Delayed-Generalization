"""Generate the class-replication report and research figures from audited outputs."""
from collections import Counter
import csv
from pathlib import Path
from statistics import median

import numpy as np

from .class_protocol import CLASSES, SEEDS
from .class_study import EXPERIMENT, OUT, read


NAMES={"MUC":"Mucus","NORM":"Normal colon mucosa","ADI":"Adipose"}
REPORT=Path("PATHMNIST_CLASS_FOLLOWUP.md")


def rows(path):
    with path.open() as f:return list(csv.DictReader(f))


def percentage(x):
    return f"{100*x:.1f}%"


def number(x):
    return "—" if x is None else f"{x:,.0f}"


def span(values):
    return f"{number(values['median'])} [{number(values['min'])}, {number(values['max'])}]" if values["n"] else "—"


def primary_figures(events,curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,axes=plt.subplots(2,2,figsize=(11,6.7),sharex=True,sharey=True,layout="constrained")
    for i,cls in enumerate(CLASSES):
        for j,scale in enumerate((1,4)):
            ax=axes[i,j]
            subset=[r for r in curves if r["class_name"]==cls and int(r["scale"])==scale]
            seed_list=sorted({int(r["seed"]) for r in subset})
            if seed_list:
                traces=[sorted((r for r in subset if int(r["seed"])==s),key=lambda r:int(r["step"])) for s in seed_list]
                x=[int(r["step"]) for r in traces[0]]
                for field,label,color in (("probe_recall","Training","#345b83"),("score_recall","Scoring","#a84118")):
                    vals=np.asarray([[float(r[field]) for r in trace] for trace in traces])
                    ax.fill_between(x,vals.min(0),vals.max(0),color=color,alpha=.12,lw=0)
                    ax.plot(x,np.median(vals,axis=0),color=color,lw=1.8,label=label)
            ax.axhline(.75,ls="--",lw=.9,c="#444",label="75% target")
            ax.set_title(f"{NAMES[cls]} · ×{scale}")
            ax.set_ylim(-.03,1.04);ax.yaxis.set_major_formatter(PercentFormatter(1))
            if not j:ax.set_ylabel("Class recall")
            if i==1:ax.set_xlabel("Optimizer updates")
            ax.spines[["top","right"]].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=3,loc="outside lower center",frameon=False)
    fig.suptitle("PathMNIST · Median and range across fresh training seeds")
    for ext in ("pdf","png"):fig.savefig(OUT/f"recall-curves.{ext}",dpi=155)
    plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(9,6.5),sharex=True,layout="constrained")
    for ax,cls in zip(axes,CLASSES,strict=True):
        block={(int(r["seed"]),int(r["scale"])):r for r in events if r["class_name"]==cls}
        ax.axhline(0,c="#777",lw=.8)
        for i,seed in enumerate(SEEDS):
            xs=[];ys=[]
            for scale,offset,color,marker in ((1,-.12,"#315e87","o"),(4,.12,"#a84418","D")):
                v=block[seed,scale].get("lag")
                if v not in (None,""):
                    xs.append(i+offset);ys.append(int(v))
                    ax.scatter(i+offset,int(v),c=color,marker=marker,s=42,zorder=3)
                else:
                    ax.plot(i+offset,.025,"x",c=color,transform=ax.get_xaxis_transform(),clip_on=False)
            if len(xs)==2:ax.plot(xs,ys,c="#a5a9af",lw=1,zorder=1)
        ax.set_title(NAMES[cls]);ax.set_ylabel("Scoring − training\nonset (updates)")
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xticks(range(len(SEEDS)),SEEDS)
    axes[-1].set_xlabel("Paired training seed")
    from matplotlib.lines import Line2D
    symbols = [("#315e87", "o", "Standard ×1"), ("#a84418", "D", "Enlarged ×4")]
    if any(r.get("lag") in (None, "") for r in events if r["class_name"] in CLASSES):
        symbols.append(("#555", "x", "Onset unobserved on a split"))
    items = [Line2D([], [], color=c, marker=m, ls="none", label=t) for c, m, t in symbols]
    fig.legend(handles=items,loc="outside lower center",ncols=3,frameon=False)
    fig.suptitle("Signed lags at 75% recall · three consecutive evaluations")
    for ext in ("pdf","png"):fig.savefig(OUT/f"paired-lags.{ext}",dpi=155)
    plt.close(fig)


def mechanism_figure(outcomes):
    if not outcomes:return
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    classes=list(dict.fromkeys(r["class_name"] for r in outcomes))
    fig,axes=plt.subplots(len(classes),2,squeeze=False,figsize=(10,3.2*len(classes)+.7),layout="constrained",sharey=True)
    for i,cls in enumerate(classes):
        for j,scale in enumerate((1,4)):
            ax=axes[i,j]
            base={(int(r["seed"]),int(r["multiplier"])):r for r in outcomes if r["class_name"]==cls and int(r["scale"])==scale}
            ax.axhline(0,color="#777",lw=.8)
            for idx,seed in enumerate((11,22,33)):
                for dose,offset,color,marker in ((2,-.12,"#315e87","o"),(5,.12,"#a84418","D")):
                    row=base[seed,dose]
                    delta=int(row["restricted_steps"])-int(base[seed,1]["restricted_steps"])
                    ax.scatter(idx+offset,delta,edgecolors=color,facecolors=color if row["fork_step"] else "none",marker=marker,s=50)
                    if not row["score_confirm"]:
                        ax.scatter(idx+offset,delta,color="#29232c",marker="x",s=96,linewidths=1.6,zorder=4)
            ax.set_xticks(range(3),(11,22,33));ax.set_xlabel("Discovery seed");ax.set_title(f"{NAMES[cls]} · initial scale ×{scale}")
            if not j:ax.set_ylabel("Pulse − continuation\nrestricted updates")
            ax.spines[["top","right"]].set_visible(False)
    if axes[0,0].get_ylim()[1] - axes[0,0].get_ylim()[0] < 1:
        axes[0,0].set_ylim(-100, 100)
    items=[Line2D([],[],marker=m,ls="none",markerfacecolor=c,markeredgecolor=e,label=t)
           for m,c,e,t in (("o","#315e87","#315e87","2× decay"),("D","#a84418","#a84418","5× decay"),("o","none","#555","No alarm"))]
    if any(not r["score_confirm"] for r in outcomes if int(r["multiplier"]) != 1):
        items.append(Line2D([], [], marker="x", ls="none", color="#29232c", label="Target missed at horizon"))
    fig.legend(handles=items,loc="outside lower center",ncols=len(items),frameon=False)
    fig.suptitle("Class-alarm checkpoint comparison · negative values reach the target sooner")
    for ext in ("pdf","png"):fig.savefig(OUT/"mechanism"/f"paired-costs.{ext}",dpi=155)
    plt.close(fig)


def write_report():
    decision=read(OUT/"decision.json");mechanism=read(OUT/"mechanism"/"decision.json")
    events=rows(OUT/"class-events.csv"); curves=rows(OUT/"class-curves.csv"); runs=rows(OUT/"run-summary.csv")
    alerts=rows(OUT/"alarms.csv");paired=rows(OUT/"paired-lags.csv")
    outcomes=rows(OUT/"mechanism"/"class-outcomes.csv") if mechanism["sources"] else []
    primary_figures(events,curves)
    mechanism_figure(outcomes)
    lines=["# PathMNIST · Fresh-seed replication of class-recall delays","",
        f"**Phase 1 decision — {decision['gate']}.** Mucus had a training-first lag at both initialization scales in **{decision['classes']['MUC']['joint_positive']}/8** paired seeds. Normal colon mucosa did so in **{decision['classes']['NORM']['joint_positive']}/8**. Each class required six such pairs. The prespecified mechanism comparison returned **{mechanism['gate']}**. All results use official training and validation images. The official test partition stayed sealed.",
        "","## What was registered","",
        "Seeds 211–218 were reserved before training. Each paired seed defines a fresh stratified 1,000-image subset, initialization draw and minibatch stream. Standard and enlarged initialization use the same draw with eligible weights at ×1 or ×4. The native 64×64 CNN, AdamW settings, MPS layout, 5,000-update budget and fixed validation halves reproduce the discovery design. The scoring half contains 445 mucus and 438 normal-colon-mucosa examples. Each class event begins at the first of three readings with recall ≥75%, 100 updates apart. A positive signed lag requires both endpoints and training onset at least 100 updates earlier. The decision uses the same eight pairs at both scales. [Preregistration](experiments/path-class-replication/DESIGN.md) · [Manifest](experiments/path-class-replication/manifest.json) · [Original discovery results](E1_REPORT.md)",
        "","## Fresh-seed results","",
        "| Class | Initialization | Train first | Tie | Scoring first | Train only / scoring only / neither | Median finite lag [min, max], updates | Lags ≥500 |",
        "|---|---:|---:|---:|---:|---|---|---:|"]
    for r in decision["by_scale"]:
        o=r["orders"]
        counts=" / ".join(str(o.get(k,0)) for k in ("train_only","score_only","neither"))
        lines.append(f"| {NAMES[r['class_name']]} | ×{r['scale']} | {o.get('train_first',0)}/8 | {o.get('tie',0)} | {o.get('score_first',0)} | {counts} | {span(r['finite_lags'])} (n={r['finite_lags']['n']}) | {r['long_lags']} |")
    both_classes = set.intersection(*(set(decision["classes"][cls]["joint_seeds"]) for cls in CLASSES))
    lines+=["",f"Both classes showed the cross-scale delay in {len(both_classes)}/8 of the same seeds. Each class had its own preregistered six-pair criterion.",
            "","The two-sided exact 95% training-seed intervals for a positive lag at both scales are "+
            " and ".join(f"{percentage(r['ci95'][0])}–{percentage(r['ci95'][1])} for {NAMES[c].lower()}" for c,r in decision["classes"].items())+
            ". They describe uncertainty over training on this fixed validation allocation. Discovery selected the two tissue classes. The follow-up supplies fresh training seeds while reusing the same validation images. PathMNIST identifiers do not establish slide or patient independence.",
            "","| Seed | Mucus ×1 | Mucus ×4 | Normal colon mucosa ×1 | Normal colon mucosa ×4 |",
            "|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        cells=[]
        for cls in CLASSES:
            for scale in (1,4):
                r=next(r for r in events if int(r["seed"])==seed and r["class_name"]==cls and int(r["scale"])==scale)
                cells.append(f"{int(r['lag']):+,}" if r.get("lag") else r.get("order",r["status"]))
        lines.append(f"| {seed} | "+" | ".join(cells)+" |")
    lines+=["","The seed table shows signed onset lags in optimizer updates. All onsets, confirmation steps and seconds, final recalls, denominators and censoring are in the class-event file. [Class events](results/path-class-replication/class-events.csv) · [Paired contrasts](results/path-class-replication/paired-lags.csv) · [Integer counts and curves](results/path-class-replication/class-curves.csv)","",
            "![Signed lag by seed and initialization](results/path-class-replication/paired-lags.png)","",
            "[Learning curves with seed ranges](results/path-class-replication/recall-curves.pdf) · [Vector lag figure](results/path-class-replication/paired-lags.pdf)",
            "","## Robustness across thresholds and initialization","",
            "| Recall target | Consecutive readings | Mucus positive at both scales | Normal colon mucosa positive at both scales |",
            "|---:|---:|---:|---:|",
            f"| 75% | 3 (primary) | {decision['classes']['MUC']['joint_positive']}/8 | {decision['classes']['NORM']['joint_positive']}/8 |"]
    for spec,result in decision.get("sensitivity",{}).items():
        from fractions import Fraction
        threshold,p=spec.split("-p")
        lines.append(f"| {float(Fraction(threshold)):.0%} | {p} | {result['classes']['MUC']['joint_positive']}/8 | {result['classes']['NORM']['joint_positive']}/8 |")
    replay_path = OUT / "cohort-streak-summary.json"
    if replay_path.is_file():
        replay = read(replay_path)
        if replay["manifest_sha256"] != decision["manifest_sha256"]:
            raise ValueError("Persistence comparison uses a different class replication manifest")
        primary, five = (replay["rules"][n] for n in ("3", "5"))
        counts = " | ".join(f"{r['joint_positive']}/{r['assigned']}" for r in (five["classes"][c] for c in CLASSES))
        lines.append(f"| 75% | 5 (exploratory) | {counts} |")
        lines += ["", "The five-check comparison uses the same sixteen baselines. "
                  f"The number of seed pairs showing both class delays at both scales was {len(primary['both_classes_at_both_scales'])}/8 "
                  f"under three checks and {len(five['both_classes_at_both_scales'])}/8 under five. "
                  "The lag and retention statistics below use the registered three-check rule. "
                  "[Run-level onsets and delays](results/path-class-replication/cohort-streak-events.csv) · "
                  "[Counts by seed and scale](results/path-class-replication/cohort-streak-summary.json)"]
    lines += ["", "| Class | Initialization | Median lag as % of scoring onset among training-first runs | Median final scoring recall across completed runs |",
              "|---|---:|---:|---:|"]
    for cell in decision["by_scale"]:
        name, scale = cell["class_name"], cell["scale"]
        positive = [float(r["relative_lag"]) for r in events
                    if r["class_name"] == name and int(r["scale"]) == scale and r.get("order") == "train_first"]
        relative = f"{percentage(median(positive))} (n={len(positive)})" if positive else "— (n=0)"
        terminal = cell["final_scoring_recall"]["median"]
        value = percentage(terminal) if terminal is not None else "—"
        lines.append(f"| {NAMES[name]} | ×{scale} | {relative} | {value} |")
    for cls in CLASSES:
        selected=[x for x in decision["by_scale"] if x["class_name"]==cls]
        keep=sum(x["retained_training_among_positives"] for x in selected)
        n=sum(x["positive_lags"]["n"] for x in selected)
        terminal=sum(x["retained_scoring_among_positives"] for x in selected)
        differences=[int(p["enlarged_minus_standard"]) for p in paired if p["class_name"]==cls and p["enlarged_minus_standard"]]
        contrast=f" The median paired change in finite lag at ×4 versus ×1 was {number(median(differences))} updates across {len(differences)} pairs." if differences else ""
        lines+=["",f"For {NAMES[cls].lower()}, training recall held at ≥75% from training onset through scoring onset in {keep}/{n} positive class–run lags. Terminal scoring recall retained 75% in {terminal}/{n}."+contrast]
    aggregate=Counter(r.get("aggregate_phenotype") for r in runs if r["status"]=="complete")
    joint=sum(bool(r.get("target_confirm")) for r in runs)
    lines+=["",f"The original aggregate scoring target (78.83% balanced accuracy) confirmed in {joint}/{len(runs)} baselines. Its 98%-fit and plateau rule classified {aggregate['recoverable_delay']} as recoverable aggregate delays. [Sensitivity runs](results/path-class-replication/sensitivity.csv) · [Aggregate context and model costs](results/path-class-replication/run-summary.csv)",
            "","## Phase 2 · Identifying an opportunity from training and control data","",
            "The class alarm uses three training recalls at or above 75%, the two latest control recalls below 75%, and no earlier control confirmation. Only prior and current training/control values can enter the decision. Scoring determines retrospectively whether an alarm arrived before the scoring onset. Counts of early alarms on positive lags below exclude ties and scoring-first events.","",
            "| Cohort | Class | Positive lags | Alarms before onset on positive lags | Missed positive lags (no alarm) | Alarms on other outcomes |",
            "|---|---|---:|---:|---:|---:|"]
    for cohort in ("discovery","replication"):
        for cls in NAMES:
            rr=[r for r in alerts if (r["cohort"],r["class_name"],r["detector"])==(cohort,cls,"class")]
            positive=[r for r in rr if r["order"]=="train_first"]
            lines.append(f"| {cohort.capitalize()} | {NAMES[cls]} | {len(positive)}/{len(rr)} | {sum(r['timing']=='before_onset' for r in positive)} | {sum(not r['alarm'] for r in positive)} | {sum(bool(r['alarm']) and r['order']!='train_first' for r in rr)} |")
    glob={c:len({r["run_id"] for r in alerts if r["cohort"]==c and r["detector"]=="aggregate" and r["alarm"]}) for c in ("replication","discovery")}
    lines+=["",f"The original aggregate DAAR entry rule fired in {glob['discovery']}/6 discovery runs and {glob['replication']}/{decision['completed']} fresh runs. An alarm is an opportunity to intervene. Only the matched continuations measure the response to a pulse. [Alarm times and outcomes](results/path-class-replication/alarms.csv)",
            "","## Matched decay continuations and subsequent phases",""]
    if not mechanism["classes"]:
        lines+=["Neither co-primary class met the release criterion for a decay experiment on discovery checkpoints. The prospective timing comparison is available for all three classes. The registered full-policy comparison has no eligible candidate."]
    else:
        lines+=["On each triggered discovery checkpoint, three arms restored the same model, optimizer and sample stream. Decay stayed at .01 or increased to .02 or .05 for 500 updates and then returned to .01. The common endpoint was 2,000 post-alarm updates or step 5,000. The restricted cost is the absolute scoring-confirmation update capped at that source's horizon. Untriggered cells contribute their original baseline outcome equally to each policy.",
                "","| Class | Initial scale | Decay multiplier | Triggered / 3 | Hits, base → pulse | Mean restricted updates, base → pulse | Terminal macro difference (pp) |",
                "|---|---:|---:|---:|---|---|---:|"]
        for cls,result in mechanism["classes"].items():
            for d in result["doses"]:
                for v in d["by_scale"]:
                    lines.append(f"| {NAMES[cls]} | ×{v['scale']} | ×{d['multiplier']} | {v['triggered']}/3 | {v['base_hits']} → {v['arm_hits']} | {v['base_mean_steps']:,.1f} → {v['arm_mean_steps']:,.1f} | {v['macro_difference']*100:+.2f} |")
        for cls,result in mechanism["classes"].items():
            eff=", ".join(f"×{d['multiplier']} {100*d['equal_scale_step_improvement']:+.1f}%" for d in result["doses"])
            lines+=["",f"**{NAMES[cls]} — {result['gate']}.** Equal-scale update improvements were {eff}. The release required ≥20% across scales, positive improvement and preserved successes and final macro quality at each scale, with at least two distinct triggered seeds per scale."]
        if outcomes:
            lines+=["","[Per-source steps, recall and time](results/path-class-replication/mechanism/class-outcomes.csv) · [Paired branch figure](results/path-class-replication/mechanism/paired-costs.pdf) · [Branch curves](results/path-class-replication/mechanism/curves.csv) · [Continuation equivalence](results/path-class-replication/mechanism/continuation-checks.csv)"]
            contrasts = rows(OUT / "mechanism" / "pulse-effects.csv")
            lines += ["", "At pulse expiry the weight norm covers the convolutional and classifier weights. The signed class margin is the mean true-class logit minus the largest competing logit among scoring examples of that class. The table gives paired differences against continued AdamW across the triggered discovery checkpoints.", "",
                      "| Class | Decay multiplier | Sources | Median weight norm change | Median scoring margin change | Sources with improved margin |",
                      "|---|---:|---:|---:|---:|---:|"]
            for name in mechanism["classes"]:
                for dose in (2, 5):
                    block = [r for r in contrasts if r["class_name"] == name and
                             int(r["multiplier"]) == dose and r["point"] == "pulse_end"]
                    if not block:
                        continue
                    norms = [float(r["relative_weight_norm"]) for r in block]
                    margins = [float(r["scoring_margin_difference"]) for r in block]
                    lines.append(f"| {NAMES[name]} | ×{dose} | {len(block)} | {100 * median(norms):+.3f}% | {median(margins):+.3f} | {sum(x > 0 for x in margins)}/{len(block)} |")
            lines += ["", "Some source checkpoints share a discovery seed across initialization scales. The per-source records include how much of each difference persisted to the common horizon. [Pulse and follow-up differences](results/path-class-replication/mechanism/pulse-effects.csv) · [Per-layer norms and radial updates](results/path-class-replication/mechanism/curves.csv)"]
    next_stage="A fresh full-policy comparison is released by the class mechanism criterion." if mechanism["gate"]=="PASS" else "The registered rule released no full-policy comparison or transfer experiment. No class-specific optimizer was selected."
    lines+=["",next_stage+" The earlier aggregate-mitigation decision remains scoped to the aggregate endpoint. A temporary change in global decay can affect all classes, so an individual class crossing alone cannot establish equal predictive quality or general training speedup. [Mechanism decision](results/path-class-replication/mechanism/decision.json) · [Prior class-feedback methods](NOVELTY_MATRIX.md)",
            "","## Compute and verification","",
            f"The baseline cohort completed {decision['completed']}/{decision['planned']} runs, {decision['steps']:,} updates, {decision['presentations']:,} training-image presentations and {decision['evaluation_points']} evaluations. It used {decision['seconds']/60:.2f} active minutes and recorded {decision['failed_attempts']} failed attempts. The mechanism stage used {mechanism['sources']} distinct source checkpoints, {mechanism['branches']} executed continuations, {mechanism['steps']:,} updates, {mechanism['presentations']:,} presentations and {mechanism['seconds']/60:.2f} active minutes, with {mechanism['failed_attempts']} failed attempts. Branch active time covers its training, monitoring and checkpoint work. Neither arm timing nor a restricted update difference is a measured full-policy speedup.",
            ""]
    for device in ("cpu","mps"):
        replay_path=OUT/f"replay-{device}.json"
        if replay_path.exists():
            checked=read(replay_path)
            lines.append(f"Independent {device.upper()} replay matched {sum(r['match'] for r in checked)}/{len(checked)} full confusion matrices at the distinct class-confirmation and terminal checkpoint/split combinations. [Replay results]({replay_path})")
            lines.append("")
    if mechanism["verified_grids"]:
        verification=("All model tensors, optimizer states, sampler states and confusion matrices matched exactly."
                      if mechanism["all_continuations_exact"] else "At least one saved state or confusion matrix differed. The comparison requires review.")
        lines+= [f"The baseline continuations were checked against their historical checkpoints at {mechanism['verified_grids']} grid points. "+verification,""]
    verification = read(OUT / "independent-counts.json")
    lines += [f"A separate sliding-window calculation on integer confusion counts reproduced {verification['primary_class_run_outcomes']} primary and ordinary-control outcomes, {verification['sensitivity_class_run_outcomes']} sensitivity outcomes, {verification['paired_seed_sets']} paired seed sets and {verification['class_run_alarms']} alarm times. [Independent verification](results/path-class-replication/independent-counts.json)", ""]
    lines+=["The paired checks cover subset indices, scaled initial weights, unscaled biases and the final sampler position. The raw integrity index covers "+
            f"{decision['raw_integrity']['files']:,} files. [Run integrity](results/path-class-replication/raw-sha256sums.txt) · [Pair checks](results/path-class-replication/pair-integrity.csv) · [Failed attempts](results/path-class-replication/failures.json) · [Decision and intervals](results/path-class-replication/decision.json)",
            "","## Reproduction","","Run from the project root using the registered environment. The training queue resumes at committed checkpoints and skips completed cells.","",
            "```sh",".venv/bin/python -m v2.class_study dry-run",".venv/bin/python -m v2.class_study run",
            ".venv/bin/python -m v2.class_pipeline","```", "",
            "The pipeline audits primary and sensitivity outcomes, replays saved checkpoints on MPS and CPU, executes eligible matched continuations, runs the test suite, and regenerates this report. [Native test log](results/path-class-replication/tests-native.txt)"]
    REPORT.write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    write_report()

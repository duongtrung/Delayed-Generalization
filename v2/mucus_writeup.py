"""Publish the fresh mucus Phase 2 comparison from audited records."""
from collections import Counter
import csv
from datetime import datetime
import fcntl
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

from .mucus_study import OUT, read


REPORT = Path("PATHMNIST_MUCUS_PHASE2.md")


def rows(name):
    with (OUT/name).open() as source:
        return list(csv.DictReader(source))


def pct(value):
    return f"{100 * value:+.1f}%"


def contrasts_plot(result, deltas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True, sharey=True, layout="constrained")
    seeds = result["seeds"]
    coords = {s:i for i,s in enumerate(seeds)}
    for ax, scale in zip(axes, (1,4), strict=True):
        ax.axhline(0,color="#797979",lw=1)
        for r in deltas:
            if int(r["scale"]) != scale:
                continue
            second = int(r["multiplier"]) == 5
            color, symbol = ("#a3401c","D") if second else ("#21567b","o")
            x = coords[int(r["seed"])] + (.13 if second else -.13)
            y = int(r["updates_saved"])
            ax.scatter(x,y,marker=symbol,edgecolors=color,facecolors=color if r["fork_step"] else "white",s=45,zorder=3)
            if r["pulse_confirm"] == "":
                ax.scatter(x,y,marker="x",c="#282828",s=85,lw=1.5,zorder=4)
        ax.set_title(f"{'Standard' if scale==1 else 'Enlarged'} initialization (×{scale})")
        ax.set_ylabel("Updates saved")
        ax.spines[["top","right"]].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    if axes[0].get_ylim()[1] - axes[0].get_ylim()[0] < 1:
        axes[0].set_ylim(-100,100)
    axes[-1].set_xticks(range(len(seeds)),seeds)
    axes[-1].set_xlabel("Paired training seed")
    legend = [Line2D([],[],marker=m,ls="none",color=c,markerfacecolor=f,label=t) for m,c,f,t in
              (("o","#21567b","#21567b","2× decay"),("D","#a3401c","#a3401c","5× decay"),
               ("o","#555","white","No actionable alarm"))]
    if any(r["pulse_confirm"] == "" for r in deltas):
        legend.append(Line2D([],[],marker="x",ls="none",color="#282828",label="Pulse missed target"))
    fig.legend(handles=legend,loc="outside lower center",ncols=len(legend),frameon=False)
    fig.suptitle("PathMNIST mucus · Continued AdamW cost minus pulse cost")
    for ext in ("pdf","png"):
        fig.savefig(OUT/f"paired-updates.{ext}", dpi=155)
    plt.close(fig)


def log_results(result, summary, cost_text):
    marker = "<!-- path-mucus-phase2 results -->"
    with Path("MASTERLOG.md").open("a+") as log:
        fcntl.flock(log,fcntl.LOCK_EX)
        log.seek(0)
        if marker in log.read():
            return
        stamp = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d %H:%M %Z")
        log.write(f"\n## {stamp} — fresh mucus Phase 2 decision\n\n{marker}\n\n")
        log.write(f"**{result['gate']}.** "+summary+"\n\n"+cost_text+" ")
        log.write("The official test images and labels stayed sealed. [Phase 2 report](PATHMNIST_MUCUS_PHASE2.md) · "
                  "[Per-seed effects](results/path-mucus-phase2/paired-effects.csv) · "
                  "[Machine-readable decision](results/path-mucus-phase2/decision.json)\n")


def write_report(result):
    deltas = rows("paired-effects.csv")
    opp = rows("opportunities.csv")
    effects = rows("pulse-effects.csv")
    outcomes = rows("class-outcomes.csv")
    contrasts_plot(result,deltas)
    bounds = result["coverage"]
    n = len(result["seeds"])
    doses = result["doses"]
    hits = {d["multiplier"]:d for d in doses}
    summary = (f"The original mucus alarm provided {bounds['1']}/{n} standard and {bounds['4']}/{n} enlarged "
               f"initialization sources. Averaging the scales equally, the percentage of updates saved relative to continued AdamW "
               f"was {pct(hits[2]['equal_scale_improvement'])} with 2× decay and "
               f"{pct(hits[5]['equal_scale_improvement'])} with 5× decay. ")
    if result["gate"] == "PASS":
        summary += f"The ×{result['selected_multiplier']} dose qualifies for full-policy evaluation."
    elif result["gate"] == "STOP":
        summary += "Coverage and untreated continuation checks were adequate. Neither dose met the release rule."
    else:
        summary += "The registered coverage or verification requirement was unmet. Neither dose was selected."
    if result.get("reason"):
        summary += " "+result["reason"]+"."
    costs = result["costs"]
    total_steps = sum(c["steps"] for c in costs.values())
    total_presentations = sum(c["presentations"] for c in costs.values())
    minutes = sum(c["active_seconds"] for c in costs.values())/60
    failed = sum(c["failed_attempts"] for c in costs.values())
    cost_text = (f"All {result['baselines']} enrolled baselines and {result['branches']} continuations completed on native "
                 f"Apple MPS, totaling {total_steps:,} updates, {total_presentations:,} training-image presentations "
                 f"and {minutes:.2f} summed active minutes, with {failed} failed attempts.")
    lines = ["# PathMNIST Phase 2 · Fresh mucus intervention test", "",
             f"**Decision — {result['gate']}.** "+summary, "",
             "## Registered design and source coverage", "",
             f"The cohort included {n} fresh seed pairs ({result['seeds'][0]}–{result['seeds'][-1]}). "+
             ("The core had insufficient alarm coverage, releasing the full eight-pair reserve." if result["use_reserve"]
              else "The twelve-pair core supplied the required coverage. The eight reserve pairs stayed unused.")+
             " Both 64×64 CNNs for each seed shared their 1,000 training images, base weight draw and minibatch sequence. "
             "The official validation halves each contained 445 mucus images. Mucus is PathMNIST class 4. "
             "Scoring was opened after the final continuation. The official test images and labels stayed sealed. "
             "[Preregistration](experiments/path-mucus-phase2/DESIGN.md) · [Manifest](experiments/path-mucus-phase2/manifest.json) · "
             "[Enrollment](experiments/path-mucus-phase2/enrollment.json) · [Source checkpoints](experiments/path-mucus-phase2/branches.json)", "",
             "The alarm fires at the first check with three training recalls at or above 75%, the last two control recalls below 75%, and no prior control confirmation. Each actionable source was restored into three arms. Continued AdamW retained kernel decay .01. The other arms used .02 or .05 for 500 updates starting on the next update, then .01. All arms used identical optimizer states at the fork, a zero-decay bias group and matched batches. Follow-up ended 2,000 updates after the alarm or at step 5,000, whichever came first.", "",
             "| Initialization | Assigned | Actionable alarms | Before scoring onset | During scoring streak | At or after confirmation | Scoring unresolved among triggers |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for scale in (1,4):
        group = [r for r in opp if int(r["scale"]) == scale]
        timing = Counter(r["alarm_timing"] for r in group if r["fork_step"])
        lines.append(f"| ×{scale} | {len(group)} | {bounds[str(scale)]} | {timing['before_onset']} | {timing['during_streak']} | {timing['at_or_after_confirmation']} | {timing['unresolved']} |")
    lines += ["",f"The {result['sources']} source checkpoints came from {result['distinct_triggered_seeds']} distinct seeds. Earlier scoring never excluded a source. [All assigned seeds, alarm timing and source identities](results/path-mucus-phase2/opportunities.csv)", "",
              "## Time to sustained mucus recall", "",
              "The primary cost is the absolute update at the third consecutive scoring recall ≥75%. Misses contribute the common source horizon. Each dose is compared with continued AdamW over all enrolled seeds, including untriggered cells. Each scale receives equal weight.", "",
              "| Initialization | Decay | Scoring hits, baseline → pulse | Restricted mean updates, baseline → pulse | Updates saved per enrolled seed | Updates saved per triggered seed | Gain | Final balanced accuracy Δ (pp) | Final mucus recall Δ (pp) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for dose in doses:
        for r in dose["by_scale"]:
            cond = r["triggered_mean_updates_saved"]
            lines.append(f"| ×{r['scale']} | ×{dose['multiplier']} | {r['base_hits']}/{n} → {r['arm_hits']}/{n} | "
                         f"{r['base_mean_steps']:,.1f} → {r['arm_mean_steps']:,.1f} | {r['mean_updates_saved']:+.1f} | "
                         f"{'—' if cond is None else format(cond,'+.1f')} | {pct(r['improvement'])} | "
                         f"{r['macro_difference']*100:+.3f} | {r['mucus_recall_difference']*100:+.3f} |")
    lines += ["","| Dose | Equal-scale improvement | Descriptive 95% paired bootstrap interval | Target successes preserved | Terminal balanced-accuracy rule met | Qualifies |",
              "|---|---:|---:|---|---|---|"]
    for dose in doses:
        lo,hi = dose["bootstrap_ci95"]
        flags = ["Yes" if dose[k] else "No" for k in ("success_guard","quality_guard","qualifies")]
        lines.append(f"| ×{dose['multiplier']} | {pct(dose['equal_scale_improvement'])} | {pct(lo)} to {pct(hi)} | "+" | ".join(flags)+" |")
    lines += ["", "Promotion requires a positive improvement at each scale, at least 20% averaged over scales, preserved target successes, and an average terminal scoring balanced-accuracy change ≥−1 percentage point at each scale. Percentile intervals resample paired seeds 20,000 times and preserve both scales and doses within each draw. They describe training-seed variability conditional on the fixed validation images. Benefit on additional slides or patients was outside this experiment.", "",
              "![Restricted updates saved in each seed pair](results/path-mucus-phase2/paired-updates.png)", "",
              "[Source-specific horizons, confirmation times, terminal quality and norms](results/path-mucus-phase2/class-outcomes.csv) · [Paired updates and accuracy changes](results/path-mucus-phase2/paired-effects.csv) · [Vector figure](results/path-mucus-phase2/paired-updates.pdf)"]
    if result["use_reserve"]:
        core = result["fixed_core"]
        lines += ["",f"The fixed core alone returned {core['gate']} with equal-scale improvements of "+
                  " and ".join(pct(r["equal_scale_improvement"]) for r in core["doses"])+
                  ". The pooled estimate includes the reserve selected by control-only coverage. [Core and enrolled decisions](results/path-mucus-phase2/decision.json)"]
    if result["sources"]:
        lines += ["", "Among triggered cells, the table gives median observed active seconds from the fork to scoring confirmation. Each entry shows confirmations divided by sources. A pre-fork confirmation contributes zero seconds. Censored observations are absent from this descriptive median and remain in the primary restricted-step comparison.", "",
                  "| Initialization | Continued AdamW | 2× pulse | 5× pulse |",
                  "|---|---:|---:|---:|"]
        for scale in (1,4):
            entries = []
            for mult in (1,2,5):
                group = [r for r in outcomes if int(r["scale"])==scale and int(r["multiplier"])==mult and r["fork_step"]]
                times = [float(r["seconds_from_fork_to_confirmation"]) for r in group if r["seconds_from_fork_to_confirmation"] != ""]
                value = f"{median(times):.1f} s" if times else "—"
                entries.append(f"{value} ({len(times)}/{len(group)})")
            lines.append(f"| ×{scale} | "+" | ".join(entries)+" |")
    if effects:
        lines += ["","## Mechanism at pulse expiry","",
                  "The norm combines eligible convolutional and classifier weights. The signed mucus margin is the mean true-class logit minus the largest competing logit among the scoring mucus images. Each difference uses the continued AdamW arm at the same source and step.", "",
                  "| Dose | Sources | Median weight norm change | Median change in scoring mucus margin | Sources with improved margin |",
                  "|---|---:|---:|---:|---:|"]
        for dose in (2,5):
            block = [r for r in effects if r["point"]=="pulse_end" and int(r["multiplier"])==dose]
            margin = [float(r["scoring_margin_difference"]) for r in block]
            norms = [float(r["relative_weight_norm"]) for r in block]
            lines.append(f"| ×{dose} | {len(block)} | {100*median(norms):+.3f}% | {median(margin):+.3f} | {sum(x>0 for x in margin)}/{len(block)} |")
        lines += ["", "[Pulse-expiry and terminal paired measurements](results/path-mucus-phase2/pulse-effects.csv) · [Training, control and scoring trajectories](results/path-mucus-phase2/curves.csv)"]
    exact_text = ("Every untreated checkpoint and matched random stream agreed." if result["exact_continuations"]
                  else "At least one state or matrix disagreed.")
    lines += ["","## Verification and compute","", cost_text,
              f"Baselines used {costs['baseline']['active_seconds']/60:.2f} active minutes and continuations used {costs['branch']['active_seconds']/60:.2f}. The span from the first baseline start to the last run end was {result['queue_span_seconds']/60:.2f} minutes. The cost table separates training, monitoring, setup and failures. Reconstructed time at confirmation adds observed prefix and continuation time. These checkpoint experiments measure update effects and local branch costs. [Run-level costs](results/path-mucus-phase2/run-costs.csv)", "",
              f"Checked {result['baseline_grid_points']} baseline observations and {result['continuation_grids']} matched continuation grid points. The verification compared the untreated model, optimizer and three confusion matrices with the source trajectory, and compared the sampler and RNG of all three arms. {exact_text} Independently recomputed alarm times, milestones, censored costs, success counts and dose selection. [Continuation comparisons](results/path-mucus-phase2/continuation-checks.csv) · [Baseline summary](results/path-mucus-phase2/baseline-summary.csv) · [Seed pairing](results/path-mucus-phase2/pair-integrity.csv) · [Raw file hashes](results/path-mucus-phase2/raw-sha256sums.txt)"]
    for device, status in result["replay"].items():
        lines += ["", f"{device.upper()} replay matched {status['exact']}/{status['checked']} full scoring confusion matrices at the distinct scoring-confirmation and terminal checkpoints. Mucus correct counts differed in {status['mucus_disagreements']}. [Checkpoint replay](results/path-mucus-phase2/replay-{device}.json)"]
    lines += ["", "## Reproduction", "", "From the project root on native MPS, the queue resumes from committed checkpoints. The report validates the completed grid before opening scoring outcomes.", "",
              "```sh", ".venv/bin/python -m v2.mucus_study dry-run", ".venv/bin/python -m v2.mucus_study run",
              ".venv/bin/python -m v2.mucus_report", "```", ""]
    REPORT.write_text("\n".join(lines))
    log_results(result,summary,cost_text)


if __name__ == "__main__":
    write_report(read(OUT/"decision.json"))

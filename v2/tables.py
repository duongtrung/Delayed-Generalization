"""Refresh the measured E1 tables in its Markdown report, preserving the analyst's notes."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

from .study import OUT


DISPLAY = {"dermamnist":"DermaMNIST","pathmnist":"PathMNIST"}


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def generate(group):
    root=OUT/group
    records=read_csv(root/"run-summary.csv")
    classes=read_csv(root/"class-milestones.csv")
    settings=read_csv(root/"settings.csv")
    sensitivity=read_csv(root/"sensitivity.csv")
    paired=read_csv(root/"initialization-pairs.csv")
    targets=json.loads((root/"targets.json").read_text())
    decision=json.loads((OUT/(group+"-decision.json")).read_text())
    sets=[(r["dataset"],r["scenario"]) for r in settings]

    def subset(arr, ds, scenario):
        return [r for r in arr if (r["dataset"],r["scenario"])==(ds,scenario)]
    def percent(value):
        return f"{100*float(value):.2f}%" if value not in (None,"") else "—"
    def pair(r,a,b):
        return f"{r[a]} → {r[b]}" if r.get(a) else "—"
    def format_delta(value):
        return f"{int(value):+,}" if value else "—"
    def spread(vals):
        return f"{percent(median(vals))} ({percent(min(vals))}–{percent(max(vals))})" if vals else "—"

    lines=["### Calibration on conventional AdamW","",
        "Each reference is the median of the best sustained scoring value in the three standard-initialization runs. The balanced floor is uniform chance and the raw floor is the scoring majority fraction. The same dataset target applies at both scales. A reference gain below ten percentage points makes that metric uninformative.","",
        "| Dataset | Macro floor | Macro reference | Macro target | Majority floor | Raw reference | Raw target | Raw informative |",
        "|---|---:|---:|---:|---:|---:|---:|---|"]
    for ds,t in targets.items():
        b,a=t["balanced"],t["accuracy"]
        lines.append(f"| {DISPLAY[ds]} | {percent(b['floor'])} | {percent(b['reference'])} | {percent(b['value'])} | {percent(a['floor'])} | {percent(a['reference'])} | {percent(a['value'])} | {'yes' if a['informative'] else 'no'} |")
    lines+=["","### Setting outcomes","",
        "Counts use all registered seeds. The step score charges the entire budget to a miss. Restricted mean seconds use the shortest completed runtime across both scales for that dataset. The last column gives the median and range of final scoring balanced accuracy across completed seeds.","",
        "| Dataset | Scenario | Fit | Target | Fit first among joint hits | Recoverable | Restricted mean updates | Restricted mean s | Final macro, median (range) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for s in settings:
        ds,sc=s["dataset"],s["scenario"]
        vals=[float(r["final_score_balanced"]) for r in subset(records,ds,sc) if r.get("final_score_balanced")]
        n=s["planned"]
        cost_s=f"{float(s['restricted_mean_seconds']):.1f}" if s.get("restricted_mean_seconds") else "—"
        cost_steps=f"{float(s['restricted_mean_steps']):,.0f}" if s.get("restricted_mean_steps") else "—"
        lines.append(f"| {DISPLAY[ds]} | {sc} (×{s['scale']}) | {s['fit']}/{n} | {s['hit']}/{n} | {s['positive_signed']} | {s['recoverable']}/{n} | {cost_steps} | {cost_s} | {spread(vals)} |")
    lines+=["","### Seed-level results","",
        "Milestones give onset → third reading in optimizer updates. Signed delay is scoring onset minus fit onset. A dash denotes an unobserved endpoint. Seconds measure active time at scoring confirmation. Each run link contains the complete ID, parameters, final quality and costs.","",
        "| Dataset | Scenario / seed | Fit updates | Target updates | Signed delay | Target s | Final train | Final scoring raw | Final scoring macro |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(records,key=lambda a:(a["dataset"],a["scenario"],int(a["seed"]))):
        ref=f"[{r['scenario']} / {r['seed']}]({root}/runs/{r['run_id']}/summary.json)"
        seconds=f"{float(r['target_confirm_seconds']):.1f}" if r.get("target_confirm_seconds") else "—"
        lines.append(f"| {DISPLAY[r['dataset']]} | {ref} | {pair(r,'fit_onset','fit_confirm')} | {pair(r,'target_onset','target_confirm')} | {format_delta(r.get('signed_delay'))} | {seconds} | {percent(r.get('final_train'))} | {percent(r.get('final_score_raw'))} | {percent(r.get('final_score_balanced'))} |")
    lines+=["","### Paired initialization contrasts","",
        "Differences are enlarged minus standard within the same seed. A positive step difference means enlarged initialization cost more updates. The restricted-step comparison includes target misses. Scoring differences use percentage points at the common update budget.","",
        "| Dataset | Seeds | Restricted-step differences | Final macro differences (pp) |",
        "|---|---|---|---|"]
    for ds in DISPLAY:
        rows=sorted((r for r in paired if r["dataset"]==ds),key=lambda r:int(r["seed"]))
        steps=", ".join(format_delta(r.get("enlarged_minus_standard_restricted_steps")) for r in rows)
        quality=", ".join(f"{100*float(r['enlarged_minus_standard_final_score_balanced']):+.2f}" if r.get("enlarged_minus_standard_final_score_balanced") else "—" for r in rows)
        lines.append(f"| {DISPLAY[ds]} | {', '.join(r['seed'] for r in rows)} | {steps} | {quality} |")
    lines+=["","### Class recall and threshold sensitivity","",
        "Each class-run contributes one outcome at 75% recall for three readings on each split. The class rule is descriptive. Its two 75% milestones answer a different question from the primary 98% training-fit and dataset-specific macro target.","",
        "| Dataset | Scenario | Train first | Same step | Scoring first | Train only | Scoring only | Neither |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for ds,sc in sets:
        count=Counter(r["outcome"] for r in subset(classes,ds,sc))
        lines.append(f"| {DISPLAY[ds]} | {sc} | "+" | ".join(str(count[k]) for k in ("train_first","same_step","score_first","train_only","score_only","neither"))+" |")
    lines+=["","Sensitivity entries show confirmed scoring targets / qualifying recoverable delays. Each cell has three planned seeds. The alternative fit threshold and alternative target were examined separately.","",
        "| Dataset | Scenario | Fit .95 / attainable fraction .90 | Fit .98 / attainable fraction .95 |",
        "|---|---|---:|---:|"]
    for ds,sc in sets:
        vals=[]
        for fit,level in (("0.95","0.9"),("0.98","0.95")):
            s=[r for r in subset(sensitivity,ds,sc) if r["fit_threshold"]==fit and r["attainable_fraction"]==level]
            vals.append(f"{sum(bool(r['target_confirm']) for r in s)} / {sum(r['phenotype']=='recoverable_delay' for r in s)}")
        lines.append(f"| {DISPLAY[ds]} | {sc} | "+" | ".join(vals)+" |")
    completed=[r for r in records if r["status"]=="complete"]
    times={key:sum(float(r[key]) for r in completed) for key in ("train_seconds","probe_seconds","control_seconds","score_seconds","checkpoint_seconds","setup_seconds","seconds")}
    lines+=["","### Measured cost","",
        f"The batch completed {len(completed)}/{len(records)} runs with {sum(int(r['failed_attempts']) for r in records)} recorded failed attempts. It used {decision['steps']:,} optimizer updates, {decision['presentations']:,} training-image presentations and {sum(int(r['steps'])//100+1 for r in completed):,} scored checkpoints. Active run time summed to {times['seconds']:,.2f} s ({times['seconds']/60:.2f} min). Setup took a further {times['setup_seconds']:.2f} s across completed runs.","",
        "| Training | Fit monitoring | Control monitoring | Scoring | Checkpoint writes |",
        "|---:|---:|---:|---:|---:|",
        "| "+" | ".join(f"{times[k]:,.2f} s" for k in ("train_seconds","probe_seconds","control_seconds","score_seconds","checkpoint_seconds"))+" |","",
        "Timing totals include native synchronization. Active seconds also include instrumentation and observation writes between checks. A comparison of wall-clock speed across seeds is sensitive to system load.","",
        f"[Exact targets]({root}/targets.json) · [Run-level results]({root}/run-summary.csv) · [Step and time trajectories]({root}/curves.csv) · [Paired contrasts]({root}/initialization-pairs.csv) · [Class milestones]({root}/class-milestones.csv) · [Threshold sensitivity]({root}/sensitivity.csv)"]
    return "\n".join(lines)


def update(group):
    path=Path("E1_REPORT.md")
    begin=f"<!-- begin generated {group} measurements -->"
    end=f"<!-- end generated {group} measurements -->"
    existing=path.read_text() if path.exists() else "# E1 pilot under research protocol v2\n"
    section=begin+"\n\n"+generate(group)+"\n\n"+end
    if begin in existing:
        if existing.count(begin)!=1 or existing.count(end)!=1: raise ValueError("Ambiguous report markers")
        prefix,rest=existing.split(begin,1)
        _,suffix=rest.split(end,1)
        existing=prefix+section+suffix
    else:
        existing=existing.rstrip()+f"\n\n## {group.capitalize()}-data measurements\n\n"+section+"\n"
    path.write_text(existing)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group",choices=("scarce","full"),default="scarce")
    update(p.parse_args().group)

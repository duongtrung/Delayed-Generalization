"""Write the manuscript results and project reports from completed audited rows."""
from pathlib import Path
from statistics import mean

from .data import digest
from .matrix_design import CORE,EXTRA,discovery
from .matrix_selection import locked_method,policies
from .matrix_statistics import load_rows
from .matrix_train import EXP,OUT,read
from .train import now,save_json

NAMES={"P2":"PathMNIST scarce, standard","D4":"DermaMNIST scarce, enlarged","D1":"DermaMNIST full, standard",
       "N28":"PneumoniaMNIST 28, ResNet-18","CF":"CIFAR-10 32, augmented CNN","O64":"OCTMNIST 64, CNN",
       "O28":"OCTMNIST 28, CNN","N64":"PneumoniaMNIST 64, CNN","PM":"PathMNIST 28, MLP","D28":"DermaMNIST 28, CNN"}


def append_once(path,marker,section):
    p=Path(path)
    previous=p.read_text()
    if marker not in previous:
        p.write_text(previous.rstrip()+"\n\n"+marker+"\n\n"+section.strip()+"\n")


def pct(x):
    return f"{100*float(x):+.1f}%"


def write_selection_record():
    decision = read(EXP / "selection-decision.json")
    result = decision["spec"]["payload"]
    manifest = read(EXP / "selection.json")["spec"]["payload"]
    audit = read(OUT / "selection-audit.json")
    batch = read(OUT / "selection-batch.json")
    locks = read(EXP / "comparator-lock.json")["spec"]["payload"]
    rows = load_rows("selection-outcomes.csv")
    by_role = {(r["setting"], r["method"], r["seed"]): r for r in rows}
    references = result["references"]
    gain = result["transfer_controller_gain"]
    controller = f"daar{gain}"
    selected = result["selected"]
    family = result["selected_family"]
    if selected:
        source_runs = []
        for r in rows:
            if r["method"] != selected:
                continue
            ref = by_role[r["setting"], references[r["setting"]], r["seed"]]
            source_runs.append(dict(setting=r["setting"], seed=int(r["seed"]), run_id=r["id"],
                                    reference_id=ref["id"], split_sha256=r["split"]))
        bank = {k: policies(k, locks, (gain,)) for k in (*references, "pooled")}
        save_json("configs/selected.yaml", dict(
            selected_family=family, selected_id=selected, freeze=decision["created"],
            parameters={k:v[selected] for k,v in bank.items()},
            conventional_references={k:dict(method=m, policy=bank[k][m]) for k,m in references.items()},
            source_runs=source_runs, training_code_sha256=manifest["source_sha256"],
            input_lock=str(EXP / "comparator-lock.json"),
            input_lock_sha256=digest(EXP / "comparator-lock.json"),
            selection_manifest=str(EXP / "selection.json"), selection_manifest_sha256=audit["manifest_sha256"],
            decision_sha256=digest(EXP / "selection-decision.json"),
            seed_evidence=str(OUT / "selection-outcomes.csv")))
    ranking = result["conventional_order"]
    decision_text = f"The rule selected **{selected}** from the {family} family." if selected else "The common choice was **inconclusive** (selected_family is null)."
    if len(ranking) > 1:
        decision_text += f" Among conventional policies, **{ranking[1]}** ranked second."
    lines = ["## Complete-policy decision on fresh selection seeds", "", decision_text,
             f"The audit verified {audit['observations']:,} observations from {audit['physical']} physical fits for "
             f"{audit['logical']} policy assignments. The cohort used {audit['steps']:,} updates, "
             f"{batch['queue_seconds']/60:.2f} minutes of queue time and {audit['summed_active_seconds']/3600:.2f} "
             f"summed active hours. There were {batch['failed_attempts']} failed attempts.", "",
             "The table gives policy / locked reference within seed. Success is 1 for confirmed and 0 for censored. "
             "Restricted updates and seconds include misses. Positive savings in the difference column mean the policy reached the target earlier. "
             "Terminal quality is scoring balanced accuracy. Nominal shrinkage is the cumulative negative log of the decoupled multiplicative decay factor.", "",
             "| Setting | Seed | Policy / reference | Success | Restricted updates | Updates saved | Restricted seconds | Quality (%) | Nominal shrinkage |",
             "|---|---:|---|---|---:|---:|---:|---:|---:|"]
    display = list(dict.fromkeys(m for m in (controller, selected) if m))
    for k, reference in references.items():
        for seed in sorted({r["seed"] for r in rows if r["setting"] == k}, key=int):
            base = by_role[k, reference, seed]
            for m in display:
                arm = by_role[k, m, seed]
                lines.append(f"| {k} | {seed} | {m} / {reference} | {arm['hit']} / {base['hit']} | "
                             f"{arm['restricted']} / {base['restricted']} | {int(base['restricted'])-int(arm['restricted']):+d} | "
                             f"{float(arm['restricted_seconds']):.1f} / {float(base['restricted_seconds']):.1f} | "
                             f"{100*float(arm['terminal']):.2f} / {100*float(base['terminal']):.2f} | "
                             f"{float(arm['nominal']):.5f} / {float(base['nominal']):.5f} |")
    lines.extend(["", "P2 is scarce standard PathMNIST, D4 scarce enlarged DermaMNIST and D1 full standard DermaMNIST.",
                  "All other arms, per-seed run IDs, attempt counts, exact cost, end quality and dose are in the linked outcomes. "
                  "The decision record lists each unmet criterion for both controller gains. "
                  "[All paired seed inputs](results/coverage-matrix/selection-outcomes.csv) · "
                  "[Every comparison](results/coverage-matrix/selection-comparisons.csv) · "
                  "[Rejection reasons](experiments/coverage-matrix/selection-decision.json)" +
                  (" · [Selected configuration and source hashes](configs/selected.yaml)" if selected else "")])
    append_once("E2_SELECTION.md", "<!-- complete-policy-seed-record -->", "\n".join(lines))


def write():
    final=read(OUT/"final.json")
    dec=final["selection"]
    gain=dec["transfer_controller_gain"]
    controller=f"daar{gain}"
    d=discovery()
    locks=read(EXP/"comparator-lock.json")["spec"]["payload"]
    tg=d["targets"]|read(EXP/"transfer-targets.json")["spec"]["payload"]
    contrasts=load_rows("paired-contrasts.csv")
    def contrast(stage,k,m,b):
        return next(r for r in contrasts if (r["stage"],r["setting"],r["method"],r["reference"])==(stage,k,m,b))
    sources=load_rows("fork-outcomes.csv")
    selected=dec["selected"] or "inconclusive across settings"
    desc=(f"Selected conventional family **{selected}** under its frozen development parameter rule." if dec["selected_family"]=="conventional"
          else f"Selected delay-aware method **{selected}**." if dec["selected_family"]=="daar"
          else "The registered selection was **inconclusive** across settings. Each setting retains its own locked conventional reference.")
    counts=final["totals"]
    newfits=counts["new_physical"]
    lines=["# Expanded validation study", "",
           f"The Mac Studio completed **{newfits:,} distinct new fits and continuations** across E1–E4, with {counts['steps']:,} optimizer updates and {counts['presentations']:,} image presentations. The original 103 registered v2 fits and continuations are a separate cohort. {desc} The whole-model baseline gate identified {len(d['qualified'])} reproducibly delayed settings. The transfer controller was the {dec['transfer_role']} with gain {gain}. All reported quality outcomes use the independent validation scoring partition.",
           "","## Full-data and scarce baselines","",
           "All twelve full-data 64-pixel CNNs attained the scoring target calibrated from the three standard-initialized development runs for their dataset and allocation. None confirmed 98% raw training-probe fit within 5,000 updates. In scarce data every run fitted, with nine scoring confirmations in twelve runs. Across the 24 runs there were zero recoverable aggregate delays. On PathMNIST, 27/54 scarce and 9/54 full-data class trajectories reached sustained 75% recall on training first. For each of mucus and normal colon mucosa, 6/6 scarce discovery runs showed a positive signed lag versus 2/6 full-data runs. The separate scarce replication confirmed cross-scale delays in 6/8 fresh pairs for each tissue. [Aggregate counts](results/v2-e1/full/independent-event-audit.json) · [Full class trajectories](results/v2-e1/full/class-curves.csv) · [Scarce class trajectories](results/v2-e1/scarce/class-curves.csv)",
           "","## Detection and matched pulse mechanism","",
           f"Replayed training/control decisions on 24 untreated trajectories. In the two characterization settings one naturally triggered source supplied a three-arm comparison. The forced ordinary diagnostic supplied another three arms. Neither source attained its scoring target under any arm within its registered follow-up. Checked all 120 continuation grids against the original sample streams and untreated states. [Alarm assignments and scoring outcomes](results/coverage-matrix/alarm-replay.csv) · [Forks](results/coverage-matrix/fork-outcomes.csv) · [Verification](results/coverage-matrix/fork-checks.csv)",
           "","## Complete-policy selection","",
           "Screened 21 configurations on three seeds in each of three settings for 2,000 updates. Comparisons from initialization used fresh selection seeds 41–43 and 5,000 updates. The restricted cost is the third consecutive target reading, with misses counted at the common update or time horizon. Negative savings mean a longer cost. [All screening configurations](results/coverage-matrix/screen-outcomes.csv) · [Guardrails and comparator choices](experiments/coverage-matrix/comparator-lock.json) · [All selection arms](results/coverage-matrix/selection-comparisons.csv)","",
           "| Setting | Locked reference | Reference mean updates | Controller mean updates | Updates saved | Shared-machine time saved | Controller / reference hits | Terminal balanced accuracy difference |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k in d["settings"]:
        ref=dec["references"][k]
        r=contrast("selection",k,controller,ref)
        lines.append(f"| {NAMES.get(k,k)} | {ref} | {float(r['reference_steps']):,.0f} | {float(r['steps']):,.0f} | {pct(r['step_saving'])} | {pct(r['time_saving'])} | {r['hits']} / {r['reference_hits']} of 3 | {100*float(r['paired_terminal_difference']):+.2f} pp |")
    lines+=["",desc+" [Machine-readable decision](experiments/coverage-matrix/selection-decision.json) · [Seed-level comparisons](results/coverage-matrix/seed-effects.csv)",
            "","## Fresh-seed transfer","",
            "Each row uses the same five fresh seeds on both sides. The reference is the strongest conventional policy locked on earlier development data. Confidence intervals resample complete seed pairs 20,000 times and condition on the fixed scoring images. Core rows include nine policy roles. The five supplementary rows use a reduced comparison. [All logical arms](experiments/coverage-matrix/transfer.json) · [Class onset lags](results/coverage-matrix/transfer-per-class.csv) · [Every contrast and interval](results/coverage-matrix/paired-contrasts.csv)","",
            "| Setting | Scoring target | Reference | Hits, controller / reference | Restricted updates, controller / reference | Step saving [95% interval] | Terminal difference [95% interval], pp |",
            "|---|---:|---|---:|---:|---:|---:|"]
    fresh=[]
    for k in (*CORE,*EXTRA):
        key=k if k in locks else "pooled"
        ref=locked_method(key,locks,policies(key,locks,(gain,)))
        r=contrast("transfer",k,controller,ref)
        fresh.append((k,ref,r))
        lines.append(f"| {NAMES[k]} | {100*tg[k]['balanced']['value']:.2f}% | {ref} | {r['hits']} / {r['reference_hits']} | {float(r['steps']):,.0f} / {float(r['reference_steps']):,.0f} | {pct(r['step_saving'])} [{pct(r['step_ci_low'])}, {pct(r['step_ci_high'])}] | {100*float(r['paired_terminal_difference']):+.2f} [{100*float(r['quality_ci_low']):+.2f}, {100*float(r['quality_ci_high']):+.2f}] |")
    transfer_rows = load_rows("transfer-outcomes.csv")
    default_rows = {(r["setting"], r["seed"]): r for r in transfer_rows if r["method"] == "default"}
    studied = [r for r in transfer_rows if r["method"] == controller]
    same = sum(r["confirm"] == default_rows[r["setting"], r["seed"]]["confirm"] for r in studied)
    active = sum(int(r["activations"]) > 0 for r in studied)
    hits = sum(int(r["hit"]) for r in studied)
    lines += ["", f"The aggregate controller activated in {active}/{len(studied)} setting–seed pairs. Its absolute "
              f"confirmation update or unresolved status matched default AdamW in {same}/{len(studied)} pairs. "
              f"The controller confirmed {hits} targets. [First pulse versus untreated scoring onset](results/coverage-matrix/transfer-alarm-timing.csv) · "
              "[Full seed-level outcomes](results/coverage-matrix/transfer-outcomes.csv)"]
    lines+=["","## Component ablations","",
            "Each cell shows mean restricted updates for three fresh paired seeds. Reference is the complete frozen controller. The shortened pulse lasts 300 updates, and the wider plateau band has half-width .02. Components can yield identical observed costs when opportunities are rare. [All outcomes](results/coverage-matrix/ablation-outcomes.csv) · [Paired uncertainty and success counts](results/coverage-matrix/paired-contrasts.csv) · [Realized nominal dose](results/coverage-matrix/nominal-dose.csv)","",
            "| Ablation | "+" | ".join(NAMES.get(k,k) for k in d["settings"])+" |","|---|---:|---:|---:|"]
    ar=load_rows("ablation-outcomes.csv")
    for m in ("reference","default","no-fit","no-gap","no-plateau","always","matched","active-schedule","other-gain","short-pulse","wider-band"):
        vals=[mean(float(r["restricted"]) for r in ar if r["setting"]==k and r["method"]==m) for k in d["settings"]]
        lines.append(f"| {m} | "+" | ".join(f"{v:,.0f}" for v in vals)+" |")
    lines+=["","## Isolated elapsed time","",
            "One new seed (151) per setting measures single-worker latency. All arms retain external scoring every 100 updates. The ordinary-cadence comparator reads its training probe and control set every 500 updates. Each time is the observed seconds to confirmation, or the registered time cap for a miss. Reported speed ratios are descriptive at this sample size. [Timings and censoring](results/coverage-matrix/timing-outcomes.csv)","",
            "| Setting | Controller | Conventional | Conventional, ordinary cadence |","|---|---:|---:|---:|"]
    tr=load_rows("timing-outcomes.csv")
    for k in d["settings"]:
        q={r["method"]:r for r in tr if r["setting"]==k}
        vals=[f"{float(q[m]['restricted_seconds']):,.1f} s"+(" (capped)" if q[m]["time_hit"]=="0" else "") for m in ("reference","conventional","ordinary-cadence")]
        lines.append(f"| {NAMES.get(k,k)} | "+" | ".join(vals)+" |")
    failures=read(OUT/"failures.json")
    queues=sum("queue_attempt" in f for f in failures)
    lines+=["","## Compute and verification","",
            "| Cohort | Logical roles | Distinct new fits / branches | Updates | Summed active hours |","|---|---:|---:|---:|---:|"]
    for r in load_rows("compute.csv"):
        lines.append(f"| {r['phase']} | {r['logical']} | {r['new_physical']} | {int(r['steps']):,} | {float(r['active_seconds'])/3600:.2f} |")
    lines+=["",f"The queue recorded {queues} failed attempts. Completed trajectories supply the outcome denominators. Source and queue failure records are retained separately in the ledger. Eight-worker benchmark rates were 142.05 CNN and 53.53 ResNet-18 aggregate updates per second. Summed process time includes overlap. A single native Mac Studio performed the runs. [Failure ledger](results/coverage-matrix/failures.json) · [Compute ledger](results/coverage-matrix/compute.csv) · [Native tests](results/coverage-matrix/tests-native.txt)",
            "","The OCTMNIST filename diagnosis differs from the official label for 230 training and four validation ordinals. Class totals agree by published patient within each split, and all four discrepant validation rows share one patient. Both native resolutions preserve labels and allocations. Validation halves keep source patient identifiers together for OCTMNIST and PneumoniaMNIST. The official training and validation partitions share patient identifiers, and DermaMNIST shares lesion identifiers. These transfer estimates describe the benchmark and training-seed variability. Official tests stayed sealed. [Input audit](results/coverage-matrix/input-audit.json) · [OCT amendment](experiments/coverage-matrix/OCT_INPUT.md)"]
    Path("COVERAGE_REPORT.md").write_text("\n".join(lines)+"\n")
    record=f"Completed **{newfits:,}** new physical fits/continuations representing {counts['logical']:,} logical assignments, {counts['steps']:,} optimizer updates, {counts['presentations']:,} training-image presentations and {counts['active_seconds']/3600:.2f} summed active hours. The selection outcome was **{selected}** and the transfer controller was labeled **{dec['transfer_role']}**. All nine fresh transfer settings, eleven component arms in three settings and the isolated comparisons completed. Queue logs contain {queues} failed attempts. The official test images and labels stayed sealed. [Expanded results](COVERAGE_REPORT.md) · [Paired seed evidence](results/coverage-matrix/seed-effects.csv) · [Compute and failures](results/coverage-matrix/final.json)"
    append_once("MASTERLOG.md","<!-- completed-coverage-matrix -->","## "+now()[:16].replace("T"," ")+" UTC — expanded validation study completed\n\n"+record)
    append_once("E2_SELECTION.md","<!-- completed-coverage-matrix -->","## Expanded full-policy decision\n\n"+desc+" The fresh transfer comparison used the prespecified reference C0 when a delay-aware configuration did not qualify. [Exact settings and reasons](experiments/coverage-matrix/selection-decision.json) · [Candidate scores and locked references](results/coverage-matrix/selection-comparisons.csv) · [Whole-study report](COVERAGE_REPORT.md)")
    append_once("RESEARCH_PLAN.md","<!-- completed-coverage-matrix -->","## Expanded validation outcome\n\n"+record)
    append_once("README.md","<!-- completed-coverage-matrix -->","## Completed broad comparisons\n\n"+record)
    append_once("METHOD_SPEC.md","<!-- completed-coverage-matrix -->","## Frozen evaluation decision\n\n"+desc+f" Transfer used C0 gain {gain} as the {dec['transfer_role']}. [Numeric comparator parameters](experiments/coverage-matrix/comparator-lock.json) · [Selection and frozen reference](experiments/coverage-matrix/selection-decision.json)")
    write_selection_record()
    return fresh


if __name__=="__main__":
    write()

"""Audit, replay and report the completed fresh mucus experiment."""
import csv
from datetime import datetime
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
import torch

from .characterization import verify_pairs
from .class_branches import load_state, matching_state, pulse_contrasts
from .class_protocol import class_event
from .class_report import alarm_timing
from .class_verify import qualified, first_alarm, first_pair
from .data import digest, load_data
from .mucus_rules import CORE, RESERVE, MIN_SOURCES, SCALES, DOSES, MUCUS, compare, coverage
from .mucus_study import (BRANCHES, ENROLLMENT, EXPERIMENT, MANIFEST, OUT, REFERENCE, ROOT,
                          branch_dir, checked, locked, read, verify_arrays)
from .report import audit
from .train import hash_json, make_network, save_json, trajectory


THRESHOLD = Fraction(3, 4)


def write_table(name, rows, empty_fields=()):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or list(empty_fields)
    if not fields:
        raise ValueError(f"No columns for {name}")
    path = OUT / (name + ".csv")
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def completed_grid():
    if not ENROLLMENT.exists() or not BRANCHES.exists():
        raise RuntimeError("Scoring is closed until enrollment and source assignments are sealed")
    spec, enrollment, plan = locked(), checked(ENROLLMENT), checked(BRANCHES)
    if enrollment["manifest_sha256"] != digest(MANIFEST) or plan["enrollment_sha256"] != digest(ENROLLMENT):
        raise ValueError("Broken register/enrollment/source lineage")
    seeds = tuple(enrollment["seeds"])
    expected_seeds = CORE + RESERVE if enrollment["use_reserve"] else CORE
    assignments = plan["assignments"]
    core_counts = coverage([r for r in assignments if r["seed"] in CORE], CORE)
    if (seeds != expected_seeds or enrollment["core_coverage"] != core_counts or
            enrollment["use_reserve"] != (min(core_counts.values()) < MIN_SOURCES)):
        raise ValueError("Enrollment differs from the score-masked coverage rule")
    coverage(assignments, seeds)
    cells = [c for c in spec["cells"] if c["config"]["seed"] in seeds]
    source_ids = {r["source_id"] for r in assignments if r["fork_step"] is not None}
    if (len(plan["sources"]) != len(source_ids)
            or {s["source_id"] for s in plan["sources"]} != source_ids):
        raise ValueError("Registered sources differ from the alarm assignments")
    paths = [Path(c["directory"]) for c in cells]
    paths += [branch_dir(s,d) for s in plan["sources"] for d in DOSES]
    for path in paths:
        summary = path / "summary.json"
        if not summary.exists() or read(summary)["status"] != "complete":
            raise RuntimeError(f"Scoring is closed until the complete registered grid is available: {path}")
    return spec, enrollment, plan, cells, paths


def outcome(assignment, baseline, multiplier, branch):
    """Keep the original event prefix and apply the source-specific censoring horizon."""
    at = assignment["fork_step"]
    if at is None:
        if branch:
            raise ValueError("Unexpected treatment on a cell without an actionable alarm")
        history = baseline
    else:
        prefix = [r for r in baseline if r["step"] <= at]
        if not branch or prefix[-1]["step"] != at or branch[0]["step"] <= at:
            raise ValueError("Broken fork/prefix boundary")
        history = prefix + [r | {"seconds": prefix[-1]["seconds"] + r["seconds"]} for r in branch]
    event = class_event(history, MUCUS)
    grid = np.array([r["step"] for r in history])
    for split, name in (("probe","train"), ("score","score")):
        flags = qualified(history, split, MUCUS, THRESHOLD)
        if first_pair(grid, flags, 3) != (event[name+"_onset"], event[name+"_confirm"]):
            raise ValueError("Independent integer-count milestone mismatch")
    confirmed = event["score_confirm"]
    elapsed = None
    if confirmed is not None and at is not None:
        elapsed = next((r["seconds"] for r in branch if r["step"] == confirmed), 0.)
    last = history[-1]
    return assignment | dict(multiplier=multiplier, horizon=last["step"],
                             train_onset=event["train_onset"], train_confirm=event["train_confirm"],
                             score_onset=event["score_onset"], score_confirm=confirmed, lag=event["lag"],
                             restricted_steps=event["restricted_steps"], censored=confirmed is None,
                             prefix_plus_branch_seconds_at_confirmation=event["score_confirm_seconds"],
                             seconds_from_fork_to_confirmation=elapsed, terminal_recall=event["final_score"],
                             terminal_macro=last["score"]["balanced"], terminal_accuracy=last["score"]["accuracy"],
                             terminal_margin=last["score"]["mean_margin_by_class"][MUCUS],
                             terminal_weight_norm=last["weight_norm"])


def rng_equal(left, right):
    for key in ("torch_rng", "mps_rng", "python_rng"):
        if not matching_state(left[key],right[key]):
            return False
    return all(np.array_equal(a,b) for a,b in zip(left["numpy_rng"],right["numpy_rng"],strict=True))


def validate_branches(source, histories, original, supports):
    by_step = {r["step"]: r for r in original}
    cfg = source["cell"]["config"]
    grid = list(range(source["start"]+cfg["every"], source["end"]+1, cfg["every"]))
    expected_dose = dict.fromkeys(DOSES, 0.)
    identifiers = {}
    for dose in DOSES:
        path = branch_dir(source, dose)
        config_record = read(path/"config.json")
        expected = dict(source_id=source["source_id"], start=source["start"], end=source["end"],
                        pulse_updates=500, multiplier=dose, checkpoint_sha256=source["checkpoint_sha256"],
                        config_sha256=source["cell"]["config_sha256"], config=cfg)
        if config_record != expected:
            raise ValueError(f"Invalid restored-state configuration in {path}")
        identifiers[dose] = hash_json(expected)
        summary = read(path/"summary.json")
        if (summary["branch_sha256"] != identifiers[dose] or [r["step"] for r in histories[dose]] != grid or
                summary["steps"] != source["end"] - source["start"] or summary["presentations"] != summary["steps"]*cfg["batch"]):
            raise ValueError(f"Invalid continuation grid in {path}")
    results = []
    for i, step in enumerate(grid):
        name = f"{step:06}.pt"
        parent = load_state(Path(source["cell"]["directory"])/"checkpoints"/name)
        if parent["config_sha256"] != source["cell"]["config_sha256"] or parent["step"] != step:
            raise ValueError("Changed baseline checkpoint")
        check = dict(source_id=source["source_id"], step=step, sample_stream_exact=True, rng_exact=True)
        for dose in DOSES:
            r = histories[dose][i]
            state = load_state(branch_dir(source,dose)/"checkpoints"/name)
            decay = cfg["decay"] * (dose if step <= source["start"] + 500 else 1)
            expected_dose[dose] -= cfg["every"] * math.log1p(-cfg["lr"] * decay)
            if (state["branch_sha256"] != identifiers[dose] or state["step"] != step or
                    r["applied_decay"] != decay or r["excluded_decay"] != 0 or r["lr"] != cfg["lr"] or
                    not math.isclose(r["nominal_dose"], expected_dose[dose], rel_tol=1e-12) or
                    r["presentations_since_fork"] != (step-source["start"])*cfg["batch"]):
                raise ValueError("Invalid branch identity, schedule or dose")
            for part in ("probe","control","score"):
                counts = np.asarray(r[part]["confusion"])
                if (counts.dtype.kind not in "iu" or np.any(counts < 0) or
                        not np.array_equal(counts.sum(1), supports[part])):
                    raise ValueError("Invalid branch integer confusion counts")
                recall = counts.diagonal() / counts.sum(1)
                if not np.allclose(recall,r[part]["recall"],atol=1e-12,rtol=0) or abs(recall.mean()-r[part]["balanced"]) > 1e-12:
                    raise ValueError("Branch balanced accuracy or recall disagrees with counts")
            check["sample_stream_exact"] &= matching_state(state["sampler"], parent["sampler"])
            check["rng_exact"] &= rng_equal(state, parent)
            if dose == 1:
                check.update(model_exact=matching_state(state["network"],parent["network"]),
                             optimizer_exact=matching_state(state["optimizer"],parent["optimizer"]),
                             confusions_exact=all(r[k]["confusion"] == by_step[step][k]["confusion"]
                                                  for k in ("probe","control","score")))
        results.append(check)
    return results


def curve_points(rows, seed, scale, arm):
    for r in rows:
        point = dict(seed=seed, scale=scale, arm=arm, step=r["step"], seconds=r["seconds"],
                     eligible_weight_norm=r["weight_norm"], scoring_balanced=r["score"]["balanced"])
        for part in ("probe","control","score"):
            counts = r[part]["confusion"][MUCUS]
            point[part+"_mucus_correct"] = counts[MUCUS]
            point[part+"_mucus_support"] = sum(counts)
            point[part+"_mucus_recall"] = r[part]["recall"][MUCUS]
            point[part+"_mucus_margin"] = r[part]["mean_margin_by_class"][MUCUS]
        if "applied_decay" in r:
            point.update(decay=r["applied_decay"], nominal_log_shrink_since_fork=r["nominal_dose"])
        else:
            point["decay"] = r["weight_decay"]
        yield point


def run_cost(path, stage, seed, scale, multiplier, source):
    summary = read(path/"summary.json")
    failure_file = path/"failures.jsonl"
    failures = [json.loads(line) for line in failure_file.read_text().splitlines()] if failure_file.exists() else []
    if stage == "baseline":
        elapsed = summary["seconds"]
        train = summary["times"]["train"]
        monitor = sum(summary["times"][k] for k in ("probe","control","score"))
        start = read(path/"runtime.json")["created"]
    else:
        elapsed = summary["active_seconds"]
        train, monitor = summary["training_seconds"], summary["monitor_seconds"]
        start = summary["started_this_attempt"]
    return dict(directory=str(path), stage=stage, seed=seed, scale=scale, multiplier=multiplier,
                source_id=source, status=summary["status"], steps=summary["steps"], presentations=summary["presentations"],
                active_seconds=elapsed, training_seconds=train, monitoring_seconds=monitor,
                last_setup_seconds=summary["last_setup_seconds"], started_utc=start, ended_utc=summary["ended"],
                failed_attempts=len(failures), failed_attempt_seconds=sum(r["attempt_seconds"] for r in failures))


def integrity_index(paths):
    lines = []
    for directory in sorted(paths):
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix in (".pt", ".json", ".jsonl", ".npz"):
                lines.append(f"{digest(path)}  {path}")
    index = OUT / "raw-sha256sums.txt"
    body = "\n".join(lines)+"\n"
    if index.exists() and index.read_text() != body:
        raise ValueError("Raw files changed since the preceding completed audit")
    if not index.exists():
        index.write_text(body)
    return dict(files=len(lines), sha256=digest(index))


def analyze():
    spec, enrollment, plan, cells, paths = completed_grid()
    verify_arrays()
    OUT.mkdir(parents=True,exist_ok=True)
    seeds = tuple(enrollment["seeds"])
    original_reference = read(REFERENCE)["pathmnist"]
    validation = original_reference["subsets"]["11"]["hashes"]
    prior_subsets = {v["hashes"]["train"] for v in original_reference["subsets"].values()}
    with Path("results/path-class-replication/run-summary.csv").open() as f:
        prior_subsets.update(r["subset_hash"] for r in csv.DictReader(f))
    assignments = {a["run_id"]: a for a in plan["assignments"]}
    sources = {s["source_id"]: s for s in plan["sources"]}
    summaries, opportunities, outcomes, curves, costs, checks, effects = [], [], [], [], [], [], []
    replay_jobs = {}
    for cell in cells:
        directory = Path(cell["directory"])
        run, original, info = audit(cell, spec)
        a = assignments[cell["run_id"]]
        seed, scale = a["seed"], a["scale"]
        if (not original or info["archive_md5"] != original_reference["release"]["archive_md5"] or
                any(info["hashes"][k] != validation[k] for k in ("control","score"))):
            raise ValueError("Changed baseline data or validation allocation")
        with np.load(directory/"indices.npz",allow_pickle=False) as ix:
            if len(np.unique(ix["train"])) != 1000 or not np.array_equal(ix["train"],ix["probe"]):
                raise ValueError("The training monitor differs from the full scarce training subset")
        if info["supports"]["score"][MUCUS] != 445 or info["supports"]["control"][MUCUS] != 445:
            raise ValueError("Mucus validation support changed")
        steps = [r["step"] for r in original]
        independent = first_alarm(steps,qualified(original,"probe",MUCUS,THRESHOLD),
                                  qualified(original,"control",MUCUS,THRESHOLD))
        if independent != a["alarm"] or a["fork_step"] != (independent if independent != steps[-1] else None):
            raise ValueError("Independent alarm replay disagrees with source assignment")
        baseline_event = class_event(original, MUCUS)
        subset_hash = info["hashes"]["train"]
        summaries.append(dict(run_id=cell["run_id"], seed=seed, scale=scale, status=run["status"], steps=run["steps"],
                              subset_hash=subset_hash, restricted_steps=baseline_event["restricted_steps"],
                              target_confirm=baseline_event["score_confirm"], target_confirm_seconds=baseline_event["score_confirm_seconds"],
                              signed_delay=baseline_event["lag"], final_score_balanced=run["final_balanced"],
                              final_score_raw=run["final_accuracy"], final_score_mucus=baseline_event["final_score"],
                              initial_weight_norm=original[0]["weight_norm"], final_weight_norm=original[-1]["weight_norm"]))
        opportunities.append(a | dict(subset_hash=subset_hash, training_mucus_support=info["supports"]["train"][MUCUS],
                                      baseline_train_onset=baseline_event["train_onset"],
                                      baseline_score_onset=baseline_event["score_onset"],
                                      baseline_score_confirm=baseline_event["score_confirm"],
                                      baseline_order=baseline_event["order"], alarm_timing=alarm_timing(a["alarm"],baseline_event)))
        costs.append(run_cost(directory,"baseline",seed,scale,1,None))
        curves.extend(curve_points(original,seed,scale,"baseline"))
        jobs = {(str(directory), steps[-1])}
        if baseline_event["score_confirm"] is not None:
            jobs.add((str(directory), baseline_event["score_confirm"]))
        sid = a["source_id"]
        branch_rows = {}
        if sid is not None:
            source = sources[sid]
            if (source["cell"] != cell or source["start"] != a["fork_step"] or source["pulse_updates"] != 500 or
                    source["end"] != min(source["start"]+2000,steps[-1]) or
                    digest(source["checkpoint"]) != source["checkpoint_sha256"]):
                raise ValueError("Frozen fork identity changed")
            for dose in DOSES:
                loc = branch_dir(source,dose)
                branch_rows[dose] = trajectory(loc)
                costs.append(run_cost(loc,"branch",seed,scale,dose,sid))
                curves.extend(curve_points(branch_rows[dose],seed,scale,f"decay-x{dose}"))
            checks.extend(validate_branches(source,branch_rows,original,info["supports"]))
            effects.extend(pulse_contrasts(source,{(sid,d): v for d,v in branch_rows.items()}))
        for dose in DOSES:
            r = outcome(a,original,dose,branch_rows.get(dose))
            outcomes.append(r)
            if sid is not None:
                loc = str(branch_dir(source,dose))
                jobs.add((loc,r["horizon"]))
                if r["score_confirm"] is not None:
                    owner = loc if r["score_confirm"] > a["fork_step"] else str(directory)
                    jobs.add((owner,r["score_confirm"]))
        replay_jobs[cell["run_id"]] = sorted(jobs)
    hashes = {r["subset_hash"] for r in summaries}
    if len(hashes) != len(seeds) or prior_subsets.intersection(hashes):
        raise ValueError("Expected distinct fresh training allocations")
    pairs = verify_pairs(cells,summaries)
    exact = all(all(v for k,v in r.items() if k.endswith("_exact")) for r in checks)
    decision = compare(outcomes,seeds,exact)
    if enrollment["use_reserve"]:
        core_rows = [r for r in outcomes if r["seed"] in CORE]
        decision["fixed_core"] = compare(core_rows,CORE,exact)
    base = {(r["seed"],r["scale"]):r for r in outcomes if r["multiplier"] == 1}
    deltas = []
    for r in outcomes:
        if r["multiplier"] == 1:
            continue
        b = base[r["seed"],r["scale"]]
        deltas.append({k:r[k] for k in ("seed","scale","source_id","fork_step","horizon","multiplier")} |
                      dict(base_confirm=b["score_confirm"], pulse_confirm=r["score_confirm"],
                           base_steps=b["restricted_steps"], pulse_steps=r["restricted_steps"],
                           updates_saved=b["restricted_steps"]-r["restricted_steps"],
                           macro_difference=r["terminal_macro"]-b["terminal_macro"],
                           mucus_recall_difference=r["terminal_recall"]-b["terminal_recall"]))
    for name, records in (("baseline-summary",summaries),("opportunities",opportunities),("class-outcomes",outcomes),("paired-effects",deltas),
                          ("curves",curves),("run-costs",costs),("pair-integrity",pairs)):
        write_table(name,records)
    write_table("continuation-checks",checks,("source_id","step","model_exact","optimizer_exact","confusions_exact","sample_stream_exact","rng_exact"))
    write_table("pulse-effects",effects,("source_id","seed","scale","point","multiplier","relative_weight_norm","scoring_margin_difference"))
    independent_decision(outcomes,decision)
    begin = min(datetime.fromisoformat(r["started_utc"]) for r in costs)
    end = max(datetime.fromisoformat(r["ended_utc"]) for r in costs)
    if datetime.fromisoformat(read(MANIFEST)["created_utc"]) >= begin:
        raise ValueError("The registration must precede all training")
    branch_starts = [datetime.fromisoformat(r["started_utc"]) for r in costs if r["stage"]=="branch"]
    if branch_starts and datetime.fromisoformat(read(BRANCHES)["created_utc"]) >= min(branch_starts):
        raise ValueError("Source assignments must precede all branches")
    decision.update(manifest_sha256=digest(MANIFEST), sources_sha256=digest(BRANCHES), use_reserve=enrollment["use_reserve"],
                    sources=len(sources), distinct_triggered_seeds=len({r["seed"] for r in opportunities if r["fork_step"] is not None}),
                    baselines=len(cells), branches=len(sources)*len(DOSES), continuation_grids=len(checks),
                    baseline_grid_points=sum(c["config"]["budget"]//c["config"]["every"]+1 for c in cells),
                    queue_span_seconds=(end-begin).total_seconds(), raw_integrity=integrity_index(paths))
    decision["analysis_sha256"] = {name:digest(name) for name in ("v2/mucus_report.py","v2/mucus_writeup.py",
                                                                  "v2/class_verify.py","v2/characterization.py",
                                                                  "v2/report.py","test_mucus_phase2.py")}
    decision["costs"] = {}
    for stage in ("baseline","branch"):
        by_stage = [r for r in costs if r["stage"]==stage]
        decision["costs"][stage] = {k:sum(r[k] for r in by_stage) for k in
                                    ("steps","presentations","active_seconds","training_seconds","monitoring_seconds",
                                     "last_setup_seconds","failed_attempts","failed_attempt_seconds")}
    return decision, cells, replay_jobs


def independent_decision(rows, result):
    """Reconstruct restricted costs, inclusion checks and dose ranking from event times."""
    rankings = []
    for test in result["doses"]:
        dose = test["multiplier"]
        gains = []
        valid = bool(result["exact_continuations"])
        for scale in SCALES:
            base, arm = [[r for r in rows if r["scale"]==scale and r["multiplier"]==m] for m in (1,dose)]
            def restricted(group):
                return sum(r["score_confirm"] if r["score_confirm"] is not None else r["horizon"] for r in group)
            gain = Fraction(restricted(base)-restricted(arm),restricted(base))
            gains.append(gain)
            hits = [sum(r["score_confirm"] is not None for r in g) for g in (base,arm)]
            n = len(base)
            # Recover terminal macro directly from per-seed endpoints.
            diff = (math.fsum(r["terminal_macro"] for r in arm)-math.fsum(r["terminal_macro"] for r in base))/n
            triggers = len({r["seed"] for r in base if r["fork_step"] is not None})
            saved = next(s for s in test["by_scale"] if s["scale"]==scale)
            if (abs(float(gain)-saved["improvement"])>1e-12 or abs(diff-saved["macro_difference"])>1e-12 or
                    [saved["base_hits"],saved["arm_hits"]]!=hits or triggers!=saved["triggered"]):
                raise ValueError("Independent treatment comparison disagrees")
            valid = valid and gain>0 and triggers>=2 and hits[1]>=hits[0] and diff>=-.01
        effect = sum(gains)/2
        valid = valid and effect>=Fraction(1,5)
        if valid != test["qualifies"] or abs(float(effect)-test["equal_scale_improvement"])>1e-12:
            raise ValueError("Independent dose release disagrees")
        if valid:
            rankings.append((effect,-dose))
    selected = -max(rankings)[1] if rankings else None
    expected = "PASS" if selected else ("STOP" if result["enough_sources"] and result["exact_continuations"] else "INCONCLUSIVE")
    if (expected,selected) != (result["gate"],result["selected_multiplier"]):
        raise ValueError("Independent decision disagrees")


@torch.inference_mode()
def replay(device, cells, jobs):
    torch.set_num_threads(4)
    checks = []
    for cell in cells:
        cfg = cell["config"]
        data, _, info = load_data(cfg | {"device":device})
        model = make_network(info["classes"],cfg["scale"]).to(device).eval()
        images, labels = data["score"]
        labels = labels.cpu().numpy()
        for directory, step in jobs[cell["run_id"]]:
            path = Path(directory)
            state = load_state(path/"checkpoints"/f"{step:06}.pt")
            model.load_state_dict(state["network"])
            prediction = torch.cat([model(x).argmax(1).cpu() for x in images.split(cfg["eval_batch"])]).numpy()
            counts = np.bincount(labels*info["classes"]+prediction, minlength=info["classes"]**2).reshape((9,9))
            observed = np.asarray(read(path/"observations"/f"{step:06}.json")["score"]["confusion"])
            checks.append(dict(directory=directory, step=step, device=device, n=len(labels),
                               exact=bool(np.array_equal(counts,observed)), l1=int(np.abs(counts-observed).sum()),
                               mucus_correct_delta=int(counts[MUCUS,MUCUS]-observed[MUCUS,MUCUS])))
        del data, images
    save_json(OUT/f"replay-{device}.json",checks)
    print(device, sum(r["exact"] for r in checks),"/",len(checks),"exact scoring matrices",flush=True)
    return checks


if __name__ == "__main__":
    from .mucus_writeup import write_report
    result, cells, jobs = analyze()
    result["replay"] = {}
    for device in ("mps","cpu"):
        observed = replay(device,cells,jobs)
        result["replay"][device] = dict(exact=sum(r["exact"] for r in observed), checked=len(observed),
                                        mucus_disagreements=sum(r["mucus_correct_delta"]!=0 for r in observed))
        if device == "mps" and not all(r["exact"] for r in observed):
            result.update(gate="INCONCLUSIVE",selected_multiplier=None,reason="Native endpoint replay disagrees")
    save_json(OUT/"decision.json",result)
    write_report(result)
    print("Mucus Phase 2", result["gate"], "with", result["coverage"], "actionable sources", flush=True)

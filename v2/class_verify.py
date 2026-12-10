"""Recompute the registered recall milestones and alarms from saved integer counts."""
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np

from .class_study import OUT, locked_manifest, read
from .train import save_json, trajectory


def qualified(history, split, label, threshold):
    counts = np.asarray([row[split]["confusion"][label] for row in history], dtype=np.int64)
    support = counts.sum(axis=1)
    if np.any(support <= 0):
        raise ValueError(f"Missing support for class {label} on {split}")
    return counts[:, label] * threshold.denominator >= support * threshold.numerator


def streak_starts(above, length):
    if len(above) < length:
        return np.empty(0, dtype=np.int64)
    windows = np.lib.stride_tricks.sliding_window_view(above, length)
    return np.flatnonzero(windows.all(axis=1))


def first_pair(steps, above, persistence):
    starts = streak_starts(above, persistence)
    if not len(starts):
        return None, None
    i = starts[0]
    return int(steps[i]), int(steps[i + persistence - 1])


def first_alarm(steps, train_above, control_above):
    training_confirmations = streak_starts(train_above, 3) + 2
    below_control = streak_starts(~control_above, 2) + 1
    candidates = np.intersect1d(training_confirmations, below_control)
    control_confirmations = streak_starts(control_above, 3) + 2
    if len(control_confirmations):
        candidates = candidates[candidates < control_confirmations[0]]
    return int(steps[candidates[0]]) if len(candidates) else None


def csv_rows(name):
    with (OUT / name).open() as source:
        return list(csv.DictReader(source))


def optional_int(value):
    return int(value) if value != "" else None


def verify():
    if not (OUT / "decision.json").is_file():
        raise RuntimeError("The fixed baseline cohort must finish before verification")
    registered = locked_manifest()
    complete = {r["run_id"] for r in csv_rows("run-summary.csv") if r["status"] == "complete"}
    histories = {cell["run_id"]: trajectory(Path(cell["directory"]))
                 for cell in registered["cells"] if cell["run_id"] in complete}
    primary = [r for r in csv_rows("class-events.csv") if r["status"] == "complete"]
    sensitivity = csv_rows("sensitivity.csv")
    labels = {"MUC": 4, "NORM": 6, "ADI": 0}
    decision = read(OUT / "decision.json")
    counts = {}
    for row in primary + sensitivity:
        run_id = row["run_id"]
        history = histories[run_id]
        steps = np.asarray([r["step"] for r in history])
        label = labels[row["class_name"]]
        threshold = Fraction(row.get("threshold", "3/4"))
        persistence = int(row.get("persistence", 3))
        observed = []
        for split, prefix in (("probe", "train"), ("score", "score")):
            above = qualified(history, split, label, threshold)
            pair = first_pair(steps, above, persistence)
            recorded = (optional_int(row[prefix + "_onset"]), optional_int(row[prefix + "_confirm"]))
            if pair != recorded:
                raise ValueError(f"Recall milestone disagreement in {run_id}, {label}, {split}")
            observed.append(pair)
        (fit, _), (score, confirmed) = observed
        lag = score - fit if score is not None and fit is not None else None
        if optional_int(row["lag"]) != lag or int(row["restricted_steps"]) != (confirmed if confirmed is not None else steps[-1]):
            raise ValueError(f"Signed lag or horizon disagreement in {run_id}, {label}")
        if lag is not None and lag > 0:
            key = (threshold, persistence, row["class_name"], int(row["scale"]))
            counts.setdefault(key, set()).add(int(row["seed"]))
    joint_checks = 0
    if decision["completed"] == decision["planned"]:
        specifications = [(Fraction(3, 4), 3, decision)]
        for name, result in decision["sensitivity"].items():
            target, streak = name.split("-p")
            specifications.append((Fraction(target), int(streak), result))
        for target, streak, result in specifications:
            for name, outcome in result["classes"].items():
                standard = counts.get((target, streak, name, 1), set())
                enlarged = counts.get((target, streak, name, 4), set())
                if sorted(standard & enlarged) != outcome["joint_seeds"]:
                    raise ValueError(f"Paired decision disagreement at {target}, {streak}, {name}")
                joint_checks += 1
    alarms = [r for r in csv_rows("alarms.csv") if r["cohort"] == "replication" and r["detector"] == "class"]
    for row in alarms:
        history = histories[row["run_id"]]
        label = labels[row["class_name"]]
        at = first_alarm([r["step"] for r in history],
                         qualified(history, "probe", label, Fraction(3, 4)),
                         qualified(history, "control", label, Fraction(3, 4)))
        if at != optional_int(row["alarm"]):
            raise ValueError(f"Alarm disagreement in {row['run_id']}, {label}")
    report = dict(complete_runs=len(histories), primary_class_run_outcomes=len(primary),
                  sensitivity_class_run_outcomes=len(sensitivity), paired_seed_sets=joint_checks,
                  class_run_alarms=len(alarms), all_exact=True)
    save_json(OUT / "independent-counts.json", report)
    return report


if __name__ == "__main__":
    print(verify())

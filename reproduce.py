"""Reproduce the AMI paper and rerun its registered PyTorch comparisons."""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MATRIX_STAGES = ("screen", "calibration", "selection", "transfer", "ablation", "timing")


def read(path):
    return json.loads(Path(path).read_bytes())


def evidence():
    return Path("evidence") if Path("evidence").is_dir() else Path("runs")


def figure1(directory=None):
    """Recompute the example from integer confusion counts and check the plotted source."""
    from manuscript.figures import representative_case
    from manuscript.observations import observations
    from v2.class_protocol import CLASSES, class_alarm, class_event, crossing

    case = representative_case()
    run = case["run_id"]
    label = CLASSES[case["class_name"]]
    points = observations(directory or evidence() / "path-class-replication" / run)
    if [p["step"] for p in points] != list(range(0, 5001, 100)):
        raise ValueError(f"Expected the complete registered observation grid for {run}")
    online = [{k: p[k] for k in ("step", "probe", "control")} for p in points]
    alarm = class_alarm(online, label)
    event = class_event(points, label)
    target = read("results/v2-e1/scarce/targets.json")["pathmnist"]["balanced"]["value"]
    totals = []
    for point in points:
        matrix = point["score"]["confusion"]
        totals.append(sum(row[i] / sum(row) for i, row in enumerate(matrix)) / len(matrix))
    overall = crossing(totals, target, 3)
    if overall is None:
        raise ValueError(f"The rerun did not confirm the registered overall target of {target:.2%}")
    onset, confirm = overall
    tissue = points[confirm]["score"]["confusion"][label]
    with Path("results/path-class-replication/alarms.csv").open(newline="") as stream:
        recorded, = (r for r in csv.DictReader(stream)
                     if (r["run_id"], r["cohort"], r["class_name"], r["detector"])
                     == (run, "replication", case["class_name"], "class"))
    if alarm != int(recorded["alarm"]) or any(event[k] != int(case[k]) for k in (
            "train_onset", "train_confirm", "score_onset", "score_confirm", "lag")):
        raise ValueError("The replayed endpoints differ from the published Figure 1 example")
    if event["score_onset"] - alarm != int(recorded["lead_to_onset"]):
        raise ValueError("The replayed warning lead differs from the published example")
    with Path("results/path-class-replication/class-curves.csv").open(newline="") as stream:
        plot = {int(r["step"]): r for r in csv.DictReader(stream)
                if r["run_id"] == run and r["class_name"] == case["class_name"]}
    for point, balanced in zip(points, totals, strict=True):
        row = plot[point["step"]]
        if not math.isclose(balanced, float(row["score_balanced"]), abs_tol=1e-12):
            raise ValueError(f"Overall curve differs at step {point['step']}")
        for split in ("probe", "control", "score"):
            counts = point[split]["confusion"][label]
            if (counts[label], sum(counts)) != (int(row[split+"_correct"]), int(row[split+"_support"])):
                raise ValueError(f"{split} class counts differ at step {point['step']}")
    checks = ", ".join(f"{p['step']:,} ({b:.2%})" for p, b in zip(
        points[onset:confirm + 1], totals[onset:confirm + 1], strict=True))
    print(f"{run}\nThe overall target was {target:.2%}. The first three qualifying checks were {checks}.")
    print(f"At step {points[confirm]['step']} the model recognized "
          f"{tissue[label]}/{sum(tissue)} normal colon lining images ({tissue[label]/sum(tissue):.2%}).")
    print(f"Training onset {event['train_onset']:,}, warning {alarm:,}, "
          f"scoring onset {event['score_onset']:,}, scoring confirmation {event['score_confirm']:,}.")
    print(f"The generalization delay was {event['lag']:,} steps and the warning lead was "
          f"{event['score_onset']-alarm:,} steps.")
    five = class_event(points, label, persistence=5)
    if five["lag"] is None:
        print("The exploratory five-check delay was unresolved within this run.")
    else:
        print(f"With five checks on each curve, training onset was {five['train_onset']:,} "
              f"and scoring onset was {five['score_onset']:,}, a delay of {five['lag']:,} steps.")
    endpoints = ("train_onset", "train_confirm", "score_onset", "score_confirm", "lag")
    return [
        {"run_id": run, "class_name": case["class_name"], "threshold": "3/4", "persistence": length,
         "analysis": role, **{key: outcome[key] for key in endpoints}}
        for length, role, outcome in ((3, "registered primary", event), (5, "exploratory", five))
    ]


def paper(pdf):
    from manuscript import class_at_target, class_persistence, figures, tables, update_transfer
    from v2.report import table

    table(Path("results/path-class-replication/figure1-streak-length.csv"), figure1())
    class_persistence.compare(evidence() / "path-class-replication")
    class_at_target.main()
    tables.main()
    update_transfer.tex(evidence() / "coverage-matrix")
    figures.delay_example()
    figures.e1()
    figures.lags()
    if pdf:
        output = ROOT / "output" / "pdf"
        output.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tectonic", "--untrusted", "-o", str(output), "ami2027.tex"],
                       cwd=ROOT / "manuscript", check=True)


def train_figure():
    from manuscript.figures import representative_case
    from v2.class_study import locked_manifest
    from v2.train import train_cell

    run = representative_case()["run_id"]
    cell, = (c for c in locked_manifest()["cells"] if c["run_id"] == run)
    directory = Path("runs/reproduction") / run
    train_cell(cell["config"], directory)
    figure1(directory)


def policy(stage, run_id, list_only):
    from v2.data import digest
    from v2.matrix_train import EXP, code_hash, train_job
    from v2.train import hash_json

    spec = read(EXP / f"{stage}.json")["spec"]
    payload = spec["payload"]
    if spec["protocol_sha256"] != digest(EXP / "POLICIES.md") or payload["source_sha256"] != code_hash():
        raise ValueError(f"The registered {stage} code or design has changed")
    cells = payload["cells"]
    if run_id is not None:
        cells = [c for c in cells if c["id"] == run_id]
        if not cells:
            raise ValueError(f"No {stage} configuration has ID {run_id}")
    for cell in cells:
        if hash_json(cell["config"])[:20] != cell["id"]:
            raise ValueError(f"Configuration checksum mismatch for {cell['id']}")
        print(stage, cell["id"], cell["setting"], cell["method"], cell["seed"], flush=True)
        if not list_only:
            train_job(cell["config"], Path("runs/reproduction/coverage-matrix") / cell["id"])


def new_mucus(destination):
    """Stage the locked starting records, leaving enrollment and branch decisions to this rerun."""
    from v2.mucus_study import MANIFEST, locked

    spec = locked()
    paths = {Path(p) for p in spec["locked_files"]}
    paths.update(Path("v2").glob("*.py"))
    paths.update((MANIFEST, MANIFEST.with_suffix(".sha256"), Path("archives.json"), Path("fetch.py"),
                  Path("results/path-class-replication/run-summary.csv")))
    destination.mkdir(parents=True, exist_ok=False)
    for path in sorted(paths):
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    print(f"Prepared {destination}. Run the data preparation and Phase 2 commands there.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("figure1", help="replay the warning and both panels from saved counts")
    check.add_argument("--observations", type=Path, help="directory of a full rerun of the Figure 1 seed")
    build = commands.add_parser("paper", help="regenerate the tables and three published figures")
    build.add_argument("--pdf", action="store_true", help="also compile the paper with Tectonic")
    commands.add_parser("train-figure", help="train the registered Figure 1 seed on MPS and compare its curves")
    fresh = commands.add_parser("new-mucus", help="prepare a new directory for the registered Phase 2 study")
    fresh.add_argument("directory", type=Path)
    method = commands.add_parser("policy", help="inspect or rerun frozen whole-model policy configurations")
    method.add_argument("stage", choices=MATRIX_STAGES)
    action = method.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="list physical ID, setting, method and seed")
    action.add_argument("--id", help="run one physical configuration")
    action.add_argument("--all", action="store_true", help="run this stage sequentially")
    args = parser.parse_args()
    directory = getattr(args, "directory", None) or getattr(args, "observations", None)
    directory = directory.resolve() if directory is not None else None
    os.chdir(ROOT)
    if args.command == "figure1":
        figure1(directory)
    elif args.command == "paper":
        paper(args.pdf)
    elif args.command == "train-figure":
        train_figure()
    elif args.command == "new-mucus":
        new_mucus(directory)
    else:
        policy(args.stage, args.id, args.list)


if __name__ == "__main__":
    main()

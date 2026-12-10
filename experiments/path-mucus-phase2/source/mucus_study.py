"""Register and execute the score-masked Phase 2 PathMNIST mucus experiment."""
import argparse
import fcntl
from pathlib import Path
import shutil

import torch

from .class_branches import run_arm
from .class_protocol import class_alarm
from .class_study import locked_manifest as prior_registration, read
from .data import digest, load_data
from .mucus_rules import CORE, RESERVE, MIN_SOURCES, DOSES, MUCUS, coverage
from .study import config
from .train import hash_json, now, save_json, source_hash, train_cell, trajectory


EXPERIMENT = Path("experiments/path-mucus-phase2")
ROOT = Path("runs/path-mucus-phase2")
OUT = Path("results/path-mucus-phase2")
MANIFEST = EXPERIMENT / "manifest.json"
ENROLLMENT = EXPERIMENT / "enrollment.json"
BRANCHES = EXPERIMENT / "branches.json"
DESIGN = EXPERIMENT / "DESIGN.md"
REFERENCE = Path("results/v2-e1/data-audit.json")
PRIOR = Path("experiments/path-class-replication")
LOCKED_FILES = (DESIGN, Path(__file__).relative_to(Path.cwd()), Path("v2/mucus_rules.py"),
                Path("v2/class_protocol.py"), Path("v2/class_branches.py"), Path("v2/study.py"),
                REFERENCE, PRIOR/"manifest.json", PRIOR/"mechanism-manifest.json",
                Path("results/path-class-replication/mechanism/decision.json"),
                Path("experiments/v2-e1/environment.lock.txt"))


def verify_arrays():
    release = read(REFERENCE)["pathmnist"]["release"]
    cache = Path("data/v2-cache/pathmnist_64")
    expected_names = {split + "_" + content + ".npy" for split in ("train", "val")
                      for content in ("images", "labels")}
    if set(release["arrays_sha256"]) != expected_names:
        raise ValueError("Unexpected permitted arrays")
    if read(cache/"release.json") != release:
        raise ValueError("Changed cached release")
    if any(digest(cache/name) != value for name, value in release["arrays_sha256"].items()):
        raise ValueError("Cached train/validation array hash mismatch")


def sealed_record(path, specification):
    checksum = path.with_suffix(".sha256")
    if path.exists():
        if read(path)["specification"] != specification:
            raise ValueError(f"Existing registration differs at {path}")
    else:
        save_json(path, dict(created_utc=now(), specification=specification))
    expected = f"{digest(path)}  {path.name}\n"
    if checksum.exists() and checksum.read_text() != expected:
        raise ValueError(f"Registration digest mismatch at {path}")
    if not checksum.exists():
        checksum.write_text(expected)
    return specification


def checked(path):
    if digest(path) != path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError(f"Changed sealed record {path}")
    return read(path)["specification"]


def register():
    if MANIFEST.exists() or ROOT.exists():
        raise FileExistsError("A registration or training directory already exists")
    historical = prior_registration()
    prior_branches = read(PRIOR/"mechanism-manifest.json")["specification"]
    if prior_branches["implementation_sha256"] != digest("v2/class_branches.py"):
        raise ValueError("Original matched-branch implementation differs")
    if historical["source_sha256"] != source_hash():
        raise ValueError("Original training implementation differs")
    past = set()
    for path in Path("runs").rglob("config.json"):
        record = read(path)
        candidate = record.get("config", record).get("seed")
        if candidate is not None:
            past.add(candidate)
    if past.intersection(CORE + RESERVE):
        raise ValueError("A registered seed already has a training record")
    verify_arrays()
    cells = []
    for i, seed in enumerate(CORE + RESERVE):
        for scenario in (("S2","S4") if i % 2 == 0 else ("S4","S2")):
            cfg = config("pathmnist", scenario, seed, 128)
            cfg["phase"] = "E2 fresh mucus pulse follow-up"
            key = hash_json(cfg)
            name = f"pathmnist-{scenario}-seed{seed}-{key[:10]}"
            cells.append(dict(run_id=name, config=cfg, config_sha256=key,
                              wave="core" if seed in CORE else "reserve", directory=str(ROOT/"baseline"/name)))
    lock = {str(p): digest(p) for p in LOCKED_FILES}
    snap = EXPERIMENT / "source"
    snap.mkdir(parents=True, exist_ok=True)
    for name in ("mucus_study.py","mucus_rules.py"):
        shutil.copyfile(Path("v2")/name, snap/name)
    sealed_record(MANIFEST, dict(core=list(CORE), reserve=list(RESERVE), cells=cells,
                                source_sha256=source_hash(), locked_files=lock, prior_run_seeds=sorted(past),
                                minimum_triggers_per_scale=MIN_SOURCES, multipliers=list(DOSES),
                                pulse_updates=500, followup_updates=2000))
    print("Registered 12 paired seeds and one conditional eight-pair reserve.", flush=True)


def locked():
    spec = checked(MANIFEST)
    if spec["source_sha256"] != source_hash() or any(digest(p) != h for p,h in spec["locked_files"].items()):
        raise ValueError("The registered design or implementation changed")
    if any(hash_json(c["config"]) != c["config_sha256"] for c in spec["cells"]):
        raise ValueError("Registered configuration mismatch")
    return spec


def assignment(cell):
    directory = Path(cell["directory"])
    inputs = [{k: row[k] for k in ("step", "probe", "control")} for row in trajectory(directory)]
    cfg = cell["config"]
    if [r["step"] for r in inputs] != list(range(0, cfg["budget"]+1, cfg["every"])):
        raise ValueError(f"Incomplete alarm grid for {directory}")
    alarm = class_alarm(inputs, MUCUS)
    fork = alarm if alarm is not None and alarm < cfg["budget"] else None
    return dict(run_id=cell["run_id"], seed=cfg["seed"], scale=cfg["scale"], alarm=alarm, fork_step=fork,
                source_id=f"{cell['run_id']}-u{fork:04}" if fork is not None else None)


def make_sources(cells, assignments):
    by_id = {c["run_id"]: c for c in cells}
    sources = []
    for row in assignments:
        if row["fork_step"] is None:
            continue
        cell = by_id[row["run_id"]]
        start = row["fork_step"]
        checkpoint = Path(cell["directory"])/"checkpoints"/f"{start:06}.pt"
        sources.append(dict(source_id=row["source_id"], cell=cell, classes=["MUC"],
                            start=start, end=min(start+2000, cell["config"]["budget"]),
                            pulse_updates=500, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint)))
    return sources


def branch_dir(source, dose):
    return ROOT/"branches"/source["source_id"]/f"decay-x{dose}"


def attempt(job, description):
    for n in (1, 2):
        try:
            result = job()
            print(description, result["status"], flush=True)
            return True
        except (RuntimeError, ValueError, OSError, FloatingPointError) as error:
            print(description, "attempt", n, type(error).__name__, str(error), flush=True)
    return False


def run_wave(cells):
    failed = []
    for cell in cells:
        def baseline():
            return train_cell(cell["config"], Path(cell["directory"]))
        if not attempt(baseline, cell["run_id"]):
            failed.append(cell["run_id"])
    if failed:
        raise RuntimeError(f"Unrecovered baseline records: {failed}")
    return [assignment(cell) for cell in cells]


def run():
    spec = locked()
    if not torch.backends.mps.is_available():
        raise RuntimeError("The registered native MPS device is unavailable")
    verify_arrays()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/"queue.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        core = [c for c in spec["cells"] if c["wave"] == "core"]
        assignments = run_wave(core)
        counts = coverage(assignments, CORE)
        reserve = min(counts.values()) < MIN_SOURCES
        enrollment = dict(manifest_sha256=digest(MANIFEST), core_coverage=counts, use_reserve=reserve,
                          seeds=list(CORE + RESERVE if reserve else CORE))
        sealed_record(ENROLLMENT, enrollment)
        print("Core actionable alarms", counts, "reserve", reserve, flush=True)
        if reserve:
            assignments += run_wave([c for c in spec["cells"] if c["wave"] == "reserve"])
        sources = make_sources(spec["cells"], assignments)
        sealed_record(BRANCHES, dict(enrollment_sha256=digest(ENROLLMENT), assignments=assignments, sources=sources))
        print("Sealed", len(sources), "matched source checkpoints", flush=True)
        failed = []
        for i, source in enumerate(sources):
            cfg = source["cell"]["config"]
            data, _, info = load_data(cfg)
            for dose in DOSES[i%3:] + DOSES[:i%3]:
                def branch():
                    return run_arm(source, dose, data, info["classes"], branch_dir(source, dose))
                name = f"{source['source_id']} decay ×{dose}"
                if not attempt(branch, name):
                    failed.append(name)
            del data
        if failed:
            raise RuntimeError(f"Unrecovered branch records: {failed}")
        print("Completed all enrolled baselines and matched branches.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register","dry-run","run"))
    action = parser.parse_args().action
    if action == "register":
        register()
    elif action == "dry-run":
        for cell in locked()["cells"]:
            print(cell["wave"], cell["run_id"])
    else:
        run()

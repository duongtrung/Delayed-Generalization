"""Preregister and run the paired PathMNIST class follow-up independently of E1 discovery."""
import argparse
import json
from pathlib import Path

from .class_protocol import SEEDS
from .data import digest
from .study import config
from .train import hash_json, now, save_json, source_hash, train_cell


EXPERIMENT = Path("experiments/path-class-replication")
RUNS = Path("runs/path-class-replication")
OUT = Path("results/path-class-replication")
MANIFEST = EXPERIMENT/"manifest.json"
DESIGN = EXPERIMENT/"DESIGN.md"
PILOT = Path("experiments/v2-e1/manifest.json")
SOURCES = (DESIGN, Path("v2/class_protocol.py"), Path("v2/class_study.py"), PILOT,
           Path("v2/study.py"), Path("experiments/v2-e1/environment.lock.txt"),
           Path("results/v2-e1/data-audit.json"), Path("results/v2-e1/scarce/class-milestones.csv"))


def read(path):
    return json.loads(Path(path).read_text())


def registration():
    if MANIFEST.exists() or (RUNS.exists() and any(RUNS.iterdir())):
        raise FileExistsError("This registration or cohort already exists")
    past={read(path).get("seed") for path in Path("runs").rglob("config.json")}
    if past.intersection(SEEDS):
        raise ValueError("A replication seed has already been used for training")
    pilot=read(PILOT)
    if source_hash()!=pilot["source_sha256"]:
        raise ValueError("Training source differs from the original E1 cohort")
    cells=[]
    for i,seed in enumerate(SEEDS):
        for scenario in (("S2","S4") if i%2==0 else ("S4","S2")):
            cfg=config("pathmnist",scenario,seed,128)
            cfg["phase"]="E1 PathMNIST class replication"
            fingerprint=hash_json(cfg)
            name=f"pathmnist-{scenario}-seed{seed}-{fingerprint[:10]}"
            cells.append(dict(run_id=name,config=cfg,config_sha256=fingerprint,directory=str(RUNS/name)))
    save_json(MANIFEST,dict(registered_utc=now(),source_sha256=source_hash(),
              file_sha256={str(p):digest(p) for p in SOURCES},historical_training_seeds=sorted(past),
              seeds=list(SEEDS),criteria=dict(classes=["MUC","NORM"],threshold=.75,persistence=3,
              minimum_joint_positive=6,planned_pairs=8),cells=cells))
    (EXPERIMENT/"registration.sha256").write_text(f"{digest(MANIFEST)}  manifest.json\n")


def locked_manifest():
    doc=read(MANIFEST)
    if digest(MANIFEST)!=(EXPERIMENT/"registration.sha256").read_text().split()[0]:
        raise ValueError("The registered manifest changed")
    if source_hash()!=doc["source_sha256"] or any(digest(k)!=v for k,v in doc["file_sha256"].items()):
        raise ValueError("The training code, endpoints, design or discovery record changed")
    for cell in doc["cells"]:
        if hash_json(cell["config"])!=cell["config_sha256"]:
            raise ValueError("The registered cell changed")
    return doc


def run(dry=False):
    for cell in locked_manifest()["cells"]:
        print(cell["run_id"],flush=True)
        if not dry:
            summary=train_cell(cell["config"],Path(cell["directory"]))
            print("Finished",summary["steps"],"updates in",round(summary["seconds"],2),"s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","dry-run","run"))
    action=parser.parse_args().action
    if action=="register":
        registration()
    else:
        run(dry=action=="dry-run")

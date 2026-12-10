"""Register, inspect and execute the protocol v2 E1 development matrix."""
import argparse
import json
from itertools import product
from pathlib import Path
import shutil
import sys
import time

from .data import digest
from .train import hash_json, now, save_json, source_hash, train_cell

OUT=Path("results/v2-e1")
EXP=Path("experiments/v2-e1")
DATASETS=("dermamnist","pathmnist")
SEEDS=(11,22,33)
SCENARIOS={"S1":1,"S2":1,"S3":4,"S4":4}


def config(dataset,scenario,seed,batch,*,size=64,device="mps",budget=5000,every=100):
    return dict(protocol="2.0",phase="E1 development",dataset=dataset,scenario=scenario,seed=seed,
                size=size,architecture="cnn-32-64-128-gap",scale=SCENARIOS[scenario],method="AdamW",
                batch=batch,eval_batch=128,budget=budget,every=every,lr=.001,decay=.01,
                device=device,precision="float32",augmentation="none",train_fit=.98,persistence=3)


def register():
    bench=json.loads((OUT/"benchmark.json").read_text())
    path=EXP/"manifest.json"
    if path.exists():
        raise FileExistsError("An E1 registration already exists")
    batch=bench["chosen_batch"]
    core=source_hash()
    cells=[]
    for group,scenarios in (("scarce",("S2","S4")),("full",("S1","S3"))):
        for i,seed in enumerate(SEEDS):
            for ds in DATASETS if i%2==0 else DATASETS[::-1]:
                for sc in scenarios if i%2==0 else scenarios[::-1]:
                    cfg=config(ds,sc,seed,batch)
                    key=hash_json(cfg)
                    name=f"{ds}-{sc}-seed{seed}-{key[:10]}"
                    cells.append(dict(run_id=name,batch_group=group,config_sha256=key,config=cfg,
                                      directory=str(Path("runs/v2-e1")/name)))
    snap=EXP/"source"
    snap.mkdir(parents=True,exist_ok=True)
    for name in ("data.py","train.py","study.py","events.py","benchmark.py"):
        shutil.copyfile(Path("v2")/name,snap/name)
    save_json(path,dict(created=now(),source_sha256=core,protocol_sha256=digest("RESEARCH_PROTOCOL.md"),
                decision_rules_sha256=digest(EXP/"DESIGN.md"),benchmark_sha256=digest(OUT/"benchmark.json"),
                stage="development",seeds=list(SEEDS),cells=cells))
    print("Registered 24 configurations in two conditional batches")


def execute(manifest,group,dry=False):
    doc=json.loads(manifest.read_text())
    if source_hash()!=doc["source_sha256"] or digest(EXP/"DESIGN.md")!=doc["decision_rules_sha256"]:
        raise ValueError("Registered source or decision rules changed")
    for cell in doc["cells"]:
        if group!="all" and cell["batch_group"]!=group:continue
        cfg=cell["config"]
        if hash_json(cfg)!=cell["config_sha256"]:raise ValueError("Config hash differs")
        print(cell["run_id"],cfg["budget"],cfg["every"],flush=True)
        if dry:continue
        if cell["batch_group"]=="full":
            gate=OUT/"scarce-decision.json"
            if not gate.exists() or not json.loads(gate.read_text())["release_full"]:
                raise RuntimeError("The registered rule for opening the full-data batch has not been met")
        r=train_cell(cfg,Path(cell["directory"]))
        print("Completed",cell["run_id"],r["steps"],round(r["seconds"],2),"s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","dry-run","run"))
    p.add_argument("--group",choices=("scarce","full","all"),default="scarce")
    p.add_argument("--manifest",type=Path,default=EXP/"manifest.json")
    args=p.parse_args()
    if args.action=="register":register()
    else:execute(args.manifest,args.group,args.action=="dry-run")

"""Independently replay saved E1 confirmation and terminal checkpoints on CPU."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch

from .data import load_data
from .study import OUT, EXP
from .train import make_network,save_json,trajectory


@torch.inference_mode()
def replay(group,device="cpu"):
    torch.set_num_threads(4)
    root=OUT/group
    with (root/"run-summary.csv").open() as f:
        summary={r["run_id"]:r for r in csv.DictReader(f)}
    manifest=json.loads((EXP/"manifest.json").read_text())
    records=[]
    temperatures=[]
    for cell in manifest["cells"]:
        if cell["batch_group"]!=group:continue
        row=summary[cell["run_id"]]
        if row["status"]!="complete":continue
        cfg=cell["config"]|dict(device=device)
        data,idx,info=load_data(cfg)
        directory=Path(cell["directory"])
        raw={r["step"]:r for r in trajectory(directory)}
        net=make_network(info["classes"],cfg["scale"]).to(device).eval()
        selected={cfg["budget"]}
        selected.update(int(row[f]) for f in ("fit_confirm","target_confirm") if row[f])
        for step in sorted(selected):
            state=torch.load(directory/"checkpoints"/f"{step:06}.pt",map_location="cpu",weights_only=False)
            if state["source_sha256"]!=manifest["source_sha256"] or state["config_sha256"]!=cell["config_sha256"]:
                raise ValueError("Invalid checkpoint lineage")
            net.load_state_dict(state["network"])
            for part in ("probe","control","score"):
                x,y=data[part]
                logits=torch.cat([net(piece).cpu() for piece in x.split(128)])
                pred=logits.argmax(1).numpy()
                labels=y.cpu().numpy()
                k=info["classes"]
                matrix=np.bincount(labels*k+pred,minlength=k*k).reshape(k,k)
                logged=np.array(raw[step][part]["confusion"])
                records.append(dict(run_id=cell["run_id"],step=step,split=part,device=device,n=len(x),
                                    match=bool(np.array_equal(logged,matrix)),l1=int(abs(matrix-logged).sum()),
                                    raw_accuracy_delta=float((matrix.trace()-logged.trace())/len(x)),
                                    balanced_delta=float(np.mean((matrix.diagonal()-logged.diagonal())/matrix.sum(1))),
                                    confusion=matrix.tolist()))
                if part=="score":
                    for temperature in (.5,1.,2.):
                        scaled=logits/temperature
                        same=np.array_equal(pred,scaled.argmax(1).numpy())
                        if not same:raise ValueError("Positive temperature changed classifier decisions")
                        temperatures.append(dict(run_id=cell["run_id"],step=step,temperature=temperature,
                                           loss=torch.nn.functional.cross_entropy(scaled,y.cpu()).item(),
                                           identical_predictions=same))
    save_json(root/f"checkpoint-replay-{device}.json",records)
    save_json(root/f"temperature-checks-{device}.json",temperatures)
    print(sum(r["match"] for r in records),"/",len(records),"exact split/checkpoint matrices on",device)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group",default="scarce",choices=("scarce","full"))
    p.add_argument("--device",default="cpu",choices=("cpu","mps"))
    a=p.parse_args();replay(a.group,a.device)

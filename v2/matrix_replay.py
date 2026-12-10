"""Reconstruct fresh-seed target and terminal scoring predictions on both backends."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .matrix_data import transfer_data
from .matrix_train import EXP,OUT,ROOT,network,read
from .matrix_selection import events
from .train import evaluate,save_json,trajectory


@torch.inference_mode()
def replay(device):
    cells=read(EXP/"transfer.json")["spec"]["payload"]["cells"]
    gain=read(EXP/"selection-decision.json")["spec"]["payload"]["transfer_controller_gain"]
    chosen=[c for c in cells if c["seed"]==101 and c["method"] in ("default","fixed",f"daar{gain}")]
    results=[]
    cached=None
    done=set()
    torch.set_num_threads(4)
    for cell in chosen:
        if cell["id"] in done:
            continue
        done.add(cell["id"])
        p=ROOT/cell["id"]
        cfg=cell["config"]|dict(device=device)
        if cached!=cell["setting"]:
            if cfg["dataset"]=="octmnist":
                from .matrix_oct import oct_data
                raw,_,info=oct_data(cfg)
            else:
                raw,_,info=transfer_data(cfg)
            data=raw["score"]
            del raw
            cached=cell["setting"]
        tg=cell["targets"]
        event=events(cell["id"],tg["balanced"]["value"],tg["accuracy"]["value"],tg["balanced"]["informative"])
        steps={cfg["budget"]}
        if event["confirm"] is not None:
            steps.add(event["confirm"])
        original={r["step"]:r["score"] for r in trajectory(p)}
        net=network(cfg["arch"],data[0].shape[1],info["classes"],cfg["size"],cfg["scale"]).to(device)
        for step in sorted(steps):
            state=torch.load(p/"checkpoints"/f"{step:06}.pt",weights_only=False,map_location="cpu")
            net.load_state_dict(state["network"])
            del state
            m=evaluate(net,data,cfg["eval_batch"])
            difference=np.asarray(m["confusion"])-np.asarray(original[step]["confusion"])
            results.append(dict(id=cell["id"],setting=cell["setting"],method=cell["method"],seed=101,step=step,
                         samples=len(data[1]),l1=int(abs(difference).sum()),matrix_exact=bool((difference==0).all()),
                         delta_balanced=m["balanced"]-original[step]["balanced"],confusion=m["confusion"]))
    save_json(OUT/f"fresh-replay-{device}.json",results)
    print(device,sum(r["matrix_exact"] for r in results),"/",len(results),"exact scoring matrices",flush=True)
    if device=="mps" and any(not r["matrix_exact"] for r in results):
        raise ValueError("Native scoring replay differs from a recorded checkpoint")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("mps","cpu"),required=True)
    replay(p.parse_args().device)

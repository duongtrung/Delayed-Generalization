"""Resumable, update-indexed baseline training and strictly one-way evaluation."""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import time
import traceback
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import load_data, index_digest


def now():
    return datetime.now(timezone.utc).isoformat()


def hash_json(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def source_hash():
    sources = [Path(__file__).with_name(k) for k in ("data.py","train.py","events.py")]
    h = hashlib.sha256()
    for path in sources:
        h.update(path.name.encode()); h.update(path.read_bytes())
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def sync(device):
    if device=="mps":
        torch.mps.synchronize()


def make_network(classes, scale):
    layers = []
    channels = 3
    for width in (32,64,128):
        layers.extend([nn.Conv2d(channels,width,3,padding=1),nn.ReLU(),nn.MaxPool2d(2)])
        channels = width
    layers.extend([nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(channels,classes)])
    net = nn.Sequential(*layers)
    with torch.no_grad():
        for p in net.parameters():
            if p.ndim>=2:
                p.mul_(scale)
    return net


def optimizer(net, cfg):
    groups = [{"params":[p for p in net.parameters() if p.ndim>=2],"weight_decay":cfg["decay"]},
              {"params":[p for p in net.parameters() if p.ndim<2],"weight_decay":0.}]
    return torch.optim.AdamW(groups,lr=cfg["lr"],betas=(.9,.999),eps=1e-8,foreach=False)


class BatchStream:
    """Fixed-size batches from consecutive independently shuffled complete passes."""
    def __init__(self, count, seed):
        self.count=count
        self.generator=torch.Generator().manual_seed(seed)
        self.order=torch.empty(0,dtype=torch.long)
        self.pos=0

    def next(self, size):
        parts=[]
        while size:
            if self.pos==len(self.order):
                self.order=torch.randperm(self.count,generator=self.generator)
                self.pos=0
            take=min(size,len(self.order)-self.pos)
            parts.append(self.order[self.pos:self.pos+take])
            self.pos+=take
            size-=take
        return torch.cat(parts) if len(parts)>1 else parts[0]

    def state(self):
        return dict(generator=self.generator.get_state(),order=self.order,pos=self.pos)

    def restore(self,state):
        self.generator.set_state(state["generator"])
        self.order,self.pos=state["order"],state["pos"]


def train_interval(net,opt,stream,data,cfg,steps):
    net.train()
    x,y=data
    total=torch.zeros((),device=x.device)
    kernel=[(n,p) for n,p in net.named_parameters() if p.ndim>=2]
    for j in range(steps):
        ids=stream.next(cfg["batch"]).to(x.device)
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(net(x.index_select(0,ids)),y.index_select(0,ids))
        loss.backward()
        if j==steps-1:
            before=[p.detach().clone() for _,p in kernel]
        opt.step()
        total+=loss.detach()
    measured=[]
    with torch.no_grad():
        for old,(_,p) in zip(before,kernel,strict=True):
            delta=p-old
            norm=old.norm().clamp_min(1e-15)
            radial=(delta*old).sum()/norm.square()
            tangent=(delta-radial*old).norm()/norm
            measured.append(torch.stack([p.norm(),p.grad.norm(),delta.norm()/norm,radial,tangent]))
        values=torch.stack(measured).cpu().tolist()
    loss_value=float((total/steps).cpu())
    if not math.isfinite(loss_value) or not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite loss, gradient, weight or update measurement")
    names=("weight_l2","gradient_l2","relative_update","relative_radial","relative_tangential")
    return loss_value,{key:dict(zip(names,v)) for (key,_),v in zip(kernel,values,strict=True)}


@torch.inference_mode()
def evaluate(net,data,batch):
    net.eval()
    x,y=data
    logits=torch.cat([net(piece) for piece in x.split(batch)]).cpu()
    y=y.cpu()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite evaluation logits")
    n,k=logits.shape
    pred=logits.argmax(dim=1)
    conf=(y*k+pred).bincount(minlength=k*k).reshape(k,k)
    support=conf.sum(1)
    recall=conf.diag().double()/support
    logp=logits.log_softmax(1)
    masked=logits.clone()
    masked.scatter_(1,y[:,None],float("-inf"))
    margin=logits.gather(1,y[:,None]).flatten()-masked.amax(1)
    return dict(n=n,accuracy=conf.diag().sum().item()/n,balanced=recall.mean().item(),
                loss=F.cross_entropy(logits,y).item(),confusion=conf.tolist(),recall=recall.tolist(),
                entropy=-(logp.exp()*logp).sum(1).mean().item(),
                centered_logit_rms=(logits-logits.mean(dim=1,keepdim=True)).square().mean().sqrt().item(),
                mean_margin_by_class=[margin[y==i].mean().item() if support[i] else None for i in range(k)])


def trajectory(directory):
    return [json.loads(p.read_text()) for p in sorted((directory/"observations").glob("*.json"))]


def seed_all(seed,device):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True,warn_only=True)
    if device=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("The registered Metal device is unavailable")
    random.seed(seed+50000)
    np.random.seed(seed+60000)
    torch.manual_seed(seed)
    if device=="mps":
        torch.mps.manual_seed(seed+40000)


def train_cell(cfg,directory,*,fixture=None,stop_at=None):
    """Persist checkpoint first, then its committed observation. Restart from the last committed pair."""
    directory=Path(directory)
    directory.mkdir(exist_ok=True,parents=True)
    fingerprint=source_hash()
    config_hash=hash_json(cfg)
    config_path=directory/"config.json"
    if config_path.exists() and json.loads(config_path.read_text())!=cfg:
        raise ValueError(f"Configuration conflict in {directory}")
    if not config_path.exists():
        save_json(config_path,cfg)
    path=directory/"runtime.json"
    if path.exists() and json.loads(path.read_text())["source_sha256"]!=fingerprint:
        raise ValueError("Restore the run's source before resuming")
    summary=directory/"summary.json"
    if summary.exists() and json.loads(summary.read_text())["status"]=="complete":
        return json.loads(summary.read_text())
    lock=(directory/"active.lock").open("a+")
    import fcntl
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError(f"Another worker owns {directory}")
    started=now()
    attempt_start=time.perf_counter()
    step=0
    try:
        seed_all(cfg["seed"],cfg["device"])
        data,indices,info=fixture if fixture is not None else load_data(cfg)
        staged=directory/"indices.npz"
        if staged.exists():
            with np.load(staged,allow_pickle=False) as stored:
                if set(stored.files)!=set(indices) or any(not np.array_equal(stored[k],v) for k,v in indices.items()):
                    raise ValueError("Different split on resume")
        else:
            np.savez_compressed(staged,**indices)
        net=make_network(info["classes"],cfg["scale"]).to(cfg["device"])
        opt=optimizer(net,cfg)
        stream=BatchStream(len(data["train"][1]),cfg["seed"]+20000)
        if not path.exists():
            save_json(path,dict(created=started,source_sha256=fingerprint,config_sha256=config_hash,
                      torch=str(torch.__version__),platform=platform.platform(),device=cfg["device"],
                      parameters=sum(p.numel() for p in net.parameters()),split=info,
                      rng_offsets=dict(initialization=0,subset=10000,sampler=20000,probe=30000,mps=40000),
                      input_layout="contiguous NCHW FP32",controller="none; scoring is one-way"))
        rows=trajectory(directory)
        times={k:0. for k in ("train","probe","control","score","checkpoint")}
        elapsed=0.
        first_step=0
        if rows:
            step=rows[-1]["step"]
            state=torch.load(directory/"checkpoints"/f"{step:06}.pt",map_location="cpu",weights_only=False)
            if state["config_sha256"]!=config_hash or state["source_sha256"]!=fingerprint:
                raise ValueError("Checkpoint lineage conflict")
            net.load_state_dict(state["network"])
            opt.load_state_dict(state["optimizer"])
            stream.restore(state["sampler"])
            torch.set_rng_state(state["torch_rng"])
            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
            if cfg["device"]=="mps":
                torch.mps.set_rng_state(state["mps_rng"])
            times=rows[-1]["times"].copy()
            elapsed=rows[-1]["wall_after_checkpoint"]
            first_step=step+cfg["every"]
        (directory/"checkpoints").mkdir(exist_ok=True)
        sync(cfg["device"])
        setup=time.perf_counter()-attempt_start
        clock=time.perf_counter()
        for step in range(first_step,cfg["budget"]+1,cfg["every"]):
            loss,changes=None,{}
            if step:
                section=time.perf_counter()
                loss,changes=train_interval(net,opt,stream,data["train"],cfg,cfg["every"])
                sync(cfg["device"])
                times["train"]+=time.perf_counter()-section
            measured={}
            for part in ("probe","control","score"):
                section=time.perf_counter()
                measured[part]=evaluate(net,data[part],cfg["eval_batch"])
                sync(cfg["device"])
                times[part]+=time.perf_counter()-section
            weights={n:p.detach().norm().item() for n,p in net.named_parameters() if p.ndim>=2}
            row=dict(step=step,seconds=elapsed+time.perf_counter()-clock,presentations=step*cfg["batch"],
                     passes=step*cfg["batch"]/len(data["train"][1]),interval_training_loss=loss,**measured,
                     weight_norm=math.sqrt(sum(v*v for v in weights.values())),layer_weight_norms=weights,
                     last_update=changes,lr=cfg["lr"],weight_decay=cfg["decay"],controller="none")
            tick=time.perf_counter()
            state=dict(step=step,network=net.state_dict(),optimizer=opt.state_dict(),sampler=stream.state(),
                       config_sha256=config_hash,source_sha256=fingerprint,torch_rng=torch.get_rng_state(),
                       mps_rng=torch.mps.get_rng_state() if cfg["device"]=="mps" else None,
                       python_rng=random.getstate(),numpy_rng=np.random.get_state(),controller=None)
            cp=directory/"checkpoints"/f"{step:06}.pt"
            tmp=cp.with_suffix(".tmp")
            torch.save(state,tmp)
            tmp.replace(cp)
            times["checkpoint"]+=time.perf_counter()-tick
            row.update(times=times.copy(),wall_after_checkpoint=elapsed+time.perf_counter()-clock)
            save_json(directory/"observations"/f"{step:06}.json",row)
            rows.append(row)
            if stop_at==step and step<cfg["budget"]:
                return
        if [r["step"] for r in rows]!=list(range(0,cfg["budget"]+1,cfg["every"])):
            raise ValueError("Incomplete checkpoint grid")
        result=dict(status="complete",steps=rows[-1]["step"],presentations=rows[-1]["presentations"],
                    seconds=rows[-1]["wall_after_checkpoint"],times=times,ended=now(),last_setup_seconds=setup,
                    checkpoints=len(rows),final_balanced=rows[-1]["score"]["balanced"],
                    final_accuracy=rows[-1]["score"]["accuracy"],final_train=rows[-1]["probe"]["accuracy"])
        save_json(summary,result)
        return result
    except BaseException:
        fail=dict(status="failed",started=started,ended=now(),last_attempted_step=step,
                  attempt_seconds=time.perf_counter()-attempt_start,error=traceback.format_exc())
        save_json(summary,fail)
        with (directory/"failures.jsonl").open("a") as out:
            out.write(json.dumps(fail)+"\n")
        raise
    finally:
        lock.close()

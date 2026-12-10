"""Reproducible whole-policy training on native MPS with external scoring."""
import fcntl
import json
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np
import psutil
import torch
from torch import nn

from .class_branches import restore, stored_state
from .data import digest, index_digest
from .matrix_data import transfer_data
from .matrix_policy import OptimizerHook, decide, new_state
from .train import BatchStream,evaluate,hash_json,make_network,now,optimizer,save_json,seed_all,source_hash,sync,train_interval,trajectory

ROOT=Path("runs/coverage-matrix")
OUT=Path("results/coverage-matrix")
EXP=Path("experiments/coverage-matrix")


def code_hash():
    return hash_json([source_hash()]+[digest(Path("v2")/n) for n in
                     ("matrix_data.py","matrix_policy.py","matrix_train.py","class_branches.py")])


def network(arch,channels,classes,size,scale):
    if arch=="cnn" and channels==3:
        return make_network(classes,scale)
    if arch=="cnn":
        layers=[]
        for width in (32,64,128):
            layers.extend((nn.Conv2d(channels,width,3,padding=1),nn.ReLU(),nn.MaxPool2d(2)))
            channels=width
        net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(channels,classes))
    elif arch=="mlp":
        net=nn.Sequential(nn.Flatten(),nn.Linear(channels*size*size,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,classes))
    elif arch=="resnet18":
        from torchvision.models import resnet18
        net=resnet18(weights=None,num_classes=classes)
        net.conv1=nn.Conv2d(channels,64,3,padding=1,bias=False)
        net.maxpool=nn.Identity()
    else:
        raise ValueError(arch)
    with torch.no_grad():
        for p in net.parameters():
            if p.ndim>=2:
                p.mul_(scale)
    return net


def read(path):
    return json.loads(Path(path).read_text())


def train_job(cfg,folder=None,fixture=None,stop_at=None):
    identity=hash_json(cfg)
    folder=Path(folder) if folder is not None else ROOT/identity[:20]
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"active.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config_path=folder/"config.json"
        if config_path.exists() and read(config_path)!=cfg:
            raise ValueError("Existing job has a different configuration")
        save_json(config_path,cfg)
        fingerprint=code_hash()
        if (folder/"runtime.json").exists() and read(folder/"runtime.json")["source_sha256"]!=fingerprint:
            raise ValueError("Registered training source changed on resume")
        summary=folder/"summary.json"
        if summary.exists() and read(summary)["status"]=="complete":
            return read(summary)
        t0=time.perf_counter()
        step=0
        try:
            device=cfg["device"]
            seed_all(cfg["seed"],device)
            data,indices,info=fixture if fixture is not None else transfer_data(cfg)
            ip=folder/"indices.npz"
            if not ip.exists():
                np.savez_compressed(ip,**indices)
            else:
                with np.load(ip,allow_pickle=False) as old:
                    if set(old.files)!=set(indices) or any(not np.array_equal(old[k],v) for k,v in indices.items()):
                        raise ValueError("Different input order or allocation on resume")
            spec=cfg["policy"]
            net=network(cfg["arch"],data["train"][0].shape[1],info["classes"],cfg["size"],cfg["scale"]).to(device)
            opt=optimizer(net,spec)
            stream=BatchStream(len(data["train"][1]),cfg["seed"]+20000)
            augmentation=torch.Generator().manual_seed(cfg["seed"]+70000)
            if cfg["augmentation"]=="horizontal_flip":
                def flip(mod,inputs):
                    if mod.training:
                        x=inputs[0]
                        mask=(torch.rand(len(x),generator=augmentation)<.5).to(device)
                        return (torch.where(mask[:,None,None,None],x.flip([-1]),x).contiguous(),)
                net.register_forward_pre_hook(flip)
            hook=OptimizerHook(net,opt,spec,cfg["budget"])
            opt.register_step_pre_hook(hook.before_step)
            state=new_state()
            initial=hash_json([digest_tensor(p) for p in net.state_dict().values()])
            if not (folder/"runtime.json").exists():
                save_json(folder/"runtime.json",dict(started=now(),source_sha256=fingerprint,initial_sha256=initial,
                         config_sha256=identity,split=info,torch=str(torch.__version__),parameters=sum(p.numel() for p in net.parameters()),
                         pid=os.getpid(),augmentation_seed=cfg["seed"]+70000,device=device))
            times={k:0. for k in ("train","probe","control","score","controller","checkpoint")}
            rows=trajectory(folder)
            elapsed=0.
            first=0
            cps=folder/"checkpoints"
            cps.mkdir(exist_ok=True)
            if rows:
                prev=rows[-1]
                saved=torch.load(cps/f"{prev['step']:06}.pt",map_location="cpu",weights_only=False)
                if saved["branch_sha256"]!=identity or saved["source_sha256"]!=fingerprint:
                    raise ValueError("Checkpoint lineage conflict")
                restore(saved,net,opt,stream,device)
                hook.restore(saved["filter"],device)
                state=saved["controller"]
                augmentation.set_state(saved["augmentation"])
                elapsed,times=prev["wall_after_checkpoint"],prev["times"].copy()
                first=prev["step"]+cfg["every"]
            sync(device)
            setup=time.perf_counter()-t0
            clock=time.perf_counter()
            for step in range(first,cfg["budget"]+1,cfg["every"]):
                loss,changes=None,{}
                if step:
                    tick=time.perf_counter()
                    loss,changes=train_interval(net,opt,stream,data["train"],cfg,cfg["every"])
                    sync(device)
                    times["train"]+=time.perf_counter()-tick
                measurements={}
                ordinary=cfg.get("monitor")=="ordinary" and step%500!=0
                for part in ("probe","control","score"):
                    if ordinary and part!="score":
                        measurements[part]=None
                        continue
                    tick=time.perf_counter()
                    measurements[part]=evaluate(net,data[part],cfg["eval_batch"])
                    sync(device)
                    times[part]+=time.perf_counter()-tick
                prior_decay=opt.param_groups[0]["weight_decay"]
                tick=time.perf_counter()
                decision=dict(step=step,event="observe",active=False,gain=1.,treated=0,pulses=0)
                if spec["family"] in ("schedule","always","gap","loss","daar"):
                    decision=decide(state,spec,step,measurements["probe"]["accuracy"],measurements["control"],
                                    cfg["target"],cfg["every"])
                    opt.param_groups[0]["weight_decay"]=spec["decay"]*decision["gain"]
                times["controller"]+=time.perf_counter()-tick
                weights={n:p.detach().norm().item() for n,p in net.named_parameters() if p.ndim>=2}
                row=dict(step=step,seconds=elapsed+time.perf_counter()-clock,presentations=step*cfg["batch"],
                         passes=step*cfg["batch"]/len(data["train"][1]),**measurements,interval_training_loss=loss,
                         decision=decision,prior_last_decay=prior_decay,next_decay=opt.param_groups[0]["weight_decay"],
                         lr=opt.param_groups[0]["lr"],nominal=hook.nominal,last_update=changes,
                         weight_norm=math.sqrt(sum(x*x for x in weights.values())),layer_weight_norms=weights)
                tick=time.perf_counter()
                saved=stored_state(step,net,opt,stream,device,identity)
                saved.update(source_sha256=fingerprint,filter=hook.state(),controller=state,augmentation=augmentation.get_state())
                checkpoint=cps/f"{step:06}.pt"
                torch.save(saved,checkpoint.with_suffix(".tmp"))
                checkpoint.with_suffix(".tmp").replace(checkpoint)
                times["checkpoint"]+=time.perf_counter()-tick
                row.update(wall_after_checkpoint=elapsed+time.perf_counter()-clock,times=times.copy())
                save_json(folder/"observations"/f"{step:06}.json",row)
                rows.append(row)
                if step==stop_at and step<cfg["budget"]:
                    return
            if [r["step"] for r in rows]!=list(range(0,cfg["budget"]+1,cfg["every"])):
                raise ValueError("Incomplete trajectory")
            final=rows[-1]
            res=dict(status="complete",steps=final["step"],seconds=final["wall_after_checkpoint"],times=times,
                     last_setup_seconds=setup,ended=now(),presentations=final["presentations"],
                     final_balanced=final["score"]["balanced"],final_accuracy=final["score"]["accuracy"],
                     initial_sha256=initial,split_sha256=hash_json(info["hashes"]),sampler_sha256=sampler_hash(stream),
                     augmentation_sha256=digest_tensor(augmentation.get_state()),rss_bytes=psutil.Process().memory_info().rss,
                     mps_driver_bytes=torch.mps.driver_allocated_memory() if device=="mps" else 0)
            save_json(summary,res)
            return res
        except BaseException:
            fail=dict(status="failed",ended=now(),attempted_step=step,seconds=time.perf_counter()-t0,error=traceback.format_exc())
            with (folder/"failures.jsonl").open("a") as f:
                f.write(json.dumps(fail)+"\n")
            save_json(summary,fail)
            raise


def digest_tensor(tensor):
    import hashlib
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def sampler_hash(stream):
    return hash_json([stream.pos,digest_tensor(stream.order),digest_tensor(stream.generator.get_state())])

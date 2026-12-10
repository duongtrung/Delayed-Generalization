"""Measure serial training, synchronized monitoring and storage on the real device."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import subprocess
from tempfile import TemporaryDirectory

import psutil
import torch
from torch.nn import functional as F

from .data import load_data, COUNTS
from .study import OUT, DATASETS, config
from .train import BatchStream,evaluate,make_network,optimizer,save_json,seed_all,sync,train_interval,now


def gradient_check(data,classes,scale):
    images,targets=(v[:24].cpu() for v in data["train"])
    seed_all(810,"cpu")
    base=make_network(classes,scale).state_dict()
    grads,outputs={},{ }
    for dev in ("cpu","mps"):
        net=make_network(classes,1).to(dev)
        net.load_state_dict(base)
        logits=net(images.to(dev))
        F.cross_entropy(logits,targets.to(dev)).backward()
        grads[dev]={n:p.grad.detach().cpu() for n,p in net.named_parameters()}
        outputs[dev]=logits.detach().cpu()
    errs={n:float((v-grads["mps"][n]).norm()/v.norm().clamp_min(1e-12)) for n,v in grads["cpu"].items()}
    agrees=int((outputs["mps"].argmax(1)==outputs["cpu"].argmax(1)).sum())
    if max(errs.values())>.005 or agrees!=len(images):
        raise RuntimeError(f"Native gradient/layout smoke failed: scale={scale}, errors={errs}, agreement={agrees}")
    return dict(relative_gradient_error=errs, max_logit_error=(outputs["cpu"]-outputs["mps"]).abs().max().item(),
                argmax_agreement=agrees,examples=len(images))


def observation(net,data,cfg):
    times={}
    for part in ("probe","control","score"):
        start=time.perf_counter()
        evaluate(net,data[part],cfg["eval_batch"])
        sync("mps")
        times[part]=time.perf_counter()-start
    return times


def benchmark_cell(ds,size,batch,steps=100):
    cfg=config(ds,"S2",701,batch,size=size)
    seed_all(701,"mps")
    t=time.perf_counter()
    data,indices,info=load_data(cfg)
    sync("mps")
    setup=time.perf_counter()-t
    net=make_network(info["classes"],1).to("mps")
    opt=optimizer(net,cfg)
    stream=BatchStream(len(data["train"][1]),20701)
    train_interval(net,opt,stream,data["train"],cfg,10)
    observation(net,data,cfg)
    sync("mps")
    training=0.
    monitoring=dict(probe=0.,control=0.,score=0.)
    for _ in range(steps//100):
        t=time.perf_counter()
        train_interval(net,opt,stream,data["train"],cfg,100)
        sync("mps")
        training+=time.perf_counter()-t
        for k,v in observation(net,data,cfg).items():monitoring[k]+=v
    with TemporaryDirectory() as temp:
        file=Path(temp)/"timing.pt"
        t=time.perf_counter()
        torch.save(dict(net=net.state_dict(),optimizer=opt.state_dict(),sampler=stream.state(),
                        torch_rng=torch.get_rng_state(),metal_rng=torch.mps.get_rng_state()),file)
        disk_seconds=time.perf_counter()-t
        disk_bytes=file.stat().st_size
    return dict(dataset=ds,size=size,batch=batch,steps=steps,setup_seconds=setup,training_seconds=training,
                samples_per_training_second=steps*batch/training,monitor_seconds=monitoring,
                observed_seconds=training+sum(monitoring.values()),checkpoint_bytes=disk_bytes,
                checkpoint_seconds=disk_seconds,system_available_bytes=psutil.virtual_memory().available,
                process_rss_bytes=psutil.Process().memory_info().rss,mps_driver_bytes=torch.mps.driver_allocated_memory(),
                mps_tensor_bytes=torch.mps.current_allocated_memory(),parameters=sum(p.numel() for p in net.parameters()))


def screen(ds):
    dest=OUT/f"benchmark-{ds}.json"
    if dest.exists():return
    seed_all(701,"mps")
    cfg=config(ds,"S2",701,64)
    data,_,info=load_data(cfg)
    parity={str(s):gradient_check(data,info["classes"],s) for s in (1,4)}
    del data
    rec=[benchmark_cell(ds,size,batch) for size in (28,64) for batch in (64,128)]
    save_json(dest,dict(created=now(),dataset=ds,parity=parity,measurements=rec))
    print("Completed timing screen",ds,flush=True)


def finish():
    measured=OUT/"benchmark.json"
    if measured.is_file():
        existing=json.loads(measured.read_text())
        print("Saved hardware measurement selects batch",existing["chosen_batch"],flush=True)
        return
    screens=[json.loads((OUT/f"benchmark-{ds}.json").read_text()) for ds in DATASETS]
    rates,times=[],[]
    for screen_result in screens:
        a,b=[r for r in screen_result["measurements"] if r["size"]==64]
        rates.append(b["samples_per_training_second"]/a["samples_per_training_second"])
        times.append(b["training_seconds"]/a["training_seconds"])
    selected=128 if min(rates)>=1.25 and max(times)<=1.5 else 64
    checks=[benchmark_cell(ds,64,selected,1000) for ds in DATASETS]
    full={}
    for ds in DATASETS:
        one=next(c for c in checks if c["dataset"]==ds)
        interval_monitor=sum(one["monitor_seconds"].values())/10
        full_monitor=interval_monitor+one["monitor_seconds"]["probe"]/10*(2048/1000-1)
        full[ds]=dict(scarce_per_run=5*one["training_seconds"]+51*(interval_monitor+one["checkpoint_seconds"]),
                      full_per_run_estimate=5*one["training_seconds"]+51*(full_monitor+one["checkpoint_seconds"]))
    machine=subprocess.check_output(["system_profiler","SPHardwareDataType","SPDisplaysDataType"],text=True)
    public=[s.strip() for s in machine.splitlines() if any(k in s for k in ("Model Name:","Model Identifier:","Chip:",
            "Chipset Model:","Total Number of Cores:","Memory:","Metal Support:"))]
    packages={}
    for p in ("torch","torchvision","numpy","scikit-learn","matplotlib","psutil","medmnist"):
        try:packages[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:packages[p]=None
    result=dict(created=now(),machine=public,platform=platform.platform(),python=sys.version,interpreter=sys.executable,
                packages=packages,memory_bytes=psutil.virtual_memory().total,available_bytes=psutil.virtual_memory().available,
                free_disk_bytes=shutil.disk_usage(".").free,mps_built=torch.backends.mps.is_built(),
                mps_available=torch.backends.mps.is_available(),recommended_mps_bytes=torch.mps.recommended_max_memory(),
                screens=screens,chosen_batch=selected,confirmed_1000_steps=checks,estimated_seconds=full)
    save_json(OUT/"benchmark.json",result)
    print("Chosen batch",selected,"projections in seconds",full,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=(*DATASETS,"finish"))
    a=p.parse_args()
    finish() if a.task=="finish" else screen(a.task)

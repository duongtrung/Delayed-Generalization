"""Transfer-model concurrency calibration and CPU/MPS gradient parity."""
from concurrent.futures import ProcessPoolExecutor
import copy
import multiprocessing
import time

import psutil
import torch
from torch.nn import functional as F

from .matrix_data import transfer_data
from .matrix_train import OUT, network
from .train import BatchStream,evaluate,optimizer,save_json,seed_all,sync,train_interval


def res_worker(task):
    rank,count,barrier=task
    cfg=dict(dataset="pneumoniamnist",size=28,scenario="S2",device="mps",seed=851+rank,
             batch=32,lr=.001,decay=.01)
    seed_all(cfg["seed"],"mps")
    data,_,info=transfer_data(cfg)
    model=network("resnet18",1,info["classes"],28,1).to("mps")
    opt=optimizer(model,cfg)
    stream=BatchStream(1000,20851+rank)
    train_interval(model,opt,stream,data["train"],cfg,5)
    sync("mps")
    barrier.wait(timeout=300)
    start=time.monotonic()
    train_interval(model,opt,stream,data["train"],cfg,30)
    for k in ("probe","control","score"):
        evaluate(model,data[k],128)
    sync("mps")
    return dict(start=start,end=time.monotonic(),driver=torch.mps.driver_allocated_memory(),
                available=psutil.virtual_memory().available)


def parity():
    rows=[]
    for arch,c,k,s in (("cnn",1,4,64),("resnet18",1,2,28),("mlp",3,9,28)):
        seed_all(839,"mps")
        model=network(arch,c,k,s,1).eval()
        gpu=copy.deepcopy(model).to("mps").eval()
        x=torch.randn(8,c,s,s).contiguous()
        y=torch.arange(8)%k
        out=model(x); metal=gpu(x.to("mps"))
        F.cross_entropy(out,y).backward()
        F.cross_entropy(metal,y.to("mps")).backward()
        errors={n:float((p.grad-q.grad.cpu()).norm()/p.grad.norm().clamp_min(1e-8))
                for (n,p),q in zip(model.named_parameters(),gpu.parameters(),strict=True)}
        if max(errors.values())>.03 or not torch.equal(out.argmax(1),metal.cpu().argmax(1)):
            raise ValueError(f"{arch} layout discrepancy: {errors}")
        rows.append(dict(arch=arch,gradient_errors=errors,logit_max_error=(out-metal.cpu()).abs().max().item()))
    return rows


def main():
    result=dict(parity=parity(),trials=[])
    ctx=multiprocessing.get_context("spawn")
    for n in (1,2,4,8):
        if n>1 and result["trials"][-1]["min_available"]<40*2**30:
            break
        with ctx.Manager() as manager, ProcessPoolExecutor(n,mp_context=ctx) as pool:
            barrier=manager.Barrier(n)
            samples=list(pool.map(res_worker,[(i,n,barrier) for i in range(n)]))
        sec=max(x["end"] for x in samples)-min(x["start"] for x in samples)
        row=dict(workers=n,rate=30*n/sec,min_available=min(x["available"] for x in samples),samples=samples)
        result["trials"].append(row)
        print("ResNet-18",n,round(row["rate"],2),"updates/s",flush=True)
    best=max(r["rate"] for r in result["trials"])
    result["workers"]=min(r["workers"] for r in result["trials"] if r["rate"]>=.95*best)
    save_json(OUT/"resnet-hardware.json",result)


if __name__=="__main__":
    main()

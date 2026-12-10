"""Train-only inputs and provenance for the expanded validation comparisons."""
import csv
import pickle
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
import torch

from .data import digest, extract, index_digest, load_data

INFO = {"octmnist": (97477,10832,4), "pneumoniamnist": (4708,524,2), "cifar10": (45000,5000,10)}
METADATA = {"octmnist":"2f13734ad8e79d8a43ac513a0e97462429c0bd81ed60de4c3ceb17dc62bb17d0",
            "pneumoniamnist":"e9c154017bcb8a84645d1e01eb077a6ebb2c6b1f44c16fe2bc43b9ef41c4a64b"}
CIFAR_MD5 = ("c99cafc152244af753f735de768cd75f","d4bba439e000b95fd0a9bffe97cbabec",
             "54ebc095f3ab1f0389bbae665268c751","634d18415352ddfa80567beed471001a","482c414d41f54cd18b22e5b47cb7c3cb")


def cifar_train():
    images, labels = [], []
    for i, expected in enumerate(CIFAR_MD5,1):
        path = Path("data/cifar-10-batches-py") / f"data_batch_{i}"
        if digest(path,"md5") != expected:
            raise ValueError(f"Official training batch checksum differs: {path}")
        with path.open("rb") as f:
            obj = pickle.load(f,encoding="bytes")
        images.append(obj[b"data"].reshape(-1,3,32,32).transpose(0,2,3,1))
        labels.extend(obj[b"labels"])
    x,y = np.concatenate(images), np.asarray(labels)
    tr,va = train_test_split(np.arange(len(y)),train_size=45000,stratify=y,random_state=2027)
    return x[tr],y[tr],x[va],y[va],tr,va


def patient_groups(name,ys):
    path = Path("data") / (name+"_split_info.csv")
    if digest(path) != METADATA[name]:
        raise ValueError("Source index checksum differs")
    dx = ({"CNV":0,"DME":1,"DRUSEN":2,"NORMAL":3} if name=="octmnist"
          else {"NORMAL":0,"BACTERIA":1,"VIRUS":1})
    groups = {k:np.full(len(y),-1,dtype=np.int64) for k,y in ys.items()}
    with path.open() as f:
        for r in csv.DictReader(f):
            part = r["split"]
            if part in groups:
                i = int(r["index"])
                diagnosis,patient,_ = r["image_id"].split("-")
                if dx[diagnosis] != ys[part][i] or groups[part][i] != -1:
                    raise ValueError("Source-index/label mismatch")
                groups[part][i] = int(patient)
    if any((v < 0).any() for v in groups.values()):
        raise ValueError("Incomplete source index")
    return groups["train"],groups["val"]


def transfer_data(cfg):
    name,size,device = cfg["dataset"],cfg["size"],cfg["device"]
    if name in ("pathmnist","dermamnist"):
        return load_data(cfg)
    if name=="cifar10":
        x,y,v,vy,tg,vg = cifar_train()
        control,score = train_test_split(np.arange(len(vy)),train_size=2500,stratify=vy,random_state=2027)
    else:
        arrays = extract(name,size)
        x,v = (arrays[s+"_images"][...,None] for s in ("train","val"))
        y,vy = (arrays[s+"_labels"].reshape(-1).astype(np.int64) for s in ("train","val"))
        tg,vg = patient_groups(name,{"train":y,"val":vy})
        splitter = StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=2027)
        control,score = next(splitter.split(np.zeros(len(vy)),vy,vg))
    nt,nv,k = INFO[name]
    if (len(y),len(vy))!=(nt,nv) or x.shape[1:3]!=(size,size) or v.shape[1:]!=x.shape[1:] or x.dtype!=np.uint8:
        raise ValueError("Incompatible official data")
    train = np.arange(nt)
    if cfg["scenario"] in ("S2","S4"):
        train,_ = train_test_split(train,train_size=1000,stratify=y,random_state=cfg["seed"]+10000)
        train.sort()
    probe=train
    if len(train)>2048:
        probe,_=train_test_split(train,train_size=2048,stratify=y[train],random_state=cfg["seed"]+30000)
        probe.sort()
    ids=dict(train=train,probe=probe,control=np.sort(control),score=np.sort(score))
    if np.intersect1d(vg[control],vg[score]).size:
        raise ValueError("Shared validation group")
    sums=np.zeros(x.shape[-1]); squares=sums.copy()
    for start in range(0,len(train),512):
        block=x[train[start:start+512]].astype(np.float64)/255
        sums+=block.sum(axis=(0,1,2)); squares+=np.square(block).sum(axis=(0,1,2))
    pixels=len(train)*size*size
    mean=sums/pixels
    std=np.sqrt(np.maximum(squares/pixels-mean**2,1e-12))
    mu,sd=(torch.tensor(q,dtype=torch.float32,device=device).view(1,-1,1,1) for q in (mean,std))
    data={}; supports={}
    for part,indices in ids.items():
        images,labels=(x,y) if part in ("train","probe") else (v,vy)
        supports[part]=np.bincount(labels[indices],minlength=k).tolist()
        if min(supports[part])==0:
            raise ValueError("Absent monitored class")
        if part=="probe" and np.array_equal(train,probe):
            data[part]=data["train"]
            continue
        buf=torch.empty((len(indices),x.shape[-1],size,size),dtype=torch.float32,device=device)
        for start in range(0,len(indices),512):
            batch=images[indices[start:start+512]]
            t=torch.from_numpy(batch).permute(0,3,1,2).contiguous().to(device,dtype=torch.float32)
            buf[start:start+len(t)]=t.div_(255).sub_(mu).div_(sd)
        data[part]=(buf,torch.from_numpy(labels[indices].copy()).to(device))
    info=dict(classes=k,supports=supports,channel_mean=mean.tolist(),channel_std=std.tolist(),
              hashes={a:index_digest(b) for a,b in ids.items()},group_unit="image" if name=="cifar10" else "source patient",
              shared_control_score_groups=0,shared_train_control_groups=len(np.intersect1d(tg[train],vg[control])),
              shared_train_score_groups=len(np.intersect1d(tg[train],vg[score])))
    if name=="cifar10":
        ids.update(official_train=tg,official_validation=vg)
        info["hashes"].update(official_train=index_digest(tg),official_validation=index_digest(vg))
    return data,ids,info

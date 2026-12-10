"""Published OCT index verification with patient-level diagnosis reconciliation."""
import csv
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold,train_test_split
import torch

from .data import digest,extract,index_digest
from .matrix_data import METADATA
from .matrix_train import EXP


def groups_and_audit(labels):
    source=Path("data/octmnist_split_info.csv")
    if digest(source)!=METADATA["octmnist"]:
        raise ValueError("OCT source index checksum differs")
    diagnosis={"CNV":0,"DME":1,"DRUSEN":2,"NORMAL":3}
    ids={k:np.full(len(v),-1,dtype=np.int64) for k,v in labels.items()}
    dx={k:np.full(len(v),-1,dtype=np.int64) for k,v in labels.items()}
    with source.open() as f:
        for r in csv.DictReader(f):
            part=r["split"]
            if part not in labels:
                continue
            i=int(r["index"])
            name,patient,_=r["image_id"].split("-")
            if ids[part][i]!=-1:
                raise ValueError("Duplicate OCT source ordinal")
            ids[part][i]=int(patient)
            dx[part][i]=diagnosis[name]
    audit={}
    for k,y in labels.items():
        if (ids[k]<0).any():
            raise ValueError("Missing OCT source ordinal")
        _,patient=np.unique(ids[k],return_inverse=True)
        if not np.array_equal(np.bincount(4*patient+y),np.bincount(4*patient+dx[k])):
            raise ValueError("OCT within-patient diagnosis totals disagree")
        diff=np.flatnonzero(dx[k]!=y)
        audit[k]=dict(patients=int(patient.max()+1),discrepant_rows=diff.tolist(),
                      patients_with_discrepancies=len(np.unique(ids[k][diff])),within_patient_histograms_exact=True)
    if len(audit["train"]["discrepant_rows"])!=230 or len(audit["val"]["discrepant_rows"])!=4 or audit["val"]["patients_with_discrepancies"]!=1:
        raise ValueError("OCT amendment no longer describes this release")
    return ids,audit


def adapter_identity():
    return dict(adapter_sha256=digest(__file__),registration_sha256=digest(EXP/"OCT_INPUT.md"),source_index_sha256=METADATA["octmnist"])


def oct_data(cfg):
    arrays=extract("octmnist",cfg["size"])
    labels={k:arrays[k+"_labels"].reshape(-1).astype(np.int64) for k in ("train","val")}
    groups,audit=groups_and_audit(labels)
    train=np.arange(len(labels["train"]))
    if cfg["scenario"] in ("S2","S4"):
        train,_=train_test_split(train,train_size=1000,stratify=labels["train"],random_state=cfg["seed"]+10000)
        train.sort()
    probe=train
    if len(train)>2048:
        probe,_=train_test_split(train,train_size=2048,stratify=labels["train"][train],random_state=cfg["seed"]+30000)
        probe.sort()
    splitter=StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=2027)
    control,score=next(splitter.split(np.zeros(len(labels["val"])),labels["val"],groups["val"]))
    ids=dict(train=train,probe=probe,control=np.sort(control),score=np.sort(score))
    if np.intersect1d(groups["val"][control],groups["val"][score]).size:
        raise ValueError("OCT validation halves share a source patient")
    sums=squares=0.
    for chunk in np.array_split(train,max(1,(len(train)+511)//512)):
        v=arrays["train_images"][chunk].astype(np.float64)/255
        sums+=v.sum();squares+=np.square(v).sum()
    pixels=len(train)*cfg["size"]**2
    mu=sums/pixels;sd=np.sqrt(max(1e-12,squares/pixels-mu**2))
    data={};supports={}
    for split,ix in ids.items():
        src="train" if split in ("train","probe") else "val"
        y=labels[src][ix]
        supports[split]=np.bincount(y,minlength=4).tolist()
        if min(supports[split])==0:
            raise ValueError("Missing OCT class")
        if split=="probe" and np.array_equal(train,probe):
            data[split]=data["train"]
            continue
        buf=torch.empty((len(ix),1,cfg["size"],cfg["size"]),device=cfg["device"],dtype=torch.float32)
        for start in range(0,len(ix),512):
            chunk=arrays[src+"_images"][ix[start:start+512]]
            t=torch.from_numpy(chunk).unsqueeze(1).contiguous().to(cfg["device"],torch.float32)
            buf[start:start+len(t)]=t.div_(255).sub_(float(mu)).div_(float(sd))
        data[split]=buf,torch.from_numpy(y.copy()).to(cfg["device"])
    info=dict(classes=4,channel_mean=[mu],channel_std=[sd],hashes={k:index_digest(v) for k,v in ids.items()},
              supports=supports,group_unit="published source patient",shared_control_score_groups=0,
              shared_train_control_groups=len(np.intersect1d(groups["train"][train],groups["val"][control])),
              shared_train_score_groups=len(np.intersect1d(groups["train"][train],groups["val"][score])),
              source_label_reconciliation=audit,**adapter_identity())
    return data,ids,info

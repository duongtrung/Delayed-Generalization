"""Verified training and development partitions for the two E1 image tasks."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from sklearn.model_selection import train_test_split
import torch

COUNTS = {"pathmnist": (89996,10004,9), "dermamnist": (7007,1003,7)}
SOURCE_CLASSES = {"pathmnist": ("ADI","BACK","DEB","LYM","MUC","MUS","NORM","STR","TUM"),
                  "dermamnist": ("akiec","bcc","bkl","df","mel","nv","vasc")}
SPLIT_SEED = 2027


def digest(path, algorithm="sha256"):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def index_digest(indices):
    return hashlib.sha256(np.asarray(indices,dtype="<i8").tobytes()).hexdigest()


def extract(dataset, size=64):
    """Stream only the four permitted arrays and memory-map them for later runs."""
    name = dataset + ("_64" if size == 64 else "") + ".npz"
    source = Path("data")/name
    expected = json.loads(Path("archives.json").read_text())[name]["md5"]
    root = Path("data/v2-cache")/source.stem
    root.mkdir(exist_ok=True,parents=True)
    identity = root/"release.json"
    members = [s+"_"+v for s in ("train","val") for v in ("images","labels")]
    if not identity.exists() or not all((root/(m+".npy")).exists() for m in members):
        if digest(source,"md5") != expected:
            raise ValueError(f"Official archive checksum mismatch in {source}")
        with zipfile.ZipFile(source) as z:
            hashes = {}
            for m in members:
                p = root/(m+".npy")
                tmp = p.with_suffix(".partial")
                with z.open(p.name) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src,out,1<<20)
                tmp.replace(p)
                hashes[p.name] = digest(p)
        identity.write_text(json.dumps(dict(archive_md5=expected,arrays_sha256=hashes),indent=2))
    if json.loads(identity.read_text())["archive_md5"] != expected:
        raise ValueError("Cache identity differs from official release")
    return {m:np.load(root/(m+".npy"),mmap_mode="r",allow_pickle=False) for m in members}


def source_groups(dataset, train_y, val_y):
    maps = {"train":{}, "val":{}}
    with (Path("data")/(dataset+"_split_info.csv")).open() as f:
        for row in csv.DictReader(f):
            if row["split"] in maps:
                slot = maps[row["split"]]
                idx = int(row["index"])
                if idx in slot:
                    raise ValueError("Duplicate official index")
                slot[idx] = row["image_id"]
    cases = {}
    if dataset == "dermamnist":
        mapping = Path("data/DermaMNIST-C.csv")
        if digest(mapping,"md5") != "1c54bc9f483e97a9d7dbbde076a45900":
            raise ValueError("Lesion mapping checksum mismatch")
        with mapping.open() as f:
            cases = {r["image_id"]:(r["lesion_id"],r["dx"]) for r in csv.DictReader(f)}
    groups = []
    for split,y in (("train",train_y),("val",val_y)):
        if len(maps[split])!=len(y):
            raise ValueError("Source and archive lengths differ")
        ids = [maps[split][i] for i in range(len(y))]
        if len(set(ids))!=len(ids):
            raise ValueError("Duplicate image IDs within partition")
        group, diagnosis = zip(*(cases[n] if cases else (n,n.split("-")[0]) for n in ids))
        if not np.array_equal(np.asarray(SOURCE_CLASSES[dataset])[y],diagnosis):
            raise ValueError("Archive labels disagree with official index mapping")
        groups.append(np.asarray(group))
    return groups


def partition_indices(dataset, y, val_y, train_groups, val_groups, seed, scenario):
    """Stratify validation by class and assign whole lesions to one half."""
    all_train = np.arange(len(y))
    rng = np.random.default_rng(SPLIT_SEED)
    parts = [[],[]]
    for label in np.unique(val_y):
        selected = np.flatnonzero(val_y == label)
        groups, inverse, counts = np.unique(val_groups[selected],return_inverse=True,return_counts=True)
        if dataset == "dermamnist" and any(np.unique(val_y[val_groups==g]).size != 1 for g in groups):
            raise ValueError("Mixed diagnosis within a validation lesion")
        order = rng.permutation(len(groups))
        order = order[np.argsort(-counts[order],kind="stable")]
        arm = np.empty(len(groups),dtype=int)
        loads = [0,0]
        for group in order:
            side = int(rng.integers(2)) if loads[0]==loads[1] else int(loads[0]>loads[1])
            arm[group] = side
            loads[side] += int(counts[group])
        for side in (0,1):
            parts[side].extend(selected[arm[inverse]==side].tolist())
    control,score = map(lambda ix:np.sort(np.asarray(ix,dtype=np.int64)),parts)
    if set(val_groups[control]) & set(val_groups[score]) or len(np.union1d(control,score))!=len(val_y):
        raise ValueError("Invalid group-separated validation halves")
    train = all_train
    if scenario in ("S2","S4"):
        train,_ = train_test_split(all_train,train_size=1000,stratify=y,random_state=seed+10000)
    train = np.sort(train)
    probe = train
    if len(train)>2048:
        probe,_ = train_test_split(train,train_size=2048,stratify=y[train],random_state=seed+30000)
        probe = np.sort(probe)
    index = dict(train=train,probe=probe,control=control,score=score)
    supports = {k:np.bincount((val_y if k in ("control","score") else y)[v],minlength=COUNTS[dataset][2]).tolist()
                for k,v in index.items()}
    if not all(min(counts)>0 for counts in supports.values()):
        raise ValueError("Class missing from training or monitoring")
    info = dict(hashes={k:index_digest(v) for k,v in index.items()},supports=supports,
                groups={k:len(np.unique((val_groups if k in ("control","score") else train_groups)[v])) for k,v in index.items()},
                shared_control_score_groups=0,
                shared_train_control_groups=len(np.intersect1d(train_groups[train],val_groups[control])),
                shared_train_score_groups=len(np.intersect1d(train_groups[train],val_groups[score])),
                group_unit="lesion" if dataset=="dermamnist" else "image (patient/slide ID unavailable)")
    return index,info


def load_data(cfg):
    name,size,device = cfg["dataset"],cfg["size"],cfg["device"]
    arrays = extract(name,size)
    y,vy = [arrays[k+"_labels"].reshape(-1).astype(np.int64) for k in ("train","val")]
    nt,nv,classes = COUNTS[name]
    if (len(y),len(vy))!=(nt,nv):
        raise ValueError("Unexpected archive lengths")
    for p,n in (("train",nt),("val",nv)):
        im = arrays[p+"_images"]
        if im.shape != (n,size,size,3) or im.dtype != np.uint8:
            raise ValueError("Invalid native image layout")
    tr_groups,va_groups = source_groups(name,y,vy)
    idx,info = partition_indices(name,y,vy,tr_groups,va_groups,cfg["seed"],cfg["scenario"])
    # Bounded chunks also support the full-data timing/control configurations.
    sums = np.zeros(3,dtype=np.float64)
    squares = sums.copy()
    for part in np.array_split(idx["train"],max(1,(len(idx["train"])+1023)//1024)):
        pix = arrays["train_images"][part].astype(np.float64)/255.
        sums += pix.sum(axis=(0,1,2))
        squares += np.square(pix).sum(axis=(0,1,2))
    pixels = len(idx["train"])*size*size
    mu = sums/pixels
    std = np.sqrt(np.maximum(squares/pixels-mu**2,1e-12))
    mean_t = torch.tensor(mu,dtype=torch.float32,device=device).view(1,3,1,1)
    std_t = torch.tensor(std,dtype=torch.float32,device=device).view(1,3,1,1)
    def cache(split, ids, labels):
        buf = torch.empty((len(ids),3,size,size),dtype=torch.float32,device=device)
        for start in range(0,len(ids),512):
            sel = ids[start:start+512]
            x = torch.from_numpy(arrays[split+"_images"][sel]).permute(0,3,1,2).contiguous()
            buf[start:start+len(sel)] = x.to(device,dtype=torch.float32).div_(255).sub_(mean_t).div_(std_t)
        return buf,torch.from_numpy(labels[ids].copy()).to(device)
    train=cache("train",idx["train"],y)
    probe=train if np.array_equal(idx["train"],idx["probe"]) else cache("train",idx["probe"],y)
    data = {"train":train,"probe":probe,"control":cache("val",idx["control"],vy),"score":cache("val",idx["score"],vy)}
    info.update(channel_mean=mu.tolist(),channel_std=std.tolist(),classes=classes,
                archive_md5=json.loads((Path("data/v2-cache")/(name+("_64" if size==64 else ""))/"release.json").read_text())["archive_md5"])
    return data,idx,info

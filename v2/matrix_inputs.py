"""Prepare and audit the public train/validation inputs for a fresh checkout."""
import argparse
import csv
import hashlib
import json
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .data import digest,extract
from .matrix_data import CIFAR_MD5,METADATA,cifar_train,patient_groups
from .matrix_train import OUT
from .train import save_json

MAP_IDS={"octmnist":"1gmjU9jXO-TAqnf5LSJlcinSTmTbP1jQS","pneumoniamnist":"1rEWcZGhxmnF_v49JHKXGXjAnaLeUzbwe"}


def fetch(path,url,algorithm,expected):
    if path.exists():
        if digest(path,algorithm)!=expected:
            raise ValueError(f"Existing input has a different checksum: {path}")
        return
    temp=path.with_suffix(path.suffix+".partial")
    with urlopen(url,timeout=120) as source,temp.open("wb") as target:
        shutil.copyfileobj(source,target,1<<20)
    if digest(temp,algorithm)!=expected:
        raise ValueError(f"Downloaded input has a different checksum: {path}")
    temp.replace(path)


def prepare():
    root=Path("data")
    root.mkdir(exist_ok=True)
    for name,obj in json.loads(Path("archives.json").read_text()).items():
        fetch(root/name,obj["url"],"md5",obj["md5"])
    for ds,file_id in MAP_IDS.items():
        fetch(root/(ds+"_split_info.csv"),"https://drive.usercontent.google.com/download?id="+file_id+"&export=download&confirm=t","sha256",METADATA[ds])
    folder=root/"cifar-10-batches-py"
    folder.mkdir(exist_ok=True)
    if not all((folder/f"data_batch_{i}").exists() for i in range(1,6)):
        pack=root/"cifar-10-python.tar.gz"
        fetch(pack,"https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz","md5","c58f30108f718f92721af3b95e74349a")
        with tarfile.open(pack) as archive:
            for i,expected in enumerate(CIFAR_MD5,1):
                dst=folder/f"data_batch_{i}"
                with archive.extractfile(folder.name+"/"+dst.name) as src,dst.with_suffix(".partial").open("wb") as out:
                    shutil.copyfileobj(src,out)
                if digest(dst.with_suffix(".partial"),"md5")!=expected:
                    raise ValueError(f"Incorrect official training member {dst}")
                dst.with_suffix(".partial").replace(dst)


def audit():
    records={}
    for name in ("pathmnist","dermamnist","octmnist","pneumoniamnist"):
        labels=None
        by_size={}
        for size in (28,64):
            ds=extract(name,size)
            path=Path("data/v2-cache")/(name if size==28 else name+"_64")
            ident=json.loads((path/"release.json").read_text())
            assert digest(Path("data")/(path.name+".npz"),"md5")==ident["archive_md5"]
            assert all(digest(path/n)==v for n,v in ident["arrays_sha256"].items())
            cur={k:ds[k+"_labels"].reshape(-1) for k in ("train","val")}
            if labels is not None:
                assert all(np.array_equal(labels[k],v) for k,v in cur.items())
            labels=cur
            by_size[str(size)]=ident
        rec=dict(releases=by_size,training_validation_labels_agree_across_resolutions=True,
                 counts={k:np.bincount(v).tolist() for k,v in labels.items()})
        if name in MAP_IDS:
            if name=="octmnist":
                from .matrix_oct import groups_and_audit,adapter_identity
                grouped,verification=groups_and_audit(labels)
                tg,vg=grouped["train"],grouped["val"]
                rec.update(source_label_reconciliation=verification,**adapter_identity())
            else:
                tg,vg=patient_groups(name,labels)
            rec.update(source_index_sha256=METADATA[name],source_index_url="https://drive.google.com/open?id="+MAP_IDS[name],
                       train_patients=len(np.unique(tg)),validation_patients=len(np.unique(vg)),
                       shared_official_train_validation_patients=len(np.intersect1d(tg,vg)))
        records[name]=rec
    _,y,_,vy,tg,vg=cifar_train()
    assert len(np.intersect1d(tg,vg))==0 and len(np.union1d(tg,vg))==50000
    records["cifar10"]=dict(official_train_file_md5=CIFAR_MD5,training_counts=np.bincount(y).tolist(),
                               validation_counts=np.bincount(vy).tolist(),split_seed=2027,training_images=45000,validation_images=5000)
    save_json(OUT/"input-audit.json",records)
    print("Verified four medical releases at both native resolutions and five official CIFAR training files.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch-missing",action="store_true")
    if p.parse_args().fetch_missing:
        prepare()
    audit()

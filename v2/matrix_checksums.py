"""Fingerprint the original expanded run records and all resumable checkpoints."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import digest
from .matrix_train import EXP,OUT,ROOT,read
from .train import save_json


def verify():
    stages=("screen","calibration","selection","ablation","transfer","timing")
    dirs={ROOT/c["id"] for st in stages for c in read(EXP/(st+".json"))["spec"]["payload"]["cells"]}
    sources=read(EXP/"development-sources.json")["spec"]["payload"]["sources"]
    dirs.update(Path("runs/coverage-branches")/s["source_id"]/f"x{g}" for s in sources for g in (1,2,5))
    paths=[]
    for d in sorted(dirs):
        assert read(d/"summary.json")["status"]=="complete"
        paths.extend(sorted(p for p in d.iterdir() if p.suffix in (".json",".jsonl",".npz")))
        paths.extend(sorted((d/"observations").glob("*.json")))
        paths.extend(sorted((d/"checkpoints").glob("*.pt")))
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes=list(pool.map(digest,paths))
    content="".join(f"{h}  {p}\n" for h,p in zip(hashes,paths,strict=True))
    target=OUT/"raw-sha256sums.txt"
    if target.exists() and target.read_text()!=content:
        raise ValueError("Archived raw evidence differs from its first completed audit")
    if not target.exists():
        target.write_text(content)
    record=dict(physical_run_directories=len(dirs),raw_files=len(paths),bytes=sum(p.stat().st_size for p in paths),
                index_sha256=digest(target))
    save_json(OUT/"raw-integrity.json",record)
    print(record)


if __name__=="__main__":
    verify()

"""Time concurrent native MPS training workers against an isolated reference."""
import argparse
import multiprocessing as mp
from pathlib import Path
from statistics import median
import time

import psutil
import torch

from .data import load_data
from .study import config
from .train import BatchStream, evaluate, make_network, optimizer, save_json, seed_all, sync, train_interval


ROOT = Path("results/coverage-matrix")
OUTPUT = ROOT / "concurrency.json"


def worker(rank, barrier, out, updates):
    try:
        cfg = config("pathmnist", "S2", 801 + rank, 128)
        seed_all(cfg["seed"], "mps")
        data, _, info = load_data(cfg)
        net = make_network(info["classes"], 1).to("mps")
        opt = optimizer(net, cfg)
        stream = BatchStream(len(data["train"][1]), cfg["seed"] + 20000)
        train_interval(net, opt, stream, data["train"], cfg, 15)
        evaluate(net, data["probe"], 128)
        sync("mps")
        barrier.wait(timeout=240)
        started = time.monotonic()
        train_interval(net, opt, stream, data["train"], cfg, updates)
        for part in ("probe","control","score"):
            evaluate(net, data[part], 128)
        sync("mps")
        ended = time.monotonic()
        out.put(dict(rank=rank, start=started, end=ended, seconds=ended-started,
                     rss_bytes=psutil.Process().memory_info().rss, mps_bytes=torch.mps.driver_allocated_memory(),
                     available_host_bytes=psutil.virtual_memory().available))
    except BaseException:
        import traceback
        out.put({"error": traceback.format_exc()})
        barrier.abort()
        raise


def trial(count, updates):
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(count)
    out = ctx.Queue()
    workers = [ctx.Process(target=worker, args=(i,barrier,out,updates)) for i in range(count)]
    for proc in workers:
        proc.start()
    rows = [out.get(timeout=420) for _ in workers]
    for proc in workers:
        proc.join(30)
    if any("error" in r for r in rows) or any(p.exitcode != 0 for p in workers):
        raise RuntimeError(f"Native parallel benchmark failed: {rows}")
    elapsed = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    return dict(workers=count, updates_per_worker=updates, aggregate_updates_per_second=count*updates/elapsed,
                wall_seconds=elapsed, workers_measured=rows)


def benchmark():
    if OUTPUT.exists():
        raise FileExistsError("A native concurrency result already exists")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Run on native MPS")
    ROOT.mkdir(parents=True, exist_ok=True)
    ram = psutil.virtual_memory()
    result = dict(host_ram_bytes=ram.total, available_at_start_bytes=ram.available,
                  mps_recommended_bytes=torch.mps.recommended_max_memory(), torch=str(torch.__version__), trials=[])
    choices = (1,2,4) if ram.available > 32*2**30 else (1,2)
    for n in (*choices,*reversed(choices)):
        t = trial(n,100)
        result["trials"].append(t)
        print(n, round(t["aggregate_updates_per_second"],2), "aggregate updates/s", flush=True)
    rates = {n:median(t["aggregate_updates_per_second"] for t in result["trials"] if t["workers"] == n) for n in choices}
    if 4 in rates and rates[4] >= 1.10*rates[2] and ram.available > 96*2**30:
        for _ in range(2):
            result["trials"].append(trial(8,100))
        rates[8] = median(t["aggregate_updates_per_second"] for t in result["trials"] if t["workers"]==8)
    # A five-percent equivalence band avoids oversubscribing for timing noise.
    result["median_rates"] = rates
    result["workers"] = min(n for n,v in rates.items() if v>=.95*max(rates.values()))
    save_json(OUTPUT,result)
    print("Selected",result["workers"],"native workers",flush=True)


if __name__ == "__main__":
    benchmark()

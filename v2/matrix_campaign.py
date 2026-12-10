"""Advance the single Mac queue through every registered stage and its audit."""
import subprocess
import sys
import time

from .matrix_train import OUT,read
from .train import now


def command(module,*args):
    print(now(),module,*args,flush=True)
    subprocess.run([sys.executable,"-u","-m",module,*args],check=True)


def main():
    # Development may already have the GPU. Its atomic completion record closes all workers.
    while not (OUT/"development-batch.json").exists():
        time.sleep(20)
    if read(OUT/"development-batch.json")["missing"]:
        command("v2.matrix_queue","development")
    for stage in ("forks","screen","calibration"):
        command("v2.matrix_audit",stage)
    command("v2.replay","--group","full","--device","mps")
    command("v2.matrix_queue","selection")
    command("v2.matrix_audit","selection")
    from .matrix_selection import next_stage
    from .matrix_writeup import write_selection_record
    for s in ("transfer","ablation","timing"):
        next_stage(s)
    write_selection_record()
    for s in ("transfer","ablation","timing"):
        command("v2.matrix_queue",s)
        command("v2.matrix_audit",s)
    print(now(),"All registered queues and audits completed",flush=True)


if __name__=="__main__":
    main()

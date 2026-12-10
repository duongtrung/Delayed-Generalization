"""Verify the completed campaign and regenerate the results paper locally."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from .matrix_train import OUT,read
from .train import now,save_json


def command(module,*args):
    print(now(),module,*args,flush=True)
    subprocess.run([sys.executable,"-u","-m",module,*args],check=True)


def finalize(wait):
    end=OUT/"timing-audit.json"
    while wait and not end.exists():
        time.sleep(20)
    if not end.exists():
        raise ValueError("The isolated timing queue and audit must finish first")
    with (OUT/"finalize.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks=[pool.submit(command,"v2.matrix_replay","--device",device) for device in ("cpu","mps")]
            tasks.append(pool.submit(command,"v2.matrix_statistics"))
            for task in tasks:
                task.result()
        command("v2.matrix_cost")
        command("v2.matrix_metrics")
        command("v2.matrix_decision_check")
        decisions=read(OUT/"controller-replay-screen-selection-ablation-transfer-timing.json")
        if decisions["disagreements"]:
            raise RuntimeError("Independent control reconstruction has disagreements to investigate")
        command("v2.matrix_checksums")
        command("v2.matrix_figures")
        test_log=OUT/"tests-native-final.txt"
        with test_log.open("w") as out:
            subprocess.run([sys.executable,"-m","unittest","discover","-v"],stdout=out,stderr=subprocess.STDOUT,check=True)
        command("v2.matrix_writeup")
        command("manuscript.tables")
        command("manuscript.figures")
        command("manuscript.class_at_target")
        command("manuscript.update_transfer")
        subprocess.run(["tectonic","--untrusted","-o","../output/pdf","ami2027.tex"],cwd="manuscript",check=True)
        report=Path("COVERAGE_REPORT.md")
        from .matrix_writeup import append_once
        rec=read(OUT/"operating-cost.json")
        replay={d:read(OUT/f"fresh-replay-{d}.json") for d in ("cpu","mps")}
        evidence=(f"Reconstructed {decisions['checks']:,} control decisions from integer counts with zero action differences. "
                  f"On the fresh-seed checkpoint sample, CPU reproduced {sum(r['matrix_exact'] for r in replay['cpu'])}/{len(replay['cpu'])} scoring matrices exactly and native Metal reproduced {sum(r['matrix_exact'] for r in replay['mps'])}/{len(replay['mps'])}. "
                  f"The union of experiment queue intervals occupied {rec['queue_union_wall_seconds']/3600:.2f} hours on the Mac Studio. "
                  f"The failure records contain {rec['raw_failed_attempts']} failed whole-policy attempts and {rec['unrecovered_whole_policy_runs']} unrecovered configurations. "
                  "Timing excludes intervals between queues and the separate engineering benchmarks. "
                  "[Operating costs](results/coverage-matrix/operating-cost.json) · [CPU checkpoint replay](results/coverage-matrix/fresh-replay-cpu.json) · [Metal checkpoint replay](results/coverage-matrix/fresh-replay-mps.json) · [Raw hashes](results/coverage-matrix/raw-integrity.json) · [Final native tests](results/coverage-matrix/tests-native-final.txt)")
        append_once(report,"<!-- expanded-independent-verification -->","## Independent verification\n\n"+evidence+
              "\n\n[Fresh-seed attainment by step](results/coverage-matrix/fresh-attainment-steps.pdf) · [Attainment by shared-machine seconds](results/coverage-matrix/fresh-attainment-seconds.pdf) · [Paired effect intervals](results/coverage-matrix/fresh-paired-effects.pdf) · [Secondary metrics](results/coverage-matrix/secondary-metrics.csv) · [Per-class summaries](results/coverage-matrix/class-summary.csv)")
        append_once("MASTERLOG.md","<!-- expanded-independent-verification -->","## "+now()[:16].replace("T"," ")+" UTC — final independent verification\n\n"+evidence)
        save_json(OUT/"verified.json",dict(completed=now(),source_files=read(OUT/"raw-integrity.json"),
                  controller_decisions=decisions["checks"],paper="output/pdf/ami2027.pdf",tests=str(test_log)))
        print(now(),"Full campaign verified and manuscript rendered",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--after-queue",action="store_true")
    finalize(p.parse_args().after_queue)

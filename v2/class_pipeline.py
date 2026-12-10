"""Finish the audited class replication and any released mechanism runs on the native Mac."""
from datetime import datetime
import fcntl
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

from . import class_branches, class_report, class_verify
from .class_study import OUT, read
from .class_writeup import write_report


def log_once(key,title,paragraphs):
    marker=f"<!-- path-class-replication {key} -->"
    with Path("MASTERLOG.md").open("a+") as out:
        fcntl.flock(out,fcntl.LOCK_EX)
        out.seek(0)
        if marker in out.read():return
        stamp=datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d %H:%M %Z")
        out.write("\n"+"\n\n".join([f"## {stamp} — {title}",marker,*paragraphs])+"\n")


def finish():
    result=class_report.analyze()
    class_verify.verify()
    print("Paired replication",result["gate"],"eligible classes",result["eligible_classes"],flush=True)
    findings=[]
    for label,values in result["classes"].items():
        counts=[r["orders"].get("train_first",0) for r in result["by_scale"] if r["class_name"]==label]
        findings.append(f"{label} had positive lags in {counts[0]}/8 standard and {counts[1]}/8 enlarged runs, with {values['joint_positive']}/8 of the same pairs positive at both scales.")
    log_once("baselines","fresh-seed class-replication outcome",[
        f"**Phase 1 {result['gate']}.** "+" ".join(findings)+
        " The preregistered class threshold was six positive pairs. [Decision and intervals](results/path-class-replication/decision.json) · [Event onsets, confirmations and censoring](results/path-class-replication/class-events.csv)",
        f"Completed {result['completed']}/{result['planned']} baseline runs, {result['steps']:,} updates, {result['presentations']:,} presentations and {result['evaluation_points']} evaluations in {result['seconds']/60:.2f} summed active minutes, with {result['failed_attempts']} failed attempts. Verified integer-count milestones, pairing, the fixed validation halves and distinct training subsets. [Raw integrity index](results/path-class-replication/raw-sha256sums.txt) · [Threshold and persistence sensitivities](results/path-class-replication/sensitivity.csv) · [Alarm timing in both cohorts](results/path-class-replication/alarms.csv)"])
    class_report.replay("mps")
    if not all(r["match"] for r in read(OUT/"replay-mps.json")):
        raise RuntimeError("The native checkpoint replay disagrees with the original measurements")
    plan=class_branches.build_plan()
    print("Registered",len(plan["sources"]),"matched discovery sources",flush=True)
    class_branches.execute()
    mechanism=class_branches.analyze()
    dispositions=[]
    for cls,value in mechanism["classes"].items():
        effects=", ".join(f"×{d['multiplier']} {100*d['equal_scale_step_improvement']:+.1f}%" for d in value["doses"])
        dispositions.append(f"{cls} returned {value['gate']}, with equal-scale restricted-step improvements of {effects}.")
    log_once("mechanism","class-level checkpoint intervention decision",[
        f"**Phase 2 {mechanism['gate']}.** "+" ".join(dispositions)+
        (" The class release rule authorized no discovery forks." if not dispositions else "")+
        f" The mechanism batch used {mechanism['sources']} distinct sources, {mechanism['branches']} continuations, {mechanism['steps']:,} updates and {mechanism['seconds']/60:.2f} active minutes. Recorded {mechanism['failed_attempts']} failed attempts. [Mechanism decision](results/path-class-replication/mechanism/decision.json) · [Resolved branch manifest](experiments/path-class-replication/mechanism-manifest.json)"])
    class_report.replay("cpu")
    with (OUT/"tests-native.txt").open("w") as log:
        subprocess.run([sys.executable,"-m","unittest","-v"],stdout=log,stderr=subprocess.STDOUT,check=True)
    write_report()
    print("Completed class follow-up. Full-policy gate",mechanism["gate"],flush=True)


if __name__=="__main__":
    finish()

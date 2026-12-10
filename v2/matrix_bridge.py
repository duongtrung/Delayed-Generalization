"""Verify that the expanded default optimizer reproduces registered E1 training."""
from pathlib import Path

from .class_branches import load_state,matching_state
from .matrix_train import EXP,OUT,ROOT,read
from .train import save_json,trajectory


def verify():
    original=read("experiments/v2-e1/manifest.json")["cells"]
    checks=[]
    cells=read(EXP/"screen.json")["spec"]["payload"]["cells"]
    for cell in (c for c in cells if c["method"]=="default"):
        cfg=cell["config"]
        old=next(c for c in original if all(c["config"][a]==cfg[a] for a in ("dataset","seed","scenario","size")))
        before=Path(old["directory"])
        after=ROOT/cell["id"]
        rows=trajectory(after)
        grid={r["step"]:r for r in trajectory(before)}
        for r in rows:
            step=r["step"]
            cp=f"{step:06}.pt"
            a=load_state(before/"checkpoints"/cp); b=load_state(after/"checkpoints"/cp)
            checks.append(dict(setting=cell["setting"],seed=cell["seed"],step=step,original=old["run_id"],expanded=cell["id"],
                    confusions_exact=all(r[k]["confusion"]==grid[step][k]["confusion"] for k in ("probe","control","score")),
                    parameters_exact=matching_state(a["network"],b["network"]),optimizer_exact=matching_state(a["optimizer"],b["optimizer"]),
                    sampler_exact=matching_state(a["sampler"],b["sampler"])))
    keys=("confusions_exact","parameters_exact","optimizer_exact","sampler_exact")
    result=dict(observations=len(checks),matches={key:sum(r[key] for r in checks) for key in keys},checks=checks)
    if len(checks)!=189:
        raise ValueError("Nine complete paired screen baselines are required")
    save_json(OUT/"default-equivalence.json",result)
    print(result["observations"],result["matches"],flush=True)


if __name__=="__main__":
    verify()

"""Secondary event, quality and common-horizon learning-curve measurements."""
import numpy as np

from .events import milestone
from .matrix_train import EXP,OUT,ROOT,read
from .report import table
from .train import trajectory


def extra_metrics():
    output=[]
    for stage in ("screen","selection","ablation","transfer","timing"):
        cells=read(EXP/(stage+".json"))["spec"]["payload"]["cells"]
        for key in sorted({c["setting"] for c in cells}):
            batch=[c for c in cells if c["setting"]==key]
            runs={c["id"]:None for c in batch}
            for run in runs:
                runs[run]=trajectory(ROOT/run)
            start=max(v[0]["seconds"] for v in runs.values())
            stop=min(v[-1]["seconds"] for v in runs.values())
            assert stop>start
            for c in batch:
                rr=runs[c["id"]];tg=c["targets"]
                b=tg["balanced"]
                raw=milestone(rr,"score","accuracy",tg["accuracy"]["value"])
                strict=milestone(rr,"score","balanced",b["floor"]+.95*(b["reference"]-b["floor"]))
                hours=np.array([r["seconds"] for r in rr])
                steps=np.array([r["step"] for r in rr])
                scores=np.array([r["score"]["balanced"] for r in rr])
                tw=np.r_[start,hours[(hours>start)&(hours<stop)],stop]
                curve_time=np.trapezoid(np.interp(tw,hours,scores),tw)/(stop-start)
                probe=[r for r in rr if r["probe"] is not None]
                fit=milestone(probe,"probe","accuracy",.98)
                low_fit=milestone(probe,"probe","accuracy",.95)
                matrix=np.asarray(rr[-1]["score"]["confusion"])
                macro_f1=np.mean(2*matrix.diagonal()/(matrix.sum(0)+matrix.sum(1)))
                output.append(dict(stage=stage,setting=key,method=c["method"],seed=c["seed"],id=c["id"],
                    raw_target=tg["accuracy"]["value"],raw_target_onset=raw["onset"] if raw else None,
                    raw_target_confirmation=raw["confirm"] if raw else None,raw_target_seconds=raw["confirm_seconds"] if raw else None,
                    sensitivity95_balanced_confirm=strict["confirm"] if strict else None,fit_onset=fit["onset"] if fit else None,
                    fit_confirm=fit["confirm"] if fit else None,fit_confirm_seconds=fit["confirm_seconds"] if fit else None,
                    sensitivity95_fit_confirm=low_fit["confirm"] if low_fit else None,step_curve_area=np.trapezoid(scores,steps)/steps[-1],
                    time_curve_area=curve_time,common_time_start=start,common_time_stop=stop,terminal_macro_f1=macro_f1,
                    terminal_loss=rr[-1]["score"]["loss"],terminal_entropy=rr[-1]["score"]["entropy"],
                    terminal_weight_norm=rr[-1]["weight_norm"]))
            del runs
    table(OUT/"secondary-metrics.csv",output)
    print(len(output),"role-level secondary measurements")


if __name__=="__main__":
    extra_metrics()

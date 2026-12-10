"""Frozen E1 development target calibration, persistent events and phenotype rules."""
import numpy as np


def milestone(rows, split, field, target, persistence=3):
    streak=0
    for i,r in enumerate(rows):
        streak=streak+1 if r[split][field]>=target else 0
        if streak==persistence:
            start=rows[i-persistence+1]
            return dict(onset=start["step"],confirm=r["step"],onset_seconds=start["seconds"],confirm_seconds=r["seconds"])
    return None


def persistent_peak(values, p=3):
    if len(values)<p:
        raise ValueError("Reference too short for a persistent target")
    return max(min(values[i:i+p]) for i in range(len(values)-p+1))


def calibrate(references, classes, majority, fraction=.90):
    target={}
    for metric,floor in (("balanced",1/classes),("accuracy",majority)):
        peaks=[persistent_peak([r["score"][metric] for r in run]) for run in references]
        ref=float(np.median(peaks))
        target[metric]=dict(floor=floor,reference=ref,peaks=peaks,value=floor+fraction*(ref-floor),
                            informative=ref-floor>=.10)
    return target


def characterize(rows, target, fit_threshold=.98, persistence=3):
    fit=milestone(rows,"probe","accuracy",fit_threshold,persistence)
    hit=milestone(rows,"score","balanced",target["balanced"]["value"],persistence)
    raw=milestone(rows,"score","accuracy",target["accuracy"]["value"],persistence)
    horizon=rows[-1]["step"]
    delta=hit["onset"]-fit["onset"] if fit and hit else None
    share=max(0,delta)/hit["onset"] if delta is not None and hit["onset"] else None
    plateau=None
    if fit and hit and delta>0:
        eligible=[r for r in rows if fit["onset"]<=r["step"]<hit["onset"]]
        recovery=min(r["score"]["balanced"] for r in rows if hit["onset"]<=r["step"]<=hit["confirm"])
        for i in range(len(eligible)-5):
            window=eligible[i:i+6]
            values=np.array([r["score"]["balanced"] for r in window])
            drift=float(values[3:].mean()-values[:3].mean())
            gain=float(recovery-values[3:].mean())
            if (min(r["probe"]["accuracy"] for r in window)>=fit_threshold and abs(drift)<=.01
                    and float(np.ptp(values))<=.05 and gain>=.03):
                plateau=dict(start=window[0]["step"],end=window[-1]["step"],drift=drift,recovery_gain=gain)
                break
    if not fit:
        label="fit_unattained"
    elif not hit:
        label="unresolved_after_fit"
    elif not target["balanced"]["informative"]:
        label="target_uninformative"
    elif delta>=5*(rows[1]["step"]-rows[0]["step"]) and share is not None and share>=.25 and plateau:
        label="recoverable_delay"
    else:
        label="target_reached_without_qualifying_delay"
    return dict(phenotype=label,fit=fit,balanced_event=hit,raw_event=raw,signed_onset_delay=delta,
                fraction_time_to_target=share,plateau=plateau,
                observed_steps_after_fit=horizon-fit["onset"] if fit and not hit else None,
                restricted_steps=hit["confirm"] if hit else horizon,
                censored=hit is None,score_curve_area=float(np.trapezoid([r["score"]["balanced"] for r in rows],
                [r["step"] for r in rows])/horizon))

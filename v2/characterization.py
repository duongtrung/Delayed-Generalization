"""Descriptive E1 class milestones, pair verification and diagnostic figures."""
from pathlib import Path

import numpy as np
import torch

from .data import SOURCE_CLASSES


def class_milestones(rows, dataset):
    results = []
    for k, label in enumerate(SOURCE_CLASSES[dataset]):
        events = {}
        for split in ("probe", "score"):
            streak = 0
            for i, record in enumerate(rows):
                counts = record[split]["confusion"][k]
                total = sum(counts)
                streak = streak + 1 if total and 4*counts[k] >= 3*total else 0
                if streak == 3:
                    events[split] = (rows[i-2]["step"], record["step"])
                    break
        fit, score = events.get("probe"), events.get("score")
        delta = score[0] - fit[0] if fit and score else None
        if delta is not None:
            order = "train_first" if delta > 0 else "score_first" if delta < 0 else "same_step"
        else:
            order = "train_only" if fit else "score_only" if score else "neither"
        results.append(dict(class_id=k, class_name=label, recall_threshold=.75,
                            persistence=3, train_onset=fit[0] if fit else None,
                            train_confirm=fit[1] if fit else None, score_onset=score[0] if score else None,
                            score_confirm=score[1] if score else None, signed_onset_delay=delta, outcome=order,
                            train_support=sum(rows[-1]["probe"]["confusion"][k]),
                            score_support=sum(rows[-1]["score"]["confusion"][k]),
                            final_train_recall=rows[-1]["probe"]["recall"][k],
                            final_score_recall=rows[-1]["score"]["recall"][k]))
    return results


def verify_pairs(cells, summaries):
    """Check pairing in the stored input indices, initialization and final sample streams."""
    by_id = {r["run_id"]:r for r in summaries}
    pairs = []
    for ds, seed in sorted({(c["config"]["dataset"], c["config"]["seed"]) for c in cells}):
        pair = sorted((c for c in cells if (c["config"]["dataset"],c["config"]["seed"]) == (ds,seed)),
                      key=lambda c:c["config"]["scale"])
        if len(pair) != 2 or [c["config"]["scale"] for c in pair] != [1,4]:
            raise ValueError(f"Incomplete registered pair for {ds} / {seed}")
        a, b = [by_id[c["run_id"]] for c in pair]
        result = dict(dataset=ds,seed=seed,standard_id=a["run_id"],enlarged_id=b["run_id"],
                      both_completed=a["status"]==b["status"]=="complete")
        if result["both_completed"]:
            roots = [Path(c["directory"]) for c in pair]
            with np.load(roots[0]/"indices.npz") as left, np.load(roots[1]/"indices.npz") as right:
                indices_match = set(left.files)==set(right.files) and all(np.array_equal(left[k],right[k]) for k in left)
            def read(step):
                return [torch.load(root/"checkpoints"/f"{step:06}.pt",map_location="cpu",weights_only=False) for root in roots]
            initial = [state["network"] for state in read(0)]
            paired_init = initial[0].keys()==initial[1].keys() and all(
                torch.equal(initial[1][name], weight*4 if weight.ndim>=2 else weight)
                for name,weight in initial[0].items())
            last = [state["sampler"] for state in read(a["steps"])]
            sampler_match = (last[0]["pos"]==last[1]["pos"] and torch.equal(last[0]["order"],last[1]["order"])
                             and torch.equal(last[0]["generator"],last[1]["generator"]))
            if not (indices_match and paired_init and sampler_match):
                raise ValueError(f"Unpaired seed, initialization or stream in {ds} / {seed}")
            result.update(identical_indices=indices_match, paired_initial_state=paired_init,
                          identical_final_sampler=sampler_match)
            for key in ("restricted_steps","target_confirm","target_confirm_seconds","signed_delay",
                        "final_score_balanced","final_score_raw"):
                result["enlarged_minus_standard_"+key] = b[key]-a[key] if a.get(key) is not None and b.get(key) is not None else None
        pairs.append(result)
    return pairs


def diagnostic_plots(records, raw, out, *, synthetic=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    settings = sorted({(r["dataset"],r["scenario"]) for r in records})
    palette = {"probe":"#34465b","control":"#297757","score":"#ae4819"}
    names = {"dermamnist":"DermaMNIST","pathmnist":"PathMNIST"}
    tag = "Synthetic fixture" if synthetic else "E1 development"
    loss_fig, loss_axes = plt.subplots(len(settings),2,figsize=(10,2.4*len(settings)),squeeze=False,layout="constrained")
    state_fig, state_axes = plt.subplots(len(settings),4,figsize=(13,2.2*len(settings)),squeeze=False,layout="constrained")
    geom_fig, geom_axes = plt.subplots(len(settings),3,figsize=(11,2.2*len(settings)),squeeze=False,layout="constrained")
    state_titles = ("Training − control accuracy","Eligible weight L2 norm","Scoring logit RMS","Scoring entropy (nats)")
    geometry = (("gradient_l2","Gradient L2 norm"),("relative_radial","Signed relative radial update"),
                ("relative_tangential","Relative tangential update"))

    def band(ax, x, values, color, label=None):
        array = np.asarray(values)
        ax.fill_between(x,array.min(axis=0),array.max(axis=0),color=color,alpha=.14)
        ax.plot(x,np.median(array,axis=0),color=color,lw=1.5,label=label)

    for i,(ds,scenario) in enumerate(settings):
        runs = [raw[r["run_id"]] for r in records if (r["dataset"],r["scenario"])==(ds,scenario) and r["run_id"] in raw]
        for axes in (loss_axes,state_axes,geom_axes):
            axes[i,0].set_ylabel(names[ds]+" · "+scenario)
            for ax in axes[i]:
                ax.spines[["top","right"]].set_visible(False)
                if not runs:
                    ax.text(.5,.5,"No completed runs",ha="center",transform=ax.transAxes)
        if not runs:
            continue
        steps = [r["step"] for r in runs[0]]
        for j,domain in enumerate(("step","seconds")):
            ax = loss_axes[i,j]
            for split, label in (("probe","Training"),("control","Control"),("score","Scoring")):
                for n,run in enumerate(runs):
                    ax.plot([r[domain] for r in run],[max(r[split]["loss"],1e-8) for r in run],
                            color=palette[split],alpha=.66,lw=1,label=label if n==0 else None)
            ax.set_yscale("log")
            if i==0: ax.set_title(("Optimizer updates","Active elapsed seconds")[j])
            if i==len(settings)-1: ax.set_xlabel(("Optimizer updates","Seconds")[j])
        states = (lambda r:r["probe"]["accuracy"]-r["control"]["accuracy"],
                  lambda r:r["weight_norm"],lambda r:r["score"]["centered_logit_rms"],lambda r:r["score"]["entropy"])
        for j, measure in enumerate(states):
            ax = state_axes[i,j]
            band(ax,steps,[[measure(r) for r in run] for run in runs],"#355d88")
            if j==0: ax.yaxis.set_major_formatter(PercentFormatter(1))
            if i==0: ax.set_title(state_titles[j],fontsize=10)
            if i==len(settings)-1: ax.set_xlabel("Optimizer updates")
        learned = list(runs[0][-1]["last_update"])
        for j,(key,title) in enumerate(geometry):
            ax = geom_axes[i,j]
            if i==0: ax.set_title(title,fontsize=10)
            if i==len(settings)-1: ax.set_xlabel("Optimizer updates")
            if learned:
                for layer,color,label in ((learned[0],"#35618b","First convolution"),(learned[-1],"#ad4313","Classifier")):
                    values = [[r["last_update"][layer][key] for r in run[1:]] for run in runs]
                    band(ax,steps[1:],values,color,label)
                ax.ticklabel_format(axis="y",style="sci",scilimits=(-2,3))
    for fig,axes,title,filename in (
            (loss_fig,loss_axes,"Cross-entropy on training, control and scoring images · one line per seed","loss"),
            (state_fig,state_axes,"Accuracy gap, weight norm and scoring logits · seed median and range","state-dynamics"),
            (geom_fig,geom_axes,"Gradients and updates on the last minibatch of each interval · seed median and range","layer-dynamics")):
        fig.suptitle(f"{tag} · {title}",fontsize=12)
        handles,labels = axes[0,0].get_legend_handles_labels()
        if handles: fig.legend(handles,labels,ncols=len(handles),loc="outside lower center",frameon=False)
        fig.savefig(out/(filename+".png"),dpi=140)
        fig.savefig(out/(filename+".pdf"))
        plt.close(fig)

    fig,axes = plt.subplots(2,2,figsize=(9,6),sharey=True,layout="constrained")
    for i,ds in enumerate(names):
        for j,(event,limit,unit) in enumerate((("target_confirm","steps","Optimizer updates"),
                                              ("target_confirm_seconds","seconds","Active elapsed seconds"))):
            ax = axes[i,j]
            for scale, color in ((1,"#35618b"),(4,"#ad4313")):
                group = [r for r in records if r["dataset"]==ds and r["scale"]==scale]
                if not group: continue
                end = max((r[limit] for r in group if r.get(limit) is not None),default=0)
                if limit=="seconds" and group[0].get("common_wall_horizon") is not None:
                    end = group[0]["common_wall_horizon"]
                hits = sorted(r[event] for r in group if r.get(event) is not None and r[event]<=end)
                ax.step([0,*hits,end],[0,*[k/len(group) for k in range(1,len(hits)+1)],len(hits)/len(group)],
                        where="post",color=color,label=f"×{scale} ({len(hits)}/{len(group)})")
            ax.set_xlabel(unit);ax.set_ylim(-.03,1.05);ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.spines[["top","right"]].set_visible(False)
            if not j: ax.set_ylabel(names[ds]+"\nFraction confirmed")
            ax.legend(frameon=False,loc="lower right",fontsize=9)
    fig.suptitle(tag+" · First confirmed scoring target across all registered seeds")
    fig.savefig(out/"target-attainment.png",dpi=140);fig.savefig(out/"target-attainment.pdf");plt.close(fig)

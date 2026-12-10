"""Fresh-seed attainment and paired quality/cost figures from audited outcomes."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .matrix_design import CORE,EXTRA
from .matrix_selection import locked_method,policies
from .matrix_statistics import load_rows
from .matrix_train import EXP,OUT,read
from .matrix_writeup import NAMES


def save(fig,stem):
    fig.savefig(OUT/(stem+".pdf"),bbox_inches="tight")
    fig.savefig(OUT/(stem+".png"),dpi=165,bbox_inches="tight")
    plt.close(fig)


def plot():
    df=load_rows("transfer-outcomes.csv")
    dec=read(EXP/"selection-decision.json")["spec"]["payload"]
    gain=dec["transfer_controller_gain"]
    locks=read(EXP/"comparator-lock.json")["spec"]["payload"]
    proposed=f"daar{gain}"
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"font.size":9})
    for wall in (False,True):
        fig,axes=plt.subplots(2,2,figsize=(8,5.3),sharey=True,layout="constrained")
        for ax,k in zip(axes.flat,CORE):
            batch=[r for r in df if r["setting"]==k]
            cap=float(batch[0]["horizon_seconds"] if wall else batch[0]["steps"])
            for m,name,color,style in (("default","Default AdamW","#60646e","--"),("fixed","Tuned fixed AdamW","#4d7f44",":"),
                                        ("grokfast","Grokfast","#a15e21","-."),(proposed,"Controller","#17698b","-")):
                rr=[r for r in batch if r["method"]==m]
                times=[float(r["confirm_seconds"] if wall else r["confirm"]) for r in rr if r["hit"]=="1"]
                ticks=np.array(sorted({0.,cap}|{v for v in times if v<=cap}))
                attained=[sum(t<=v for t in times)/len(rr) for v in ticks]
                ax.step(ticks,attained,where="post",c=color,ls=style,lw=1.6,label=name)
            ax.set_title(NAMES[k]);ax.set_ylim(-.03,1.04);ax.set_xlim(0,cap)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_xlabel("Elapsed seconds under shared load" if wall else "Optimizer updates")
            ax.set_ylabel("Fraction confirmed")
        fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="outside lower center",ncols=4,frameon=False)
        save(fig,"fresh-attainment-"+("seconds" if wall else "steps"))
    pairs=load_rows("paired-contrasts.csv")
    fig,axes=plt.subplots(1,2,figsize=(9.5,4.6),sharey=True,layout="constrained")
    for i,k in enumerate((*CORE,*EXTRA)):
        key=k if k in locks else "pooled"
        ref=locked_method(key,locks,policies(key,locks,(gain,)))
        r=next(r for r in pairs if r["stage"]=="transfer" and r["setting"]==k and r["method"]==proposed and r["reference"]==ref)
        for ax,fields in zip(axes,(("step_saving","step_ci_low","step_ci_high"),
                                   ("paired_terminal_difference","quality_ci_low","quality_ci_high"))):
            x,lo,hi=[100*float(r[z]) for z in fields]
            ax.plot([lo,hi],[i,i],c="#17698b")
            ax.scatter([x],[i],c="#17698b",s=27)
    axes[0].set_yticks(range(9),[NAMES[k] for k in (*CORE,*EXTRA)])
    axes[0].invert_yaxis()
    for ax in axes:
        ax.axvline(0,c="#888",ls=":",lw=.8)
    axes[1].axvline(-1,c="#9a5720",linestyle="--",lw=.8)
    axes[0].set_xlabel("Restricted optimizer updates saved (%)")
    axes[1].set_xlabel("Terminal balanced accuracy difference (pp)")
    fig.suptitle("Controller versus earlier locked conventional training\nFive paired seeds per setting, descriptive 95% bootstrap intervals",fontsize=10)
    save(fig,"fresh-paired-effects")


if __name__=="__main__":
    plot()

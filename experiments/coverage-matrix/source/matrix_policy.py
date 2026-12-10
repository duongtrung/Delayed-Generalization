"""Causal training/control rules and independent optimizer comparators."""
import math
from statistics import mean

import torch


def new_state():
    return dict(history=[], hit=False, entry=0, release=0, until=0, cooldown=0, pulses=0,
                treated=0, best_loss=None, loss_wait=0, active=False)


def decide(st, spec, step, train_accuracy, control, target, every=100):
    family=spec["family"]
    a,b,loss=control["accuracy"],control["balanced"],control["loss"]
    if not all(math.isfinite(x) for x in (train_accuracy,a,b,loss)):
        raise FloatingPointError("Nonfinite controller input")
    history=st["history"]
    history.append((train_accuracy,b))
    del history[:-6]
    gap=train_accuracy-a
    progress=mean(x[1] for x in history[-3:])-mean(x[1] for x in history[:3]) if len(history)==6 else None
    fit=len(history)>=3 and min(x[0] for x in history[-3:])>=.98
    if target is not None and len(history)>=3 and min(x[1] for x in history[-3:])>=target:
        st["hit"]=True
    better=st["best_loss"] is None or loss<=st["best_loss"]-.001
    if better:
        st["best_loss"]=loss
        st["loss_wait"]=0
    else:
        st["loss_wait"]+=1
    event="observe"
    if st["active"]:
        st["treated"]+=every
        rebound=(progress is not None and progress>.01) or gap<.05
        if family=="gap":
            rebound=gap<.05
        st["release"]=st["release"]+1 if rebound else 0
        expire=step>=st["until"]
        end=st["hit"] or expire
        if family=="loss":
            end=end or better
        elif family=="gap":
            end=end or st["release"]>=2
        else:
            end=end or train_accuracy<.95 or (progress is not None and progress<-.02) or st["release"]>=2
        if end:
            st.update(active=False,entry=0,release=0,cooldown=step+3*every)
            event="expire" if expire else "release"
    if family in ("daar","gap","loss") and not st["active"] and not st["hit"] and st["pulses"]<2 and step>=st["cooldown"] and event=="observe":
        if family=="loss":
            eligible=st["loss_wait"]>=2
            needed=1
        elif family=="gap":
            eligible=gap>=.10
            needed=2
        else:
            band=spec.get("band",.01)
            eligible=((fit or spec.get("omit")=="fit") and (gap>=.10 or spec.get("omit")=="gap") and
                      ((progress is not None and -band<=progress<=band) or spec.get("omit")=="plateau"))
            needed=2
        st["entry"]=st["entry"]+1 if eligible else 0
        if st["entry"]>=needed:
            st.update(active=True,until=step+min(spec.get("duration",500),1000-st["treated"]),
                      pulses=st["pulses"]+1,entry=0,release=0)
            event="enter"
    if family=="schedule":
        active=spec["onset"]<=step<spec["onset"]+spec["duration"]
    else:
        active=st["active"] or family=="always"
    gain=spec.get("gain",1.) if active else 1.
    return dict(event=event,step=step,next_update=step+1,fit=fit,gap=gap,progress=progress,
                target_confirmed=st["hit"],active=active,treated=st["treated"],gain=gain,pulses=st["pulses"])


class OptimizerHook:
    def __init__(self,net,opt,spec,budget):
        self.net,self.opt,self.spec,self.budget=net,opt,spec,budget
        self.step=0
        self.average={}
        self.coefficient=0.
        self.nominal=0.
        self.family=spec["family"]

    @torch.no_grad()
    def before_step(self,opt,args,kwargs):
        self.step+=1
        group=opt.param_groups[0]
        if self.family=="cosine":
            rate=self.spec["lr"]*(.1+.45*(1+math.cos(math.pi*(self.step-1)/max(1,self.budget-1))))
            for g in opt.param_groups:
                g["lr"]=rate
        if self.family=="grokfast":
            for name,p in self.net.named_parameters():
                if p.grad is None:
                    continue
                if name in self.average:
                    self.average[name].mul_(self.spec["alpha"]).add_(p.grad,alpha=1-self.spec["alpha"])
                else:
                    self.average[name]=p.grad.clone()
                p.grad.add_(self.average[name],alpha=self.spec["gain"])
        if self.family=="ghiasi":
            p=group["params"]
            gradients=torch.stack([x.grad.norm() for x in p]).norm()
            weights=torch.stack([x.norm() for x in p]).norm().clamp_min(1e-12)
            ratio=float((gradients/weights).item())
            self.coefficient=.1*self.coefficient+.9*self.spec["factor"]*ratio
            group["weight_decay"]=self.coefficient
        self.nominal-=math.log1p(-group["lr"]*group["weight_decay"])

    def state(self):
        return dict(step=self.step,average=self.average,coefficient=self.coefficient,nominal=self.nominal)

    def restore(self,state,device):
        self.step,self.coefficient,self.nominal=state["step"],state["coefficient"],state["nominal"]
        self.average={k:v.to(device) for k,v in state["average"].items()}

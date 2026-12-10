import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from v2.data import partition_indices
from v2.events import calibrate, characterize, milestone
from v2.study import config
from v2.train import make_network,optimizer,train_cell,trajectory


def curve(train, val):
    return [dict(step=i*100,seconds=float(i),probe={"accuracy":a},score={"balanced":b,"accuracy":b})
            for i,(a,b) in enumerate(zip(train,val,strict=True))]


class ProtocolV2Tests(unittest.TestCase):
    def test_registered_counts_serialize_and_pairs_survive_offline_report(self):
        import contextlib
        import io
        import json
        from unittest.mock import patch
        import v2.report as report
        from v2.data import digest,index_digest
        from v2.train import hash_json,source_hash
        cells=[]
        with TemporaryDirectory() as tmp:
            root=Path(tmp);exp=root/"registration";dest=root/"results"
            exp.mkdir();(exp/"DESIGN.md").write_text("Synthetic report integration fixture\n")
            for ds,k in (("dermamnist",7),("pathmnist",9)):
                generator=torch.Generator().manual_seed(k)
                labels=torch.arange(k).repeat(2)
                x=torch.randn(2*k,3,16,16,generator=generator)
                fixture={split:(x,labels) for split in ("train","probe","control","score")}
                indices={split:np.arange(2*k)+(2*k if split=="score" else 0) for split in fixture}
                info={"classes":k,"hashes":{s:index_digest(ix) for s,ix in indices.items()},
                      "supports":{s:[2]*k for s in fixture}}
                for seed in (11,22,33):
                    for scenario in ("S2","S4"):
                        cfg=config(ds,scenario,seed,4,size=16,device="cpu",budget=3,every=1)
                        name=f"synthetic-{ds}-{scenario}-{seed}";directory=root/name
                        train_cell(cfg,directory,fixture=(fixture,indices,info))
                        cells.append(dict(run_id=name,batch_group="scarce",config=cfg,
                                          config_sha256=hash_json(cfg),directory=str(directory)))
            manifest=dict(cells=cells,source_sha256=source_hash(),decision_rules_sha256=digest(exp/"DESIGN.md"))
            (exp/"manifest.json").write_text(json.dumps(manifest))
            with patch.object(report,"EXP",exp),patch.object(report,"OUT",dest),patch.object(report,"plots"),\
                    patch.object(report,"diagnostic_plots"),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(report.analyze("scarce")["steps"],12*3)
            targets=json.loads((dest/"scarce"/"targets.json").read_text())
            self.assertIsInstance(targets["dermamnist"]["accuracy"]["informative"],bool)
            self.assertEqual(len((dest/"scarce"/"initialization-pairs.csv").read_text().splitlines()),7)

    def test_synthetic_plot_and_table_pipeline(self):
        from v2.report import plots,table
        from v2.characterization import diagnostic_plots
        rec,raw=[],{}
        targets={}
        for ds,n in (("pathmnist",9),("dermamnist",7)):
            targets[ds]={"balanced":{"value":.55}}
            for sc,scale in (("S2",1),("S4",4)):
                for seed in (11,22,33):
                    name=f"synthetic-{ds}-{sc}-{seed}"
                    rec.append(dict(dataset=ds,scenario=sc,scale=scale,seed=seed,run_id=name,status="complete",
                                    steps=200,seconds=2,fit_confirm=200,target_confirm=None,target_confirm_seconds=None))
                    raw[name]=[dict(step=i*100,seconds=float(i),probe={"accuracy":1.,"loss":.4},
                                    control={"balanced":.5,"accuracy":.6,"loss":.7},weight_norm=2.,
                                    last_update={"0.weight":{"gradient_l2":.1,"relative_radial":.01,"relative_tangential":.02},
                                                 "11.weight":{"gradient_l2":.2,"relative_radial":.02,"relative_tangential":.01}} if i else {},
                                    score={"balanced":.5,"recall":[.5]*n,"loss":.8,"centered_logit_rms":2.,"entropy":.5})
                               for i in range(3)]
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)
            table(dest/"synthetic.csv",rec)
            plots(rec,raw,targets,dest,synthetic=True)
            diagnostic_plots(rec,raw,dest,synthetic=True)
            self.assertEqual(len(list(dest.glob("*.png"))),8)
            self.assertEqual(len((dest/"synthetic.csv").read_text().splitlines()),13)

    def test_class_milestones_preserve_negative_delays_and_censoring(self):
        from v2.characterization import class_milestones
        def part(correct):
            c=np.eye(7,dtype=int)*np.array(correct)
            for k,n in enumerate(correct):
                c[k,(k+1)%7]=4-n
            return dict(confusion=c.tolist(),recall=(np.array(correct)/4).tolist())
        rows=[dict(step=i*100, probe=part([0 if i==0 else 3, 4,0,4,0,0,0]),
                   score=part([3,0 if i==0 else 4,4,0,0,0,0])) for i in range(4)]
        results=class_milestones(rows,"dermamnist")
        self.assertEqual([r["outcome"] for r in results[:5]],["score_first","train_first","score_only","train_only","neither"])
        self.assertEqual([r["signed_onset_delay"] for r in results[:3]],[-100,100,None])

    def test_onset_confirmation_censoring_and_plateau(self):
        target={k:dict(value=.7,informative=True) for k in ("balanced","accuracy")}
        vals=[.4]*8+[.72]*3
        r=curve([1.]*11,vals)
        data=characterize(r,target)
        self.assertEqual(data["phenotype"],"recoverable_delay")
        self.assertEqual((data["balanced_event"]["onset"],data["restricted_steps"]),(800,1000))
        miss=characterize(curve([1.]*4,[.4,.7,.5,.75]),target)
        self.assertEqual(miss["observed_steps_after_fit"],300)
        self.assertIsNone(miss["signed_onset_delay"])
        self.assertEqual(characterize(curve([.7]*4,[.8]*4),target)["phenotype"],"fit_unattained")
        early=characterize(curve([.8,.8,1,1,1],[.8]*5),target)
        self.assertEqual(early["signed_onset_delay"],-200)
        near_chance=calibrate([curve([1.]*4,[.50,.51,.5,1.])]*3,2,.5)
        self.assertFalse(near_chance["balanced"]["informative"])
        self.assertEqual(near_chance["balanced"]["value"],.5)
        self.assertIsNone(milestone(r,"score","balanced",.9))

    def test_exact_count_audit_positive_and_transient(self):
        from fractions import Fraction
        from v2.verify import independent_events
        def part(n):
            return {"confusion":[[n,100-n],[100-n,n]]}
        rows=[dict(step=i*100,probe=part(100),score=part(n)) for i,n in enumerate([40]*8+[72]*3)]
        result=independent_events(rows,Fraction(7,10),Fraction(7,10),True)
        self.assertTrue(result["qualifies"])
        self.assertEqual((result["signed_delay"],result["target_confirm"]),(800,1000))
        rows[-1]["score"]=part(40)
        result=independent_events(rows,Fraction(7,10),Fraction(7,10),True)
        self.assertFalse(result["qualifies"])
        self.assertIsNone(result["target_confirm"])

    def test_divergence_is_recorded_as_a_failed_attempt(self):
        import json
        x=torch.zeros(6,3,16,16);x[0]=float("nan")
        splits={k:(x,torch.arange(6)%3) for k in ("train","probe","control","score")}
        fixture=(splits,{k:np.arange(6) for k in splits},{"classes":3})
        cfg=config("dermamnist","S2",11,3,size=16,device="cpu",budget=2,every=1)
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)
            with self.assertRaises(FloatingPointError):
                train_cell(cfg,dest,fixture=fixture)
            final=json.loads((dest/"summary.json").read_text())
            self.assertEqual(final["status"],"failed")
            self.assertEqual(json.loads((dest/"failures.jsonl").read_text())["last_attempted_step"],0)

    def test_group_integrity_and_indices(self):
        y=np.tile(np.arange(7),200)
        val_y=np.repeat(np.arange(7),12)
        groups=np.repeat(np.arange(42),2)
        a,_=partition_indices("dermamnist",y,val_y,np.arange(len(y))+1000,groups,11,"S2")
        b,info=partition_indices("dermamnist",y,val_y,np.arange(len(y))+1000,groups,11,"S4")
        for k in a:np.testing.assert_array_equal(a[k],b[k])
        self.assertEqual(len(set(a["train"])),1000)
        self.assertEqual(info["shared_control_score_groups"],0)
        self.assertEqual(len(set(a["control"])|set(a["score"])),84)

    def test_scale_and_group_exclusions(self):
        torch.manual_seed(7); a=make_network(7,1)
        torch.manual_seed(7); b=make_network(7,4)
        for x,y in zip(a.parameters(),b.parameters(),strict=True):
            self.assertTrue(torch.equal(y,4*x if x.ndim>1 else x))
        opt=optimizer(a,config("dermamnist","S2",11,64))
        self.assertTrue(all(p.ndim==1 for p in opt.param_groups[1]["params"]))
        self.assertEqual(opt.param_groups[1]["weight_decay"],0)

    def test_cpu_resume_and_score_isolation(self):
        torch.set_num_threads(2)
        g=torch.Generator().manual_seed(7)
        splits={k:(torch.randn(18,3,16,16,generator=g),torch.arange(18)%3) for k in ("train","control","score")}
        splits["probe"]=splits["train"]
        ids={k:np.arange(18) for k in splits}
        cfg=config("dermamnist","S2",11,8,size=16,device="cpu",budget=6,every=2)
        with TemporaryDirectory() as tmp:
            a,b,c=[Path(tmp)/name for name in "abc"]
            fixture=(splits,ids,{"classes":3})
            train_cell(cfg,a,fixture=fixture)
            train_cell(cfg,b,fixture=fixture,stop_at=2)
            train_cell(cfg,b,fixture=fixture)
            changed=splits.copy()
            changed["score"]=(splits["score"][0],(splits["score"][1]+1)%3)
            train_cell(cfg,c,fixture=(changed,ids,{"classes":3}))
            for j in (0,2,4,6):
                nets=[torch.load(d/"checkpoints"/f"{j:06}.pt",weights_only=False)["network"] for d in (a,b,c)]
                self.assertTrue(all(torch.equal(nets[0][k],v[k]) for k in nets[0] for v in nets[1:]))
            ra,rb,rc=map(trajectory,(a,b,c))
            for x,y,z in zip(ra,rb,rc,strict=True):
                for key in ("probe","control","controller","last_update","weight_norm"):
                    self.assertEqual(x[key],y[key]); self.assertEqual(x[key],z[key])
            self.assertNotEqual(ra[-1]["score"]["loss"],rc[-1]["score"]["loss"])

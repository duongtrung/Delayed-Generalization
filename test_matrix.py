import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from v2.matrix_design import TRIALS,matched,spec
from v2.matrix_policy import OptimizerHook,decide,new_state
from v2.matrix_train import network,read,train_job
from v2.train import trajectory


class CoverageTests(unittest.TestCase):
    @unittest.skipUnless(Path("data/octmnist_split_info.csv").exists() and Path("data/octmnist.npz").exists(),"requires released OCT training/validation metadata")
    def test_oct_patient_reconciliation_preserves_official_labels(self):
        from v2.data import extract
        from v2.matrix_oct import groups_and_audit
        data=extract("octmnist",28)
        labels={k:data[k+"_labels"].reshape(-1).astype(np.int64) for k in ("train","val")}
        groups,audit=groups_and_audit(labels)
        self.assertEqual(len(audit["val"]["discrepant_rows"]),4)
        self.assertEqual(audit["val"]["patients_with_discrepancies"],1)
        self.assertEqual(len(np.unique(groups["val"])),3319)
        labels["val"]=labels["val"].copy()
        labels["val"][0]=(labels["val"][0]+1)%4
        with self.assertRaisesRegex(ValueError,"within-patient"):
            groups_and_audit(labels)

    def test_alarm_lifecycle_and_fresh_checks(self):
        state=new_state()
        def update(t,balanced=.65,train=.99,raw=.75):
            return decide(state,TRIALS["daar5"],t,train,dict(accuracy=raw,balanced=balanced,loss=.7),.8)
        history=[update(i*100)["event"] for i in range(7)]
        self.assertEqual(history,["observe"]*6+["enter"])
        for t in (700,800,900,1000):
            self.assertTrue(update(t)["active"])
        self.assertEqual(update(1100)["event"],"expire")
        for t in (1200,1300,1400):
            self.assertFalse(update(t)["active"])
        self.assertEqual(update(1500)["event"],"enter")
        self.assertFalse(update(1600,train=.94)["active"])
        self.assertEqual(state["treated"],600)

    def test_gate_requires_persistence_and_stops_at_target(self):
        st=new_state()
        for i,b in enumerate((.5,.5,.5,.8,.5,.5,.8,.8,.8,.5)):
            r=decide(st,TRIALS["daar5"],100*i,.99,dict(accuracy=.8,balanced=b,loss=.7),.8)
            self.assertEqual(r["target_confirmed"],i>=8)
        self.assertFalse(r["active"])
        st=new_state()
        for i,b in enumerate((.8,.8,.8,.65,.65,.65,.60)):
            r=decide(st,TRIALS["daar5"],100*i,.99,dict(accuracy=.8,balanced=b,loss=.7),.95)
        self.assertFalse(r["active"])

    def test_reference_gradient_rules(self):
        net=torch.nn.Linear(1,1,bias=False)
        for family in ("grokfast","ghiasi"):
            net.weight.data.fill_(2.)
            opt=torch.optim.AdamW(net.parameters(),lr=.001)
            p=spec(family,alpha=.98,gain=2,factor=.1)
            hook=OptimizerHook(net,opt,p,100)
            for step,g in enumerate((3.,1.)):
                net.weight.grad=torch.full_like(net.weight,g)
                hook.before_step(opt,(),{})
                if family=="grokfast":
                    self.assertAlmostEqual(net.weight.grad.item(),g+2*(3. if step==0 else .98*3+.02*1),places=5)
                else:
                    self.assertAlmostEqual(hook.coefficient,.135 if step==0 else .1*.135+.9*.05,places=7)

    def test_discovery_dose_includes_untreated(self):
        cases=[dict(entries=[600],treated=300),dict(entries=[],treated=0),dict(entries=[],treated=0)]
        m=matched(cases,5)
        self.assertEqual(m["onset"],600)
        self.assertEqual(m["duration"],100)
        self.assertAlmostEqual(m["gain"],5.)
        self.assertEqual(matched(cases[1:],5),spec())

    def test_fresh_fit_and_resume_with_filter(self):
        gen=torch.Generator().manual_seed(7)
        indices=np.arange(12)
        fixture=({k:(torch.randn(12,1,8,8,generator=gen),torch.arange(12)%2) for k in ("train","probe","score","control")},
                 {"train":indices},{"classes":2,"hashes":{"train":"fixture"}})
        cfg=dict(dataset="fixture",size=8,arch="cnn",scenario="S2",scale=1,seed=5,device="cpu",
                 augmentation="horizontal_flip",batch=4,eval_batch=4,every=2,budget=6,
                 policy=TRIALS["ema98x2"],monitor="common",target=None)
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            train_job(cfg,p/"a",fixture,stop_at=2)
            a=train_job(cfg,p/"a",fixture);b=train_job(cfg,p/"b",fixture)
            self.assertEqual(a["sampler_sha256"],b["sampler_sha256"])
            self.assertEqual(a["augmentation_sha256"],b["augmentation_sha256"])
            for x,y in zip(trajectory(p/"a"),trajectory(p/"b"),strict=True):
                self.assertEqual(x["score"],y["score"])
                self.assertEqual(x["last_update"],y["last_update"])


if __name__=="__main__":
    unittest.main()

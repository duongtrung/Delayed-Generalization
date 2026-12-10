import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from v2.class_protocol import CLASSES, SEEDS, aggregate_alarm, class_alarm, class_event, paired_decision


def fixture(train, control, score):
    def split(count):
        return {"confusion":[[count,4-count],[0,4]]}
    return [dict(step=i*100,seconds=float(i),probe=split(t),control=split(c),score=split(s))
            for i,(t,c,s) in enumerate(zip(train,control,score,strict=True))]


class PathClassReplication(unittest.TestCase):
    def test_equal_boundary_onsets_and_transient_crossing(self):
        rows=fixture([3]*7,[1]*7,[4,1,1,3,3,3,2])
        r=class_event(rows,0)
        self.assertEqual((r["train_onset"],r["train_confirm"],r["score_onset"],r["score_confirm"],r["lag"]),(0,200,300,500,300))
        self.assertTrue(r["train_stayed_above"])
        self.assertFalse(r["final_retained"])
        self.assertEqual(class_event(rows[:5],0)["order"],"train_only")
        self.assertEqual(class_event(fixture([2]*3,[0]*3,[4]*3),0)["order"],"score_only")
        self.assertEqual(class_event(fixture([3]*3,[0]*3,[3]*3),0)["order"],"tie")

    def test_alarm_prefix_and_score_isolation(self):
        rows=fixture([2,3,3,3,4,4],[1,1,1,1,3,3],[4]*6)
        self.assertIsNone(class_alarm(rows[:3],0))
        self.assertEqual(class_alarm(rows[:4],0),300)
        changed=deepcopy(rows)
        for r in changed:r.pop("score")
        self.assertEqual(class_alarm(changed,0),300)
        self.assertIsNone(class_alarm(fixture([2,2,2,4,4,4],[3,3,3,0,0,0],[1]*6),0))

    def test_independent_count_windows_and_alarm(self):
        from fractions import Fraction
        import numpy as np
        from v2.class_verify import first_alarm, first_pair, qualified
        rows = fixture([3,3,3,3,4,4], [3,0,0,3,3,3], [3,3,2,3,3,3])
        steps = np.arange(6) * 100
        train, control, score = [qualified(rows, name, 0, Fraction(3, 4))
                                 for name in ("probe", "control", "score")]
        self.assertEqual(first_pair(steps, score, 3), (300, 500))
        self.assertEqual(first_pair(steps, score, 4), (None, None))
        self.assertEqual(first_alarm(steps, train, control), 200)
        self.assertIsNone(first_alarm(steps, ~control, train))

    def test_joint_rule_requires_the_same_seed_pairs(self):
        rows=[dict(seed=s,scale=k,class_name=c,status="complete",order="train_first")
              for s in SEEDS for k in (1,4) for c in CLASSES]
        for r in rows:
            if r["class_name"]=="MUC" and ((r["scale"]==1 and r["seed"]<213) or
                                           (r["scale"]==4 and r["seed"]>216)):
                r["order"]="tie"
        result=paired_decision(rows)
        self.assertEqual(result["gate"],"REVISE")
        self.assertEqual(result["classes"]["MUC"]["joint_positive"],4)
        rows[0]["status"]="failed"
        self.assertEqual(paired_decision(rows)["gate"],"INCONCLUSIVE")
        with self.assertRaises(ValueError):paired_decision(rows[:-1])

    def test_aggregate_timing_uses_historical_control_only(self):
        readings=[dict(step=i*100,probe={"accuracy":1.},control={"balanced":.5,"accuracy":.60}) for i in range(10)]
        self.assertIsNone(aggregate_alarm(readings[:6]))
        self.assertEqual(aggregate_alarm(readings),600)
        for r in readings[:3]:r["control"]["balanced"]=.9
        self.assertIsNone(aggregate_alarm(readings))

    def test_matched_fork_resume_and_pulse(self):
        import math
        import numpy as np
        import torch
        from v2.class_branches import load_state, matching_state, run_arm
        from v2.data import digest
        from v2.study import config
        from v2.train import hash_json, train_cell, trajectory
        cfg=config("pathmnist","S2",73,4,size=16,device="cpu",budget=6,every=1)
        rand=torch.Generator().manual_seed(9)
        splits={k:(torch.randn(18,3,16,16,generator=rand),torch.arange(18)%3) for k in ("train","control","score")}
        splits["probe"]=splits["train"]
        with TemporaryDirectory() as temp:
            root=Path(temp);discovery=root/"original"
            train_cell(cfg,discovery,fixture=(splits,{k:np.arange(18) for k in splits},{"classes":3}))
            checkpoint=discovery/"checkpoints"/"000002.pt"
            source=dict(source_id="synthetic",start=2,end=6,pulse_updates=2,checkpoint=str(checkpoint),
                        checkpoint_sha256=digest(checkpoint),cell=dict(config=cfg,config_sha256=hash_json(cfg)))
            for mult in (1,5):
                run_arm(source,mult,splits,3,root/f"x{mult}")
            run_arm(source,5,splits,3,root/"resumed",stop_at=4)
            run_arm(source,5,splits,3,root/"resumed")
            for step in (3,4,5,6):
                def state(name):
                    return load_state(root/name/"checkpoints"/f"{step:06}.pt")
                for key in ("network","optimizer","sampler"):
                    self.assertTrue(matching_state(state("original")[key],state("x1")[key]))
                    self.assertTrue(matching_state(state("x5")[key],state("resumed")[key]))
            rows=trajectory(root/"x5")
            self.assertEqual([r["applied_decay"] for r in rows],[.05,.05,.01,.01])
            self.assertTrue(all(r["excluded_decay"]==0 for r in rows))
            self.assertAlmostEqual(rows[-1]["nominal_dose"],-2*(math.log1p(-.001*.05)+math.log1p(-.001*.01)))
            before=load_state(checkpoint)["network"]
            base=load_state(root/"x1"/"checkpoints"/"000003.pt")["network"]
            pulse=load_state(root/"x5"/"checkpoints"/"000003.pt")["network"]
            for name,w in before.items():
                if w.ndim>1:torch.testing.assert_close(pulse[name]-base[name],-.001*.04*w,atol=5e-8,rtol=0)
                else:self.assertTrue(torch.equal(pulse[name],base[name]))

    def test_mechanism_gate_includes_untriggered_and_lost_hits(self):
        from v2.class_branches import dose_decision
        records=[dict(seed=s,scale=k,multiplier=m,fork_step=None if s==11 else 200,
                      score_confirm=1200 if m==1 or s==11 else 600,
                      restricted_steps=1200 if m==1 or s==11 else 600,terminal_macro=.8,terminal_recall=.8)
                 for s in (11,22,33) for k in (1,4) for m in (1,2,5)]
        passed=dose_decision(records,True)
        self.assertEqual((passed["gate"],passed["selected_multiplier"]),("PASS",2))
        self.assertEqual(dose_decision(records,False)["gate"],"INCONCLUSIVE")
        for r in records:
            if r["multiplier"]!=1 and r["seed"]==22:
                r["score_confirm"]=None;r["restricted_steps"]=2200
        self.assertEqual(dose_decision(records,True)["gate"],"STOP")

    def test_pulse_contrasts_use_the_matched_steps(self):
        from v2.class_branches import pulse_contrasts
        source = dict(source_id="s", start=100, end=1100, pulse_updates=500,
                      classes=["MUC"], cell={"config": {"seed": 22, "scale": 1}})
        branches = {}
        for dose in (1, 2, 5):
            branches["s", dose] = [
                dict(step=step, nominal_dose=.01 * dose, weight_norm=10 - dose / 10,
                     score={"mean_margin_by_class": [0] * 4 + [dose * step / 1000], "balanced": .8},
                     probe={"recall": [1.] * 9})
                for step in (600, 1100)
            ]
        effects = pulse_contrasts(source, branches)
        self.assertEqual([(r["point"],r["step"]) for r in effects],
                         [("pulse_end",600)] * 2 + [("followup_end",1100)] * 2)
        self.assertAlmostEqual(effects[0]["relative_weight_norm"], 9.8 / 9.9 - 1)
        self.assertAlmostEqual(effects[-1]["scoring_margin_difference"], 4.4)

    def test_synthetic_plot_and_seed_interval(self):
        import json
        from unittest.mock import patch
        from v2 import class_writeup
        from v2.class_protocol import ORDINARY
        from v2.class_report import classification
        curves=[];events=[]
        for cls in CLASSES|ORDINARY:
            for seed in SEEDS:
                for scale in (1,4):
                    e=class_event(fixture([3]*7,[2]*7,[1]*3+[3]*4),0)
                    key=dict(class_name=cls,seed=seed,scale=scale)
                    events.append(dict(**key,status="complete",**e))
                    for step in (0,100,200):
                        curves.append(dict(**key,step=step,probe_recall=.75,score_recall=.5))
        result=classification(events)
        self.assertEqual(result["classes"]["MUC"]["joint_positive"],8)
        self.assertAlmostEqual(result["classes"]["MUC"]["ci95"][0],.025**(1/8))
        json.dumps(result,allow_nan=False)
        with TemporaryDirectory() as tmp,patch.object(class_writeup,"OUT",Path(tmp)):
            from matplotlib import use
            use("Agg")
            class_writeup.primary_figures(events,curves)
            self.assertEqual({p.name for p in Path(tmp).iterdir()},
                             {"paired-lags.pdf","paired-lags.png","recall-curves.pdf","recall-curves.png"})

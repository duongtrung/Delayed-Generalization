import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from v2.mucus_report import independent_decision, outcome
from v2.mucus_rules import CORE, DOSES, compare, coverage
from v2.mucus_study import assignment


def observation(step, train, control, score):
    def split(count):
        counts = [[0] * 9 for _ in range(9)]
        for i in range(9):
            counts[i][i] = 4
        counts[4][4], counts[4][0] = count, 4-count
        return dict(confusion=counts, balanced=(8+count/4)/9, accuracy=(32+count)/36,
                    mean_margin_by_class=[1.]*9)
    return dict(step=step, seconds=step/100, weight_norm=2.,
                probe=split(train), control=split(control), score=split(score))


def records(seeds):
    output = []
    for seed in seeds:
        for scale in (1,4):
            # Two independent triggers per scale. The no-alarm cells use the baseline.
            fork = 300 if seed in seeds[:2] else None
            for mult in DOSES:
                cost = 1200 if mult==1 or fork is None else 600
                output.append(dict(seed=seed, scale=scale, multiplier=mult, fork_step=fork,
                                   score_confirm=cost, restricted_steps=cost, horizon=3000,
                                   terminal_macro=.75, terminal_recall=.8))
    return output


class MucusPhase2(unittest.TestCase):
    def test_alarm_excludes_score_and_records_last_step(self):
        raw = [observation(i*100, v, 1, 4) for i,v in enumerate((2,2,3,3,3))]
        for r in raw:
            del r["score"]
        cell = dict(run_id="r", directory="mock",
                    config=dict(seed=311, scale=1, budget=400, every=100))
        with patch("v2.mucus_study.trajectory",return_value=raw):
            a = assignment(cell)
        self.assertEqual(a["alarm"],400)
        self.assertIsNone(a["fork_step"])
        self.assertIsNone(a["source_id"])
        raw.append(observation(500,3,0,2))
        cell["config"]["budget"]=500
        with patch("v2.mucus_study.trajectory",return_value=raw):
            self.assertEqual(assignment(cell)["source_id"],"r-u0400")

    def test_coverage_requires_distinct_pairs(self):
        grid = [dict(seed=s,scale=k,fork_step=None) for s in CORE for k in (1,4)]
        grid[0]["fork_step"]=grid[2]["fork_step"]=100
        self.assertEqual(coverage(grid,CORE),{"1":2,"4":0})
        with self.assertRaises(ValueError):
            coverage(grid[:-1]+[grid[0]],CORE)

    def test_confirmation_across_fork_and_censoring(self):
        base = [observation(i*100,3,0,g) for i,g in enumerate((2,3,3,0,0))]
        assigned = dict(seed=311, scale=1, run_id="r", source_id="s", alarm=200, fork_step=200)
        branch = [observation(300,3,0,3),observation(400,3,0,0)]
        for i, row in enumerate(branch):
            row["seconds"] = i+1.
        result = outcome(assigned,base,2,branch)
        self.assertEqual((result["score_onset"],result["score_confirm"],result["seconds_from_fork_to_confirmation"]),
                         (100,300,1.))
        branch[0] = observation(300,3,0,0)
        miss = outcome(assigned,base,5,branch)
        self.assertTrue(miss["censored"])
        self.assertEqual(miss["restricted_steps"],400)
        before = [observation(i*100,3,1,3) for i in range(5)]
        already = outcome(assigned,before,5,branch)
        self.assertEqual((already["score_confirm"],already["seconds_from_fork_to_confirmation"]),(200,0.))
        end_hit = outcome(assigned|dict(fork_step=None),[observation(i*100,3,0,v) for i,v in enumerate((0,0,3,3,3))],1,None)
        self.assertFalse(end_hit["censored"])
        self.assertEqual(end_hit["score_confirm"],end_hit["horizon"])

    def test_paired_gate_and_lost_target_at_horizon(self):
        seeds = (311,312,313,314)
        values = records(seeds)
        result = compare(values,seeds,True)
        self.assertEqual((result["gate"],result["selected_multiplier"]),("PASS",2))
        self.assertEqual(result["doses"][0]["equal_scale_improvement"],.25)
        independent_decision(values,result)
        self.assertEqual(compare(values,seeds,False)["gate"],"INCONCLUSIVE")
        for group in values:
            if group["seed"] in seeds[:2] and group["scale"]==4:
                group["fork_step"]=None
                group["score_confirm"]=group["restricted_steps"]=1200
        self.assertEqual(compare(values,seeds,True)["gate"],"INCONCLUSIVE")
        values = records(seeds)
        for r in values:
            if r["seed"]==311 and r["scale"]==4 and r["multiplier"]!=1:
                r["score_confirm"]=None
                r["restricted_steps"]=r["horizon"]
        result = compare(values,seeds,True)
        self.assertEqual(result["gate"],"STOP")
        self.assertFalse(result["doses"][0]["success_guard"])
        independent_decision(values,result)

    def test_decision_matches_both_historical_cases(self):
        from v2.class_study import read
        path=Path("results/path-class-replication/mechanism")
        with (path/"class-outcomes.csv").open() as f:
            source=list(csv.DictReader(f))
        reference=read(path/"decision.json")["classes"]
        for name in ("MUC","NORM"):
            group=[]
            for row in source:
                if row["class_name"]!=name:
                    continue
                item={k:int(row[k]) for k in ("seed","scale","multiplier","horizon","restricted_steps")}
                for k in ("score_confirm","fork_step"):
                    item[k]=int(row[k]) if row[k] else None
                item.update({k:float(row[k]) for k in ("terminal_macro","terminal_recall")})
                group.append(item)
            result=compare(group,(11,22,33),True)
            independent_decision(group,result)
            self.assertEqual(result["gate"],reference[name]["gate"])
            for dose, old in zip(result["doses"],reference[name]["doses"],strict=True):
                self.assertAlmostEqual(dose["equal_scale_improvement"],old["equal_scale_step_improvement"])

    def test_exact_improvement_cutoff_and_quality_guard(self):
        seeds = (311,312,313,314,315)
        grid = records(seeds)
        at_cutoff = compare(grid,seeds,True)
        self.assertEqual(at_cutoff["doses"][0]["equal_scale_improvement"],.2)
        self.assertEqual(at_cutoff["selected_multiplier"],2)
        for r in grid:
            if r["multiplier"]==2 and r["seed"] in seeds[:2]:
                r["terminal_macro"] -= .05
        one_eligible = compare(grid,seeds,True)
        self.assertEqual(one_eligible["selected_multiplier"],5)
        self.assertFalse(one_eligible["doses"][0]["quality_guard"])
        independent_decision(grid,one_eligible)

    def test_plot_encodes_untriggered_and_censored_cells(self):
        from v2 import mucus_writeup
        seeds=(311,312,313)
        delta=[dict(seed=s,scale=k,multiplier=d,fork_step=100 if s==311 else None,
                    updates_saved=-400 if s==311 else 0,pulse_confirm="" if s==311 else "900")
               for s in seeds for k in (1,4) for d in (2,5)]
        with TemporaryDirectory() as temp, patch.object(mucus_writeup,"OUT",Path(temp)):
            mucus_writeup.contrasts_plot({"seeds":seeds},delta)
            self.assertEqual({p.suffix for p in Path(temp).iterdir()},{".png",".pdf"})


if __name__ == "__main__":
    unittest.main()

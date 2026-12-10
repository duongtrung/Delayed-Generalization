"""Prospective enrollment and paired decision for the fresh mucus pulse cohort."""
from fractions import Fraction
from statistics import mean

import numpy as np


CORE = tuple(range(311, 323))
RESERVE = tuple(range(323, 331))
SCALES = (1, 4)
DOSES = (1, 2, 5)
MUCUS = 4
MIN_SOURCES = 2


def coverage(assignments, seeds):
    keys = [(a["seed"], a["scale"]) for a in assignments]
    if len(set(keys)) != len(keys) or set(keys) != {(s, k) for s in seeds for k in SCALES}:
        raise ValueError("Incomplete or duplicated assignment grid")
    return {str(k): sum(a["fork_step"] is not None for a in assignments if a["scale"] == k)
            for k in SCALES}


def compare(records, seeds, verified):
    """Cost ratios use every paired seed and treat a censored endpoint as its horizon."""
    indexed = {(r["seed"], r["scale"], r["multiplier"]): r for r in records}
    expected = {(s, k, d) for s in seeds for k in SCALES for d in DOSES}
    if len(indexed) != len(records) or set(indexed) != expected or len(set(seeds)) != len(seeds):
        raise ValueError("Incomplete or duplicated seed/scale/dose comparison")
    for seed in seeds:
        for scale in SCALES:
            triplet = [indexed[seed, scale, d] for d in DOSES]
            if len({(r["fork_step"], r["horizon"]) for r in triplet}) != 1:
                raise ValueError("Source or follow-up horizon differs within a matched triplet")
            for r in triplet:
                hit = r["score_confirm"]
                if hit is not None and not 0 <= hit <= r["horizon"]:
                    raise ValueError("Event outside follow-up")
                if r["restricted_steps"] != (r["horizon"] if hit is None else hit):
                    raise ValueError("Restricted cost disagrees with event and horizon")
    base_rows = [r for r in records if r["multiplier"] == 1]
    counts = coverage(base_rows, seeds)
    sufficient = min(counts.values()) >= MIN_SOURCES
    draws = np.random.default_rng(8031).integers(len(seeds), size=(20_000, len(seeds)))
    doses = []
    ranking = []
    for dose in DOSES[1:]:
        scale_results, improvements, sampled = [], [], []
        for scale in SCALES:
            base = [indexed[s, scale, 1] for s in seeds]
            arm = [indexed[s, scale, dose] for s in seeds]
            costs = np.asarray([[r["restricted_steps"] for r in group] for group in (base, arm)], dtype=np.int64)
            total = int(costs[0].sum())
            if total <= 0 or np.any(costs[0] <= 0):
                raise ValueError("Confirmed scoring cost must be positive for the registered grid")
            improvement = 1 - Fraction(int(costs[1].sum()), total)
            improvements.append(improvement)
            sampled.append(1 - costs[1][draws].sum(1) / costs[0][draws].sum(1))
            triggered = [i for i, r in enumerate(base) if r["fork_step"] is not None]
            base_hits, arm_hits = (sum(r["score_confirm"] is not None for r in group) for group in (base, arm))
            macro_delta = mean(y["terminal_macro"] - x["terminal_macro"] for x, y in zip(base, arm, strict=True))
            recall_delta = mean(y["terminal_recall"] - x["terminal_recall"] for x, y in zip(base, arm, strict=True))
            scale_results.append(dict(scale=scale, seeds=len(seeds), triggered=len(triggered),
                                      base_hits=base_hits, arm_hits=arm_hits,
                                      base_mean_steps=float(costs[0].mean()), arm_mean_steps=float(costs[1].mean()),
                                      mean_updates_saved=float((costs[0]-costs[1]).mean()),
                                      triggered_mean_updates_saved=(float((costs[0,triggered]-costs[1,triggered]).mean())
                                                                    if triggered else None),
                                      improvement=float(improvement), macro_difference=macro_delta,
                                      mucus_recall_difference=recall_delta))
        effect = mean(improvements)
        quality = all(r["macro_difference"] >= -.01 for r in scale_results)
        hits = all(r["arm_hits"] >= r["base_hits"] for r in scale_results)
        passes = verified and sufficient and min(improvements) > 0 and effect >= Fraction(1,5) and hits and quality
        if passes:
            ranking.append((effect, -dose))
        ci = np.percentile(np.mean(sampled, axis=0), [2.5, 97.5]).tolist()
        doses.append(dict(multiplier=dose, by_scale=scale_results, equal_scale_improvement=float(effect),
                          bootstrap_ci95=ci, success_guard=hits, quality_guard=quality, qualifies=passes))
    selected = -max(ranking)[1] if ranking else None
    gate = "PASS" if selected else ("STOP" if verified and sufficient else "INCONCLUSIVE")
    return dict(gate=gate, selected_multiplier=selected, seeds=list(seeds), coverage=counts,
                enough_sources=sufficient, exact_continuations=verified, doses=doses)

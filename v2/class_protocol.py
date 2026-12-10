"""Frozen discovery-replication endpoints and online-alarm definitions."""
from fractions import Fraction


SEEDS = tuple(range(211, 219))
CLASSES = {"MUC": 4, "NORM": 6}
ORDINARY = {"ADI": 0}
AGGREGATE_TARGET = 0.7882612165204428


def class_fractions(rows, split, class_id):
    values = []
    for row in rows:
        counts = row[split]["confusion"][class_id]
        values.append(Fraction(counts[class_id], sum(counts)))
    return values


def crossing(values, threshold, persistence):
    streak = 0
    for i, value in enumerate(values):
        streak = streak + 1 if value >= threshold else 0
        if streak == persistence:
            return i - persistence + 1, i
    return None


def class_event(rows, class_id, threshold=Fraction(3, 4), persistence=3):
    train = class_fractions(rows, "probe", class_id)
    score = class_fractions(rows, "score", class_id)
    fit = crossing(train, threshold, persistence)
    target = crossing(score, threshold, persistence)
    lag = rows[target[0]]["step"] - rows[fit[0]]["step"] if fit and target else None
    if lag is None:
        order = "train_only" if fit else "score_only" if target else "neither"
    else:
        order = "train_first" if lag > 0 else "score_first" if lag < 0 else "tie"
    def field(event, index, key):
        return rows[event[index]][key] if event else None
    return dict(train_onset=field(fit,0,"step"), train_confirm=field(fit,1,"step"),
                score_onset=field(target,0,"step"), score_confirm=field(target,1,"step"),
                train_confirm_seconds=field(fit,1,"seconds"), score_confirm_seconds=field(target,1,"seconds"),
                lag=lag, order=order, restricted_steps=field(target,1,"step") if target else rows[-1]["step"],
                train_stayed_above=min(train[fit[0]:target[0]+1])>=threshold if lag is not None and lag>0 else None,
                relative_lag=lag/rows[target[0]]["step"] if lag is not None and rows[target[0]]["step"] else None,
                final_train=float(train[-1]), final_score=float(score[-1]),
                final_retained=score[-1]>=threshold)


def class_alarm(rows, class_id):
    threshold=Fraction(3,4)
    train=class_fractions(rows,"probe",class_id)
    control=class_fractions(rows,"control",class_id)
    for i in range(2,len(rows)):
        if min(control[i-2:i+1])>=threshold:
            return None
        if min(train[i-2:i+1])>=threshold and max(control[i-1:i+1])<threshold:
            return rows[i]["step"]
    return None


def aggregate_alarm(rows):
    eligible_streak = 0
    for i in range(2,len(rows)):
        recent=rows[i-2:i+1]
        if min(r["control"]["balanced"] for r in recent)>=AGGREGATE_TARGET:
            return None
        if i<5:
            continue
        progress=(sum(r["control"]["balanced"] for r in recent)-
                  sum(r["control"]["balanced"] for r in rows[i-5:i-2]))/3
        gap=rows[i]["probe"]["accuracy"]-rows[i]["control"]["accuracy"]
        eligible=min(r["probe"]["accuracy"] for r in recent)>=.98 and gap>=.10 and -.01<=progress<=.01
        eligible_streak=eligible_streak+1 if eligible else 0
        if eligible_streak==2:
            return rows[i]["step"]
    return None


def paired_decision(records, seeds=SEEDS):
    expected={(seed,scale,cls) for seed in seeds for scale in (1,4) for cls in CLASSES}
    keyed={(r["seed"],r["scale"],r["class_name"]):r for r in records}
    if set(keyed)!=expected or len(records)!=len(expected):
        raise ValueError("Replication rows do not match the paired design")
    complete=all(r["status"]=="complete" for r in records)
    qualifying={}
    for cls in CLASSES:
        joint=[s for s in seeds if all(keyed[s,k,cls].get("order")=="train_first" for k in (1,4))]
        qualifying[cls]=dict(joint_seeds=joint,joint_positive=len(joint),assigned=len(seeds),
                             reproduced=complete and len(joint)>=6)
    passed=sum(r["reproduced"] for r in qualifying.values())
    return dict(gate=("INCONCLUSIVE" if not complete else {0:"STOP",1:"REVISE",2:"PASS"}[passed]),
                classes=qualifying,eligible_classes=[c for c,r in qualifying.items() if r["reproduced"]])

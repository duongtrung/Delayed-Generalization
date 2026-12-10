"""Recalculate the E1 decision from integer confusions without the event/report functions."""
import argparse
import csv
import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import median

from .data import digest
from .study import OUT, EXP
from .train import save_json


def rate(confusion, balanced):
    correct = [row[k] for k,row in enumerate(confusion)]
    support = [sum(row) for row in confusion]
    if balanced:
        return sum(Fraction(c,n) for c,n in zip(correct,support,strict=True))/len(support)
    return Fraction(sum(correct),sum(support))


def persistent_start(series, threshold):
    for i,window in enumerate(zip(series,series[1:],series[2:])):
        if min(window)>=threshold:
            return i
    return None


def independent_events(points, threshold, raw_threshold, informative, fit_threshold=Fraction(98,100)):
    scores=[rate(p["score"]["confusion"],True) for p in points]
    training=[rate(p["probe"]["confusion"],False) for p in points]
    raw=[rate(p["score"]["confusion"],False) for p in points]
    fit=persistent_start(training,fit_threshold)
    target=persistent_start(scores,threshold)
    raw_target=persistent_start(raw,raw_threshold)
    steps=[p["step"] for p in points]
    def at(i,offset=0):
        return steps[i+offset] if i is not None else None
    signed=steps[target]-steps[fit] if fit is not None and target is not None else None
    qualifies=False
    if (signed is not None and signed>=5*(steps[1]-steps[0])
            and signed*4>=steps[target] and informative):
        for i in range(fit,target-5):
            low,high=scores[i:i+3],scores[i+3:i+6]
            conditions=(min(training[i:i+6])>=fit_threshold,
                        max(low+high)-min(low+high)<=Fraction(5,100),
                        abs(sum(low)-sum(high))/3<=Fraction(1,100),
                        min(scores[target:target+3])-sum(high)/3>=Fraction(3,100))
            if all(conditions):
                qualifies=True
                break
    return dict(fit_onset=at(fit),fit_confirm=at(fit,2),target_onset=at(target),
                target_confirm=at(target,2),raw_target_confirm=at(raw_target,2),signed_delay=signed,
                restricted_steps=at(target,2) if target is not None else steps[-1],qualifies=qualifies)


def verify(group):
    manifest=json.loads((EXP/"manifest.json").read_text())
    assert digest("DELAYED_GENERALIZATION_RESEARCH_PROTOCOL.md")==digest("RESEARCH_PROTOCOL.md")==manifest["protocol_sha256"]
    assert digest(EXP/"DESIGN.md")==manifest["decision_rules_sha256"]
    for name in ("train.py","data.py","study.py","events.py"):
        assert digest(EXP/"source"/name)==digest(Path("v2")/name), name
    for line in (EXP/"source"/"SHA256SUMS").read_text().splitlines():
        checksum,name=line.split()
        assert digest(EXP/"source"/name)==checksum, name
    assert digest(OUT/"benchmark.json")==manifest["benchmark_sha256"]
    root=OUT/group
    data_audit=json.loads((OUT/"data-audit.json").read_text())
    with (root/"run-summary.csv").open() as f:
        summaries={r["run_id"]:r for r in csv.DictReader(f)}
    with (root/"sensitivity.csv").open() as f:
        sensitivity=list(csv.DictReader(f))
    expected_targets=json.loads((root/"targets.json").read_text())
    selected=[c for c in manifest["cells"] if c["batch_group"]==group]
    points={}
    for cell in selected:
        if summaries[cell["run_id"]]["status"]=="complete":
            points[cell["run_id"]]=[json.loads(p.read_text()) for p in sorted((Path(cell["directory"])/"observations").glob("*.json"))]
    audit_targets,results={},[]
    for ds in sorted({c["config"]["dataset"] for c in selected}):
        identity=data_audit[ds]["release"]
        cache=Path("data/v2-cache")/(ds+"_64")
        for name,value in identity["arrays_sha256"].items():
            assert digest(cache/name)==value
        assert digest(Path("data")/(ds+"_64.npz"),"md5")==identity["archive_md5"]
        refs=[c for c in selected if c["config"]["dataset"]==ds and c["config"]["scale"]==1 and c["run_id"] in points]
        if len(refs)!=3:
            continue
        e={}
        for field in ("accuracy","balanced"):
            per_seed=[]
            for c in refs:
                seq=[rate(p["score"]["confusion"],field=="balanced") for p in points[c["run_id"]]]
                per_seed.append(max(min(window) for window in zip(seq,seq[1:],seq[2:])))
            support=[sum(row) for row in points[refs[0]["run_id"]][0]["score"]["confusion"]]
            floor=Fraction(1,len(support)) if field=="balanced" else Fraction(max(support),sum(support))
            ref=median(per_seed);threshold=floor+Fraction(9,10)*(ref-floor)
            assert math.isclose(float(threshold),expected_targets[ds][field]["value"],abs_tol=1e-14,rel_tol=0)
            e[field]=(floor,ref,threshold)
        audit_targets[ds]={key:str(vals[2]) for key,vals in e.items()}
        informative=e["balanced"][1]-e["balanced"][0]>=Fraction(1,10)
        for c in (c for c in selected if c["config"]["dataset"]==ds and c["run_id"] in points):
            name=c["run_id"]
            values=independent_events(points[name],e["balanced"][2],e["accuracy"][2],informative)
            row=summaries[name]
            for key,actual in values.items():
                if key=="qualifies":
                    assert actual==(row["phenotype"]=="recoverable_delay"), name
                else:
                    expected=int(row[key]) if row[key] else None
                    assert actual==expected,(name,key,actual,expected)
            for s in (s for s in sensitivity if s["run_id"]==name):
                level,fit=Fraction(s["attainable_fraction"]),Fraction(s["fit_threshold"])
                b,a=e["balanced"],e["accuracy"]
                v=independent_events(points[name],b[0]+level*(b[1]-b[0]),a[0]+level*(a[1]-a[0]),informative,fit)
                assert v["qualifies"]==(s["phenotype"]=="recoverable_delay")
                for key in ("fit_confirm","target_confirm","signed_delay"):
                    assert v[key]==(int(s[key]) if s[key] else None)
            results.append(dict(run_id=name,**values))
    decision=json.loads((OUT/(group+"-decision.json")).read_text())
    for setting in decision["settings"]:
        matching={c["run_id"] for c in selected if (c["config"]["dataset"],c["config"]["scale"])==(setting["dataset"],setting["scale"])}
        assert sum(r["qualifies"] for r in results if r["run_id"] in matching)==setting["recoverable"]
    checksums=[]
    for cell in selected:
        directory=Path(cell["directory"])
        files=[p for p in directory.iterdir() if p.suffix in (".json",".jsonl",".npz")]
        files.extend((directory/"observations").glob("*.json"))
        files.extend((directory/"checkpoints").glob("*.pt"))
        checksums.extend(f"{digest(p)}  {p}" for p in sorted(files))
    checksum_file=root/"raw-sha256sums.txt"
    content="\n".join(checksums)+"\n"
    if checksum_file.exists() and checksum_file.read_text()!=content:
        raise ValueError("The archived E1 input or checkpoint files differ from their first post-run audit")
    if not checksum_file.exists():
        checksum_file.write_text(content)
    save_json(root/"independent-event-audit.json",dict(protocol_sha256=manifest["protocol_sha256"],
              benchmark_and_source_verified=True,train_val_cache_and_release_verified=True,
              checksummed_run_files=len(checksums),raw_checksum_index_sha256=digest(checksum_file),
              observations=sum(map(len,points.values())),exact_rational_targets=audit_targets,results=results))
    print(f"Verified {len(results)} primary events, {len(sensitivity)} sensitivities and the two release caches")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group",choices=("scarce","full"),default="scarce")
    verify(parser.parse_args().group)

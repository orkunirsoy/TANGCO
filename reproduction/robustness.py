"""Aggregate cascade sensitivity results without selecting instance anchors on test scores."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduction.effectiveness import ROOT, SYN, REAL, save, cells
from tangco.evaluation.intervals import counts, interval
from tangco.evaluation import ANCHORS, HEURISTICS, select

OUT = ROOT / "build/robustness"
CASES = ("betweenness","degree","residual","tntp","activsg","chicago075","chicago1","maxload")


def read(name):
    with (ROOT / "results/robustness" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def compute(choices_out=None, intervals_out=None):
    glob, inst = defaultdict(list), defaultdict(list)
    for records, dest in [(read("global"),glob), (read("instance"),inst)]:
        for r in records:
            dest[r["case"],r["network"]].append(r)
    expected = {(c,n) for c in CASES for n in (["chicago_road"] if c.startswith("chicago") else [*SYN,*REAL])}
    if set(glob)!=expected or set(inst)!=expected:
        raise ValueError("Incomplete robustness grid")
    ready = set()
    for case in CASES:
        present = {bool(row[field].strip())
                   for (setting, _), records in inst.items() if setting == case
                   for row in records for field in ("selection_auc", "anchor_validation_auc")}
        if present == {True}:
            ready.add(case)
        elif present != {False} or case not in {"betweenness", "degree", "residual"}:
            raise ValueError(f"Incomplete selection scores for {case}")
    raw = read("random_trained_maxload")
    attack = {(r["network"],r["anchor"],int(r["seed"])):float(r["auc"]) for r in raw}
    if len(attack)!=100 or len(raw)!=100:
        raise ValueError("Incorrect number of rescored allocations")
    # Freeze training, fallback and anchor choice before applying the targeted attack.
    _, choices = cells()
    frozen = defaultdict(list)
    for r in choices:
        if r["realization"] in ("","01") and r["load"]=="uniform" and r["budget"]==.75:
            frozen[r["network"]].append(r)
    results = []
    comparisons = defaultdict(list)
    for (case,net), rows in sorted(glob.items()):
        local = inst[case,net]
        if len(local)!=10 or {(r["anchor"],int(r["seed"])) for r in local}!={(a,i) for a in ANCHORS for i in range(5)}:
            raise ValueError((case,net))
        h = {r["candidate"]:float(r["report_auc"]) for r in rows if r["method"]=="heur"}
        if any(abs(float(r[b])-h[b])>1e-10 for r in local for b in HEURISTICS):
            raise ValueError("Heuristic AUCs do not match")
        scored = case in ready
        candidates = []
        for r in local:
            if scored:
                candidates.append(dict(method="instance",seed=r["seed"],candidate=r["anchor"],
                                       selection_auc=r["selection_auc"],report_auc=r["auc"],
                                       validation_auc=r["best_val_auc"],
                                       anchor_validation_auc=r["anchor_validation_auc"]))
        methods = ("global","instance") if scored else ("global",)
        values, audit = select(rows+candidates,methods,with_tlr=False)
        values.setdefault("instance","")
        if choices_out is not None:
            for method,seed,pick,used,auc in audit:
                choices_out.append(dict(case=case,network=net,method=method,seed=seed,
                                        candidate=pick,fallback=used,auc=auc))
        result = dict(case=case, network=net, heuristic=audit[0][2], **values,
                      global_delta=values["global"]-values["heur"])
        samples = {m:[x[-1] for x in audit if x[0] == m] for m in methods}
        for a in ANCHORS:
            samples["instance_"+a] = [float(r["auc"]) for r in local if r["anchor"]==a]
        result["random_trained"] = ""
        if case=="maxload":
            samples["random_trained"] = [h[r["anchor"]] if r["fallback"] else
                attack[net,r["anchor"],r["seed"]] for r in frozen[net]]
        for method, sample in samples.items():
            result[method] = mean(sample)
            ci = interval(sample, result["heur"])
            comparisons[case, method].append(ci)
            if intervals_out is not None:
                intervals_out.append(dict(case=case, network=net, method=method, **ci))
        results.append(result)
    summary = []
    for case in CASES:
        group = [r for r in results if r["case"]==case]
        metrics = ["global","instance_uniform","instance_lrfsa"]
        if group[0]["instance"] != "":
            metrics.append("instance")
        if case=="maxload":
            metrics.append("random_trained")
        for method in metrics:
            delta = [r[method]-r["heur"] for r in group]
            summary.append(dict(case=case,method=method,n=len(group),
                                mean_heur=mean(r["heur"] for r in group),
                                mean_auc=mean(r[method] for r in group),mean_delta=mean(delta),
                                **counts(comparisons[case, method])))
    return results,summary


if __name__=="__main__":
    audit=[]
    intervals = []
    results,summary=compute(audit, intervals)
    save("intervals", intervals, OUT)
    save("choices",audit,OUT)
    save("networks",results,OUT)
    save("summary",summary,OUT)
    for r in summary:
        print(r["case"], r["method"], f'{r["mean_delta"]:+.5f}', r["wins"],r["inconclusive"],r["losses"])

    labels = ["Betweenness loads","Degree split","Residual capacity split",
              "TNTP traffic loads","ACTIVSg demand","Chicago traffic, 0.75",
              "Chicago traffic, 1.0","Highest load first"]
    lines = [r"\begin{tabular}{@{}lrrrr@{}}\toprule",
             r"Setting & $n$ & Heur.* & Global & Instance \\",
             r"\midrule"]
    for case, label in zip(CASES, labels):
        group = [r for r in summary if r["case"]==case]
        scores = {r["method"]:r["mean_auc"] for r in group}
        vals = [group[0]["mean_heur"]] + [scores.get(k) for k in
                ("global","instance")]
        fields = [label,str(group[0]["n"])] + ["" if x is None else f"{x:.4f}" for x in vals]
        lines.append(" & ".join(fields) + r" \\")
    lines.append(r"\bottomrule\end{tabular}")
    (OUT/"robustness.tex").write_text("\n".join(lines)+"\n")


    attack, = [r for r in summary if r["method"]=="random_trained"]
    trained, = [r for r in summary if r["case"]=="maxload" and r["method"]=="instance"]
    def record(r):
        return f'{r["mean_auc"]:.4f} ({r["wins"]}/{r["inconclusive"]}/{r["losses"]})'
    (OUT/"maxload.tex").write_text(
        r"Highest-load attack, mean AUC (wins/inconclusive/losses by 95\% CI against Heur.*): "
        + record(attack) + " with allocations frozen after random-failure training, "
        + record(trained) + " after targeted training.")

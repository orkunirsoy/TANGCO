"""Single anchors, free vectors, transferred PLA and training sensitivity."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tangco.evaluation import ANCHORS, SEEDS, fallback, select
from tangco.evaluation.intervals import counts, interval

OUT = ROOT / "build/comparisons"
FIELDS = ("network", "realization", "load", "budget", "load_seed")


def read(name):
    with (ROOT / "results" / (name + ".csv")).open() as f:
        yield from csv.DictReader(f)


def samples(rows, method, heur):
    """Return seed scores for each anchor and for independent selection."""
    _, audit = select(heur + rows, (method,), with_tlr=False)
    fixed = {r["candidate"]: float(r["report_auc"]) for r in heur}
    by_key = {(r["candidate"], int(r["seed"])): r for r in rows}
    result = {"selected": [x[-1] for x in audit[1:]]}
    for a in ANCHORS:
        candidates = [by_key[a, i] for i in range(SEEDS[method])]
        result[a] = [fixed[a] if fallback(r) else float(r["report_auc"]) for r in candidates]
    return result, audit


def evaluate():
    groups = defaultdict(lambda: defaultdict(list))
    for name in ("effectiveness/scores", "comparisons/free_vector",
                 "comparisons/sensitivity", "comparisons/pretrained_pla",
                 "transfer/global", "rules/pla"):
        for r in read(name):
            if name in ("transfer/global", "rules/pla"):
                if r["realization"]:
                    continue
                r.update(method="global" if name == "transfer/global" else "rule")
            r.setdefault("validation_auc", "")
            r.setdefault("anchor_validation_auc", "")
            groups[tuple(r[k] for k in FIELDS)][r["method"]].append(r)
    if len(groups) != 495:
        raise ValueError("Expected 495 benchmark conditions")
    comparisons, choices = [], []
    for key, methods in sorted(groups.items()):
        cell = dict(zip(FIELDS, key))
        _, rid, load, budget, _ = key
        expected = {"heur", "instance"}
        if not rid:
            expected.update(("pretrained_pla", "global", "rule"))
        if rid in ("", "01") and float(budget) == .75 and load in ("uniform", "pareto"):
            expected.update(("cmaes", "nognn"))
            if load == "uniform":
                expected.update(("fixed_grid", "one_round"))
        if methods.keys() != expected:
            raise ValueError((key, methods.keys(), expected))
        scores = {}
        for method in sorted(expected - {"heur"}):
            scores[method], audit = samples(methods[method], method, methods["heur"])
            for _, seed, winner, used, auc in audit[1:]:
                choices.append(dict(**cell, method=method, seed=seed, winner=winner,
                                    fallback=used, report_auc=auc))
        heuristic = audit[0][-1]
        for method, variants in scores.items():
            if method in ("global", "rule"):
                continue
            for mode, values in variants.items():
                refs = {"heur": heuristic}
                if method != "instance":
                    refs["instance"] = scores["instance"][mode]
                if method == "pretrained_pla":
                    refs.update(global_model=scores["global"][mode], pla=scores["rule"][mode])
                for ref, baseline in refs.items():
                    comparisons.append(dict(**cell, method=method, mode=mode, reference=ref,
                                            auc=mean(values), reference_auc=heuristic if ref == "heur" else mean(baseline),
                                            **interval(values, baseline)))
    return comparisons, choices


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        scope = "synthetic" if r["realization"] else "real"
        groups[scope, r["method"], r["mode"], r["reference"]].append(r)
    for (scope, method, mode, ref), group in sorted(groups.items()):
        yield dict(scope=scope, method=method, mode=mode, reference=ref, cases=len(group),
                   mean_delta=mean(x["delta"] for x in group), **counts(group))


if __name__ == "__main__":
    data, audit = evaluate()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("cells", data), ("choices", audit), ("summary", list(summarize(data)))):
        with (OUT / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

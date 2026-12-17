"""Fixed-anchor depth ablation with own load and degree as node inputs."""
import csv
import sys
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduction.effectiveness import ROOT, REAL, SYN, save
from tangco.evaluation import ANCHORS, fallback

OUT = ROOT / "build/depth"
NETWORKS = {**SYN, **REAL}
LOADS = ("uniform", "pareto")


def read(name):
    with (ROOT / "results" / name / "scores.csv").open() as f:
        return list(csv.DictReader(f))


def compute(records=None):
    baseline = {(x["network"], x["load"], x["candidate"]): x
                for x in read("effectiveness") if x["method"] == "heur"
                and float(x["budget"]) == .75 and x["realization"] in ("", "01")}
    groups = defaultdict(dict)
    decisions = []
    for x in read("depth") if records is None else records:
        n, load, anchor = x["network"], x["load"], x["anchor"]
        ref = baseline[n, load, anchor]
        if any(ref[k] != x[k] for k in ("budget", "realization", "load_seed")):
            raise ValueError("Depth and benchmark targets differ")
        for field in ("validation_auc", "anchor_validation_auc", "report_auc"):
            if not isfinite(float(x[field])) or not 0 <= float(x[field]) <= 1:
                raise ValueError(field)
        key = n, load, anchor, int(x["depth"])
        seed = int(x["seed"])
        if seed in groups[key]:
            raise ValueError("Duplicate seed")
        use_anchor = fallback(dict(x, method="instance"))
        auc = float(ref["report_auc"] if use_anchor else x["report_auc"])
        groups[key][seed] = auc
        decisions.append(dict(**x, fallback=use_anchor, auc=auc))
    tables = []
    for anchor in ANCHORS:
        for load in LOADS:
            for n in NETWORKS:
                row = dict(anchor=anchor, load=load, network=n,
                           anchor_auc=float(baseline[n, load, anchor]["report_auc"]))
                for depth in range(6):
                    seeds = groups[n, load, anchor, depth]
                    if set(seeds) != set(range(5)):
                        raise ValueError(f"Incomplete seeds for {n} {load} {anchor} K={depth}")
                    row[f"K{depth}"] = mean(seeds.values())
                tables.append(row)
    if len(groups) != 240:
        raise ValueError("Unexpected depth conditions")
    return tables, decisions


def latex(rows):
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}\toprule",
             r"Network & Anchor & $K=0$ & $K=1$ & $K=2$ & $K=3$ & $K=4$ & $K=5$ \\"]
    for load in LOADS:
        lines.append(r"\midrule\multicolumn{8}{@{}l}{\textit{" + load.title() + r" loads}} \\")
        for row in rows:
            if row["load"] == load:
                values = [row["anchor_auc"]] + [row[f"K{i}"] for i in range(6)]
                lines.append(" & ".join([NETWORKS[row["network"]]] +
                                        [f"{v:.4f}" for v in values]) + r" \\")
    lines.append(r"\bottomrule\end{tabular}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    tables, audit = compute()
    save("decisions", audit, OUT)
    save("summary", tables, OUT)
    for anchor in ANCHORS:
        rows = [x for x in tables if x["anchor"] == anchor]
        (OUT / (anchor + ".tex")).write_text(latex(rows))

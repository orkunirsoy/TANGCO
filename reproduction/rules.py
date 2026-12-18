"""RQ5. Describe selected allocations and compare rules on matched graphs."""
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduction.effectiveness import ROOT, SYN, REAL, LOADS, BUDGETS, cells, save
from reproduction.transfer import key, read
from tangco.evaluation.intervals import counts, interval
from tangco.evaluation import ANCHORS, HEURISTICS, fallback, select

OUT = ROOT / "build/rules"
PAIR = ("uniform", "pareto")


def compare(intervals_out=None, breakdown=None):
    groups = defaultdict(list)
    pla = {(n, "01" if n in SYN else "", l, b)
           for n in (*SYN, *REAL) for l in LOADS for b in BUDGETS}
    tlr = {(n, r, l, .75) for n in (*SYN, *REAL) for l in PAIR
           for r in (("01", "09", "10") if n in SYN else ("",))}
    for row in read("effectiveness/scores"):
        if key(row) in pla | tlr:
            groups[key(row)].append(row)
    for name, method, expected in [
        ("transfer/global", "global", (pla | tlr) - {x for x in pla if x[1]}),
        ("rules/global_r01", "global", {x for x in pla if x[1]}),
        ("rules/pla", "rule", pla), ("rules/tlr", "tlr", tlr)
    ]:
        data = read(name)
        if name == "transfer/global":
            data = [x for x in data if key(x) in expected]
        if {key(x) for x in data} != expected:
            raise ValueError(name)
        for row in data:
            if method == "tlr":
                row.update(seed="", candidate="fixed", selection_auc="")
            row.update(method=method, validation_auc="", anchor_validation_auc="")
            groups[key(row)].append(row)
    scores, params = [], []
    for target, rows in sorted(groups.items()):
        n, r, l, b = target
        if len({x["load_seed"] for x in rows}) != 1:
            raise ValueError(target)
        methods = ("global", "instance") + (("rule",) if target in pla else ())
        result, audit = select(rows, methods, with_tlr=target in tlr)
        if breakdown is not None and target in pla and target in tlr:
            heur = {x["candidate"]: float(x["report_auc"]) for x in rows if x["method"] == "heur"}
            values = {("heur", a): heur[a] for a in HEURISTICS}
            values["tlr", "fixed"] = result["tlr"]
            for method in methods:
                for a in ANCHORS:
                    values[method, a] = mean(
                        heur[a] if fallback(x) else float(x["report_auc"])
                        for x in rows if x["method"] == method and x["candidate"] == a)
            breakdown[l, n] = values
        ident = dict(network=n, realization=r, load=l, budget=b)
        if intervals_out is not None:
            samples = {"heur":result["heur"]}
            for method in methods:
                samples["pla" if method == "rule" else method] = [x[-1] for x in audit if x[0] == method]
            if target in tlr:
                samples["tlr"] = result["tlr"]
            for rule in ("pla", "tlr"):
                if rule in samples:
                    for other in ("heur", "global", "instance"):
                        intervals_out.append(dict(**ident, rule=rule, reference=other,
                                                  **interval(samples[rule], samples[other])))
        scores.append(dict(**ident, heur=result["heur"], **{"global": result["global"]},
                           tlr=result.get("tlr", ""), pla=result.get("rule", ""),
                           instance=result["instance"]))
        for method, seed, band, _, auc in audit:
            if method == "rule":
                winner, = [x for x in rows if x["method"] == method and
                           x["candidate"] == band and int(x["seed"]) == seed]
                params.append(dict(**ident, seed=seed, band=band, auc=auc,
                                   **{k:winner[k] for k in ("alpha","beta","gamma","a","b","c")}))
    return scores, params


def nested(row):
    """OLS with an intercept from centered cross products, response first."""
    gram = np.array([[float(row[f"g{min(i,j)}{max(i,j)}"]) for j in range(5)]
                     for i in range(5)])
    if not np.isfinite(gram).all() or gram[0, 0] <= 1e-12:
        raise ValueError("Invalid moments or constant allocation")
    fits = {}
    for end, name in enumerate(("risk", "degree", "load_added", "core"), 2):
        xy = gram[1:end, 0]
        coef = np.linalg.lstsq(gram[1:end, 1:end], xy, rcond=None)[0]
        fits[name] = float(xy @ coef / gram[0, 0])
    return fits


def fits():
    _, choices = cells()
    def identity(x):
        return x["network"], x["realization"], x["load"], int(x["seed"]), x["anchor"]
    expected = {identity(x) for x in choices if x["budget"] == .75
                and x["load"] in PAIR and not x["fallback"]}
    moments = read("rules/moments")
    if len(moments) != len(expected) or set(map(identity, moments)) != expected:
        raise ValueError("Allocation records differ from benchmark selection")
    graphs = defaultdict(list)
    for row in moments:
        graphs[identity(row)[:3]].append(nested(row))
    summary = []
    for load in PAIR:
        for net in (*SYN, *REAL):
            group = [v for (n, _, l), v in graphs.items() if (n, l) == (net, load)]
            summary.append(dict(network=net, load=load, graphs=len(group),
                                fits=sum(map(len, group)),
                                **{name:mean(mean(f[name] for f in graph) for graph in group)
                                   for name in group[0][0]}))
    return summary


def comparisons(scores, intervals):
    for rule in ("tlr", "pla"):
        groups = {"real": ("",), "synthetic": ("01",)}
        if rule == "tlr":
            # Keep the original synthetic comparison on the transfer test graphs.
            groups.update(synthetic=("09", "10"), synthetic_r01=("01",))
        for target, realizations in groups.items():
            group = [r for r in scores if r["realization"] in realizations and r[rule] != ""]
            for other in ("heur", "global", "instance"):
                delta = [r[rule] - r[other] for r in group]
                yield dict(rule=rule, target=target, reference=other, n=len(delta),
                           mean_auc=mean(r[rule] for r in group),
                           reference_auc=mean(r[other] for r in group),
                           mean_delta=mean(delta),
                           **counts([r for r in intervals if r["realization"] in realizations
                                     and r["rule"] == rule and r["reference"] == other]))


def anchor_table(breakdown):
    networks = {**SYN, **REAL}
    lines = [r"""\begin{table*}[t]
\centering
\caption{\textbf{AUC by network and initialization at $b=0.75$.} We use realization 01 of each synthetic family. We report one score per heuristic and one fitted T-LR rule per network and load. For each variant we average three seeds for TANGCO\textsuperscript{pre} and five for TANGCO and PLA before candidate selection. PLA starts from either a balanced mixture of normalized local risk, degree and load (equal weights) or the LR-FSA allocation.}
\label{tab:anchor_breakdown}
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrr@{}}
\toprule
& & \multicolumn{5}{c}{Synthetic families} & \multicolumn{5}{c}{Real network topologies}\\
\cmidrule(lr){3-7}\cmidrule(lr){8-12}
Method & Variant & """ + " & ".join(networks.values()) + r"\\"]
    sections = [
        ("heur", "Heuristic", HEURISTICS, ("Equal", "Degree", "Load", "LR-FSA")),
        ("global", r"TANGCO\textsuperscript{pre}", ANCHORS, ("Equal", "LR-FSA")),
        ("instance", "TANGCO", ANCHORS, ("Equal", "LR-FSA")),
        ("tlr", "T-LR", ("fixed",), ("---",)),
        ("rule", "PLA", ANCHORS, ("Balanced", "LR-FSA")),
    ]
    for load in PAIR:
        lines.append(r"\midrule\multicolumn{12}{@{}l}{\textit{" + load.title() + r" loads}}\\")
        for method, label, candidates, variants in sections:
            if method != "heur":
                lines.append(r"\addlinespace[3pt]")
            for candidate, variant in zip(candidates, variants):
                values = [f"{breakdown[load, n][method, candidate]:.4f}".removeprefix("0")
                          for n in networks]
                lines.append(" & ".join([label, variant, *values]) + r"\\")
                label = ""
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def preview(scores, summary):
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
             r"Network & Heur.* & Global & T-LR & PLA & Instance \\"]
    for load in PAIR:
        lines.append(r"\midrule\multicolumn{6}{l}{" + load.title() + r" loads} \\")
        for net, label in REAL.items():
            row, = [r for r in scores if r["network"] == net and r["load"] == load
                    and r["budget"] == .75]
            lines.append(" & ".join([label] + [f"{row[m]:.4f}" for m in
                         ("heur","global","tlr","pla","instance")]) + r" \\")
    lines.append(r"\bottomrule\end{tabular}")
    (OUT / "comparison.tex").write_text("\n".join(lines) + "\n")
    lines = [r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule",
             r"&\multicolumn{4}{c}{Uniform loads}&\multicolumn{4}{c}{Pareto loads}\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Network & Risk & +Degree & +Load & +Core & Risk & +Degree & +Load & +Core\\\midrule"]
    for net, label in {**SYN, **REAL}.items():
        values = [f"{r[k]:.3f}" for r in summary if r["network"] == net
                  for k in ("risk","degree","load_added","core")]
        lines.append(" & ".join([label] + values) + r" \\")
    lines.append(r"\bottomrule\end{tabular}")
    (OUT / "fits.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    intervals = []
    breakdown = {}
    scores, params = compare(intervals, breakdown)
    save("intervals", intervals, OUT)
    summary = fits()
    save("comparison", scores, OUT)
    save("summary", list(comparisons(scores, intervals)), OUT)
    save("selected_pla", params, OUT)
    save("fits", summary, OUT)
    preview(scores, summary)
    (OUT / "table_anchors.tex").write_text(anchor_table(breakdown))

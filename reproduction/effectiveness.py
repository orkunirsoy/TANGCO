"""Table 1 and Figure 4 from paired, independently selected allocations."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev, pstdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tangco.evaluation import ANCHORS, fallback, select

OUT = ROOT / "build" / "effectiveness"
SYN = dict(er="ER", powerlaw_cm="PowL", clustered_powerlaw_cm="ClusPowL",
           core_periphery_dcsbm="CorPer", random_geometric="RandGeo")
REAL = dict(us_power="US grid", oregon_as="Oregon AS", chicago_road="Chicago",
            openflights="OpenFlights", rocketfuel_as1221="AS1221")
LOADS = ("uniform", "pareto", "bimodal")
BUDGETS = (0.5, 0.75, 1.0)
BARS = ("uniform", "degree", "load_rule", "lrfsa", "gnn_uniform", "gnn_lrfsa")


def save(name, rows, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cells():
    groups = defaultdict(list)
    with (ROOT / "results/effectiveness/scores.csv").open() as f:
        for r in csv.DictReader(f):
            groups[r["network"], r["realization"], r["load"], float(r["budget"])].append(r)
    expected = {(n, i, l, b) for n in (*SYN, *REAL) for l in LOADS for b in BUDGETS
                for i in ([f"{j:02d}" for j in range(1, 11)] if n in SYN else [""])}
    if set(groups) != expected:
        raise ValueError("Missing or unexpected benchmark conditions")
    results, decisions = [], []
    for (net, rid, load, budget), rows in sorted(groups.items()):
        if len({r["load_seed"] for r in rows}) != 1:
            raise ValueError("Mismatched loads")
        scores, audit = select(rows, ("instance",), with_tlr=False)
        ident = dict(network=net, realization=rid, load=load, budget=budget)
        h = {r["candidate"]: float(r["report_auc"]) for r in rows if r["method"] == "heur"}
        h["load_rule"] = h.pop("load")
        for _, seed, anchor, used, auc in audit[1:]:
            decisions.append(dict(**ident, seed=seed, anchor=anchor, fallback=used, auc=auc))
        bars = {"gnn_" + a: mean(h[a] if fallback(r) else float(r["report_auc"])
                                for r in rows if r["method"] == "instance" and r["candidate"] == a)
                for a in ANCHORS}
        delta = scores["instance"] - scores["heur"]
        # Two-sided 95% t interval over the five independent training seeds (df=4).
        radius = 2.7764451052 * stdev(x[-1] for x in audit[1:]) / 5**0.5
        results.append(dict(**ident, heuristic=audit[0][2], **scores, delta=delta,
                            gain_pct=100*delta/scores["heur"], lower=delta-radius,
                            upper=delta+radius, **h, **bars))
    return results, decisions


def tables(data):
    groups = defaultdict(list)
    for r in data:
        groups[r["network"], r["load"], r["budget"]].append(r)
    summary, bars = [], []
    for (n,l,b), group in groups.items():
        summary.append(dict(network=n, load=l, budget=b, graphs=len(group),
                            **{k:mean(r[k] for r in group) for k in ("heur","instance","delta","gain_pct")}))
    for n in (*SYN,"us_power","oregon_as"):
        group = groups[n,"uniform",0.75]
        for m in BARS:
            vals = [r[m] for r in group]
            bars.append(dict(network=n, method=m, auc=mean(vals), sd=pstdev(vals) if n in SYN else ""))
    return summary, bars


def latex(summary):
    pct = {(r["network"],r["load"],r["budget"]):r["gain_pct"] for r in summary}
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}\toprule"]
    for names in [SYN, REAL]:
        lines.append("Load & $b$ & " + " & ".join(names.values()) + r" \\")
        for load in LOADS:
            lines.append(r"\midrule")
            for b in BUDGETS:
                gains = [pct[n,load,b] for n in names]
                numbers = [f"{g:+.1f}" if abs(g)>=.05 else "0.0" for g in gains]
                lines.append(" & ".join([load.title() if b==.5 else "",str(b),*numbers])+r" \\")
        lines.append(r"\bottomrule" if names is REAL else r"\midrule")
    (OUT/"table_1.tex").write_text("\n".join(lines+[r"\end{tabular}"])+"\n")


def plot(bars):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(1,7,figsize=(14,2.85))
    names = {**SYN,**REAL}
    labels = ["Equal space","Degree","Load","LR-FSA","TANGCO (Equal space)","TANGCO (LR-FSA)"]
    colors = ["#85929b","#c68644","#9776b4","#638659","#2166ac","#00705a"]
    for ax,n in zip(axes,list(names)[:7]):
        group = [r for r in bars if r["network"] == n]
        for j,r in enumerate(group):
            ax.bar(j,r["auc"],color=colors[j],label=labels[j],
                   yerr=r["sd"] if n in SYN else None,capsize=2,error_kw={"lw":.85})
        ax.set_title(names[n] + ("*" if n in REAL else ""),fontsize=11)
        ax.set_xticks([])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.24)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("AUC")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=6,frameon=False)
    fig.subplots_adjust(left=.048,right=.995,bottom=.17,top=.87,wspace=.39)
    fig.savefig(OUT/"figure_4.pdf")
    plt.close(fig)


if __name__ == "__main__":
    data, choices = cells()
    summary, bars = tables(data)
    for name, rows in [("cells",data),("choices",choices),("table_1",summary),("figure_4",bars)]:
        save(name,rows)
    latex(summary)
    plot(bars)
    for labels in SYN, REAL:
        group = [r for r in data if r["network"] in labels]
        print(len(group), "cases,", sum(r["delta"]>1e-12 for r in group), "wins,",
              sum(r["lower"]>1e-12 for r in group), "intervals above zero")

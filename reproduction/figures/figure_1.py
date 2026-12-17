"""Rebuild the three panels of Figure 1 from the published scores and timings."""
import csv
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tangco.evaluation import select

DATA = ROOT / "results" / "figure1"
OUT = ROOT / "build" / "figure1"
NETWORKS = {"us_power": "US grid", "oregon_as": "Oregon AS", "chicago_road": "Chicago",
            "openflights": "OpenFlights", "rocketfuel_as1221": "AS1221"}
LOADS = ("uniform", "pareto")
METHODS = ("heur", "global", "rule", "instance")


def rows(name):
    with (DATA / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def save(name, header, records):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(records)


def evaluate():
    scores = rows("scores")
    values, audit = {}, []
    for load in LOADS:
        for net in NETWORKS:
            group = [r for r in scores if (r["load"], r["network"]) == (load, net)]
            if len({r["load_seed"] for r in group}) != 1:
                raise ValueError((load, net))
            values[load, net], decisions = select(group)
            audit.extend((load, net, *d) for d in decisions)
    return values, audit

def table(values):
    lines = [r"\begin{tabular}{@{}lcccc@{}}\toprule",
             r"Network & Heur.* & \methodpre & PLA & \method \\"]
    for load in LOADS:
        lines.append(r"\midrule\multicolumn{5}{l}{\textit{" + load.title() + r" load}} \\")
        for net, name in NETWORKS.items():
            auc = [values[load, net][m] for m in METHODS]
            entries = [r"\textbf{" + f"{v:.3f}" + "}" if v == max(auc) else f"{v:.3f}" for v in auc]
            lines.append(" & ".join([name] + entries) + r" \\")
    lines.append(r"\bottomrule\end{tabular}")
    (OUT / "figure_1a.tex").write_text("\n".join(lines) + "\n")


def deployment(values):
    timing = rows("seconds")
    if sorted((r["load"], r["network"]) for r in timing) != sorted(values):
        raise ValueError("Timing and AUC cases differ")
    return [(load, method,
             mean(float(r[method]) for r in timing if r["load"] == load),
             mean(values[load, net][method] for net in NETWORKS))
            for load in LOADS for method in (*METHODS, "tlr")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    values, audit = evaluate()
    table(values)
    save("choices", ["load", "network", "method", "seed", "candidate", "fallback", "auc"], audit)
    save("figure_1a", ["load", "network", *METHODS],
         [(*key, *(v[m] for m in METHODS)) for key, v in values.items()])
    points = deployment(values)
    save("figure_1b", ["load", "method", "mean_seconds", "mean_auc"], points)
    plot(points)


def plot(points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 12,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    def panel():
        fig, ax = plt.subplots(figsize=(4.65, 4.3))
        fig.subplots_adjust(left=.21, right=.96, bottom=.16, top=.96)
        ax.set_xscale("log")
        ax.grid(axis="y", alpha=.26)
        ax.set_axisbelow(True)
        return fig, ax

    fig, ax = panel()
    labels = {"global": ("TANGCO$^{pre}$", "#006a9c", "D"),
              "heur": ("Heur.*", "#465563", "s"), "rule": ("PLA", "#ae4700", "^"),
              "instance": ("TANGCO", "#00705a", "o"), "tlr": ("T-LR", "#734b98", "P")}
    for load, method, seconds, auc in points:
        if load != "uniform":
            continue
        text, color, marker = labels[method]
        ax.scatter(seconds, auc, marker=marker, color=color, s=74)
        left = seconds > 30
        ax.annotate(text, (seconds, auc), xytext=(-9 if left else 9, 0),
                    textcoords="offset points", ha="right" if left else "left",
                    va="center", color=color)
    ax.set(xlim=(1, 1600), ylim=(.095, .225), xlabel="Time to selected allocation",
           ylabel="Mean AUC (5 real networks)")
    ax.set_xticks([1, 10, 60, 600], ["1 s", "10 s", "1 min", "10 min"])
    fig.savefig(OUT / "figure_1b.pdf")
    plt.close(fig)

    fig, ax = panel()
    data = rows("scaling")
    for r in data:
        r["minutes"] = float(r["median_seconds"]) * 200 / 60
    save("figure_1c", ["graph", "nodes", "estimated_minutes"],
         [(r["graph"], r["nodes"], r["minutes"]) for r in data])
    for family, label, color, marker in [
            ("er", "ER", "#006a9c", "o"), ("powerlaw_cm", "PowL", "#734b98", "s"),
            ("random_geometric", "RandGeo", "#ae4700", "^")]:
        series = sorted((int(r["nodes"]), r["minutes"]) for r in data if r["family"] == family)
        x, y = zip(*series)
        print(f"{label} log-log slope: {np.polyfit(np.log(x), np.log(y), 1)[0]:.3f}")
        ax.plot(x, y, label=label, color=color, marker=marker)
    real = {r["graph"]: r for r in data if r["family"] == "real"}
    for marker, (net, name) in zip("DvX*p", NETWORKS.items()):
        r = real[net]
        ax.scatter(int(r["nodes"]), r["minutes"], color="black", marker=marker,
                   label=name, s=58, zorder=4)
    ax.set(yscale="log", xlim=(2100, 49000), ylim=(.39, 110),
           xlabel="Number of nodes", ylabel="Estimated training time (min)")
    ax.set_xticks([2500,5000,10000,20000,40000], ["2.5k","5k","10k","20k","40k"])
    ax.minorticks_off()
    ticks = [.5, 1, 2, 5, 10, 20, 50, 100]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.legend(loc="upper left", ncol=2, fontsize=10, handlelength=1.1, columnspacing=.6,
              handletextpad=.4, frameon=False)
    fig.savefig(OUT / "figure_1c.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

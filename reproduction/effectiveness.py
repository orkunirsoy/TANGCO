"""Table 1 and Figure 4 from paired, independently selected allocations."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tangco.evaluation.intervals import counts, interval
from tangco.evaluation import ANCHORS, fallback, select

OUT = ROOT / "build" / "effectiveness"
SYN = dict(
    er="ER",
    powerlaw_cm="PowL",
    clustered_powerlaw_cm="ClusPowL",
    core_periphery_dcsbm="CorPer",
    random_geometric="RandGeo",
)
REAL = dict(
    us_power="US grid",
    oregon_as="Oregon AS",
    chicago_road="Chicago",
    openflights="OpenFlights",
    rocketfuel_as1221="AS1221",
)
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
            groups[
                r["network"], r["realization"], r["load"], float(r["budget"])
            ].append(r)
    expected = {
        (n, i, l, b)
        for n in (*SYN, *REAL)
        for l in LOADS
        for b in BUDGETS
        for i in ([f"{j:02d}" for j in range(1, 11)] if n in SYN else [""])
    }
    if set(groups) != expected:
        raise ValueError("Missing or unexpected benchmark conditions")
    results, decisions = [], []
    for (net, rid, load, budget), rows in sorted(groups.items()):
        if len({r["load_seed"] for r in rows}) != 1:
            raise ValueError("Mismatched loads")
        scores, audit = select(rows, ("instance",), with_tlr=False)
        ident = dict(network=net, realization=rid, load=load, budget=budget)
        h = {
            r["candidate"]: float(r["report_auc"])
            for r in rows
            if r["method"] == "heur"
        }
        h["load_rule"] = h.pop("load")
        for _, seed, anchor, used, auc in audit[1:]:
            decisions.append(
                dict(**ident, seed=seed, anchor=anchor, fallback=used, auc=auc)
            )
        bars = {
            "gnn_"
            + a: mean(
                h[a] if fallback(r) else float(r["report_auc"])
                for r in rows
                if r["method"] == "instance" and r["candidate"] == a
            )
            for a in ANCHORS
        }
        ci = interval([x[-1] for x in audit[1:]], scores["heur"])
        results.append(
            dict(
                **ident,
                heuristic=audit[0][2],
                **scores,
                **ci,
                gain_pct=100 * ci["delta"] / scores["heur"],
                **h,
                **bars,
            )
        )
    return results, decisions


def tables(data):
    groups = defaultdict(list)
    for r in data:
        groups[r["network"], r["load"], r["budget"]].append(r)
    summary, bars = [], []
    for (n, l, b), group in groups.items():
        summary.append(
            dict(
                network=n,
                load=l,
                budget=b,
                graphs=len(group),
                **{
                    k: mean(r[k] for r in group)
                    for k in ("heur", "instance", "delta", "gain_pct")
                },
            )
        )
    for n in (*SYN, "us_power", "oregon_as"):
        group = groups[n, "uniform", 0.75]
        for m in BARS:
            vals = [r[m] for r in group]
            bars.append(
                dict(
                    network=n,
                    method=m,
                    auc=mean(vals),
                    sd=pstdev(vals) if n in SYN else "",
                )
            )
    return summary, bars


def plot(data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "DejaVu Serif"],
            "font.size": 7,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.45,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(3.33, 2.64))
    fig.subplots_adjust(
        left=0.112, right=0.99, bottom=0.254, top=0.917, hspace=0.51, wspace=0.36
    )
    labels = ["Equal", "Degree", "Load", "LR-FSA", "TANGCO (Equal)", "TANGCO (LR-FSA)"]
    for ax, (key, title, step) in zip(
        axes.flat,
        [
            ("clustered_powerlaw_cm", "ClusPowL", 0.10),
            ("random_geometric", "RandGeo", 0.05),
            ("us_power", "US grid", 0.01),
            ("oregon_as", "Oregon AS", 0.1),
        ],
    ):
        rows = [r for r in data if r["network"] == key]
        assert len(rows) == 6
        for i, r in enumerate(rows):
            ax.bar(
                i + 0.35 * (i > 3),
                float(r["auc"]),
                width=0.8,
                label=labels[i],
                color=[
                    "#2ca02c",
                    "#ff7f0e",
                    "#9467bd",
                    "#1f77b4",
                    "#f4a6a2",
                    "#d62728",
                ][i],
                yerr=float(r["sd"]) if r["sd"] else None,
                capsize=1.4,
                error_kw=dict(lw=0.55, capthick=0.55),
            )
        ax.set_title(title, size=8, weight="bold", pad=2)
        ax.set_xticks([])
        ax.set_yticks([step * i for i in range(5)])
        ax.set_ylim(0, 4 * step)
        ax.tick_params(length=0, pad=2, labelsize=6.7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.38, color="#d6dadd")
        ax.spines[["left", "right", "top"]].set_visible(False)
    h, l = ax.get_legend_handles_labels()
    from matplotlib.patches import FancyBboxPatch, Rectangle

    cols = [x.patches[0].get_facecolor() for x in h]
    for y, title, items in [
        (
            0.108,
            "Heuristics",
            [
                (0.253, 0, "Equal"),
                (0.425, 1, "Degree"),
                (0.625, 2, "Load"),
                (0.788, 3, "LR-FSA"),
            ],
        ),
        (0.009, "TANGCO", [(0.253, 4, "Equal anchor"), (0.625, 5, "LR-FSA anchor")]),
    ]:
        fig.add_artist(
            FancyBboxPatch(
                (0.01, y),
                0.98,
                0.084,
                boxstyle="round,pad=0.002,rounding_size=0.012",
                transform=fig.transFigure,
                facecolor="#f5f5f5",
                edgecolor="#d3d3d3",
                linewidth=0.45,
            )
        )
        fig.text(0.028, y + 0.042, title, va="center", weight="bold", size=7)
        for x, j, t in items:
            fig.add_artist(
                Rectangle(
                    (x, y + 0.025),
                    0.032,
                    0.034,
                    transform=fig.transFigure,
                    facecolor=cols[j],
                )
            )
            fig.text(x + 0.043, y + 0.042, t, va="center", size=6.95)
    fig.savefig(OUT / "figure_4.pdf")


if __name__ == "__main__":
    data, choices = cells()
    summary, bars = tables(data)
    for name, rows in [
        ("cells", data),
        ("choices", choices),
        ("table_1", summary),
        ("figure_4", bars),
    ]:
        save(name, rows)
    from paper import primary

    primary(OUT)
    plot(bars)
    totals = []
    for target, labels in (("synthetic", SYN), ("real", REAL)):
        group = [r for r in data if r["network"] in labels]
        totals.append(dict(target=target, n=len(group), **counts(group)))
        print(totals[-1])
    save("summary", totals)

"""Rebuild the three panels of Figure 1 from the published scores and timings."""

import csv
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tangco.evaluation import select

sys.path.insert(0, str(ROOT))
from reproduction.figures import scaling

DATA = ROOT / "results" / "figure1"
OUT = ROOT / "build" / "figure1"
NETWORKS = {
    "us_power": "US grid",
    "oregon_as": "Oregon AS",
    "chicago_road": "Chicago",
    "openflights": "OpenFlights",
    "rocketfuel_as1221": "AS1221",
}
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
    lines = [
        r"\begin{tabular}{@{}lcccc@{}}\toprule",
        r"Network & Heur.* & \methodpre & PLA & \method \\",
    ]
    for load in LOADS:
        lines.append(
            r"\midrule\multicolumn{5}{l}{\textit{" + load.title() + r" load}} \\"
        )
        for net, name in NETWORKS.items():
            auc = [values[load, net][m] for m in METHODS]
            entries = [f"{v:.4f}"[1:] for v in auc]
            lines.append(" & ".join([name] + entries) + r" \\")
    lines.append(r"\bottomrule\end{tabular}")
    (OUT / "figure_1a.tex").write_text("\n".join(lines) + "\n")


def deployment(values):
    timing = rows("seconds")
    if sorted((r["load"], r["network"]) for r in timing) != sorted(values):
        raise ValueError("Timing and AUC cases differ")
    return [
        (
            load,
            method,
            mean(float(r[method]) for r in timing if r["load"] == load),
            mean(values[load, net][method] for net in NETWORKS),
        )
        for load in LOADS
        for method in (*METHODS, "tlr")
    ]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    values, audit = evaluate()
    table(values)
    save(
        "choices",
        ["load", "network", "method", "seed", "candidate", "fallback", "auc"],
        audit,
    )
    save(
        "figure_1a",
        ["load", "network", *METHODS],
        [(*key, *(v[m] for m in METHODS)) for key, v in values.items()],
    )
    points = endpoints(audit)
    save(
        "figure_1b",
        ["method", "seconds", "mean_auc", "lower", "upper", "full_seconds"],
        points,
    )
    plot(points)
    costs = rows("pretraining")
    print("Pretraining GPU-hours", sum(float(r["seconds"]) for r in costs) / 3600)
    for key in ("gnn_share", "sim_share"):
        shares = [float(r[key]) for r in rows("components")]
        print(key, min(shares), max(shares))


def endpoints(audit):
    """Average networks within each seed before computing the t interval."""
    from collections import defaultdict
    from scipy.stats import sem, t

    times = defaultdict(list)
    full = defaultdict(list)
    scores = defaultdict(lambda: defaultdict(dict))
    latest = {}
    for r in rows("trajectories"):
        k = r["method"], int(r["seed"]), r["network"]
        latest[k] = max(latest.get(k, (-1, 0)), (float(r["seconds"]), float(r["auc"])))
    for (m, i, n), (elapsed, auc) in latest.items():
        if m in ("global", "heur", "tlr"):
            scores[m][i][n] = auc
            times[m].append(elapsed)
            full[m].append(elapsed)
    for r in rows("validation_times"):
        m, i, n = r["method"], int(r["seed"]), r["network"]
        elapsed, auc = latest[m, i, n]
        if abs(auc - float(r["auc"])) > 1e-6 or abs(elapsed - float(r["full"])) > 1e-4:
            raise ValueError((m, i, n))
        scores[m][i][n] = auc
        times[m].append(
            sum(float(r[k]) for k in ("setup", "uniform", "lrfsa", "selection"))
        )
        full[m].append(elapsed)
    for load, n, m, i, _, _, auc in audit:
        if load == "uniform" and m == "nognn":
            scores[m][i][n] = auc
    times["nognn"] = [float(r["seconds"]) for r in rows("free_vector_times")]
    full["nognn"] = [
        float(r["nognn"]) for r in rows("seconds") if r["load"] == "uniform"
    ]
    points = []
    for m, count in {
        "rule": 5,
        "instance": 5,
        "global": 3,
        "tlr": 1,
        "heur": 1,
        "nognn": 5,
    }.items():
        if len(scores[m]) != count or any(
            set(x) != set(NETWORKS) for x in scores[m].values()
        ):
            raise ValueError(m)
        samples = [mean(x.values()) for x in scores[m].values()]
        y = mean(samples)
        half = t.ppf(0.975, count - 1) * sem(samples) if count > 1 else None
        points.append(
            (
                m,
                mean(times[m]),
                y,
                y - half if half else "",
                y + half if half else "",
                mean(full[m]),
            )
        )
    return points


def plot(points):
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "mathtext.fontset": "stix",
        }
    )
    coords = {m: (x, y, hi - y if hi else None) for m, x, y, lo, hi, full in points}
    fig = plt.figure(figsize=(4.48, 3.44))
    bx = fig.add_axes([0.139, 0.151, 0.846, 0.842])
    bx.set_xscale("log")
    bx.set_xlim(0.19, 2550)
    bx.set_ylim(0.08, 0.24)
    bx.axvspan(0.19, 3.35, color="#ff7f0e", alpha=0.10)
    bx.axvspan(3.35, 2550, color="#1f77b4", alpha=0.10)
    bx.set_yticks([0.1, 0.14, 0.18, 0.22])
    bx.set_xticks([1, 3, 10, 60, 600], ["1 s", "3 s", "10 s", "1 min", "10 min"])
    bx.tick_params(labelsize=9.8, pad=2)
    bx.spines[["top", "right"]].set_visible(False)
    bx.grid(which="major", lw=0.45, ls=":", color="#ababab")
    bx.set_ylabel("Mean AUC (5 real networks)", size=13, labelpad=1)
    bx.set_xlabel("Time to best validation solution", size=13, labelpad=1)
    for x, s, c, ha in [
        (0.798, "No per-target\ntraining", "#cd6004", "center"),
        (2310, "Optimize per target", "#1f77b4", "right"),
    ]:
        bx.text(
            x,
            0.237,
            s,
            weight="bold",
            color=c,
            va="top",
            ha=ha,
            size=11.6,
            linespacing=1.0,
        )
    for m, c, mark, tag, dx, dy in [
        ("global", "#ff7f0e", "D", r"TANGCO$^{\mathrm{pre}}$", -20, 15),
        ("instance", "#d62728", "s", "TANGCO", -8, 0),
        ("heur", "#888888", "o", "Heur.*", -14, -14),
        ("tlr", "#1f77b4", "P", "T-LR", 14, -14),
        ("rule", "#008368", "^", "PLA", -8, 2),
        ("nognn", "#9467bd", "X", "Free-vector REINFORCE", 0, -14),
    ]:
        x, y, err = coords[m]
        bx.errorbar(
            x,
            y,
            yerr=err,
            fmt=mark,
            ms=7.3,
            mec="white",
            mew=0.65,
            color=c,
            lw=1.2,
            capsize=3,
            zorder=4,
        )
        bx.annotate(
            tag,
            (x, y),
            xytext=(dx if m != "nognn" else 21, dy),
            textcoords="offset points",
            ha="right" if m in ("instance", "rule", "nognn") else "center",
            va="center",
            size=10.5 if m == "nognn" else 11.7,
            color="#222222",
        )
    fig.savefig(OUT / "figure_1b.pdf")
    plt.close(fig)
    plt.rcdefaults()
    scaling._apply_paper_style()
    data = rows("scaling")
    for r in data:
        r.update(
            n_nodes=int(r["nodes"]),
            minutes=float(r["median_seconds"]) * 200 / 60,
            display_name=NETWORKS.get(r["graph"]),
        )
    save(
        "figure_1c",
        ["graph", "nodes", "estimated_minutes"],
        [(r["graph"], r["nodes"], r["minutes"]) for r in data],
    )
    for family in scaling.FAMILIES:
        x, y = scaling._series(data, family)
        print(family, np.polyfit(np.log(x), np.log(y), 1)[0])
    scaling.plot_loglog(
        OUT / "figure_1c.pdf", data, [r for r in data if r["family"] == "real"]
    )


if __name__ == "__main__":
    main()

"""AUC at a common time budget for each network and training seed."""
from collections import defaultdict
from math import isfinite
from statistics import mean

from tangco.evaluation.intervals import interval

SEEDS = {"rule": 5, "instance": 5, "tlr": 1, "heur": 1, "global": 3}


def aggregate(rows, networks):
    curves = defaultdict(list)
    flagged = set()
    for r in rows:
        m, n, i = r["method"], r["network"], int(r["seed"])
        seconds, auc = float(r["seconds"]), float(r["auc"])
        if not (0 < seconds and isfinite(seconds) and 0 <= auc <= 1):
            raise ValueError(r)
        curves[m, n, i].append((seconds, auc))
        if r["timing_flag"] == "1":
            flagged.add(m)
    if set(curves) != {(m, n, i) for m, count in SEEDS.items()
                       for n in networks for i in range(count)}:
        raise ValueError("Unexpected timing coverage")
    for (m, n, i), curve in curves.items():
        if (m in ("global", "heur") and len(curve) != 1) or len(curve) != len(set(t for t, _ in curve)):
            raise ValueError((m, n, i))
        curve.sort()
    for m, count in SEEDS.items():
        groups = [curve for (name, _, _), curve in curves.items() if name == m]
        start = max(curve[0][0] for curve in groups)
        for t in sorted({s for curve in groups for s, _ in curve if s >= start}):
            values = [mean(next(auc for s, auc in reversed(curves[m, n, i]) if s <= t)
                           for n in networks) for i in range(count)]
            ci = interval(values, 0) if count > 1 else {"lower": "", "upper": ""}
            yield (m, t, mean(values), ci["lower"], ci["upper"], int(m in flagged),
                   *values, *([""] * (5 - count)))


def draw(ax, data):
    for method, name, color in [("rule", "PLA", "#ae4700"), ("instance", "TANGCO", "#00705a"),
                                ("tlr", "T-LR", "#734b98"), ("global", "Global", "#006a9c"),
                                ("heur", "Heur.*", "#465563")]:
        rows = [r for r in data if r[0] == method]
        x, y, lo, hi = zip(*(r[1:5] for r in rows))
        if rows[0][5]:
            name += "†"
        if method in ("global", "heur"):
            err = [[y[0]-lo[0]], [hi[0]-y[0]]] if method == "global" else None
            ax.errorbar(x, y, yerr=err, fmt="D" if method == "global" else "o",
                        color=color, label=name, capsize=4, zorder=5)
        else:
            if method != "tlr":
                ax.fill_between(x, lo, hi, step="post", alpha=.17, color=color)
            ax.step(x, y, where="post", color=color, label=name, lw=1.9,
                    linestyle="--" if method == "tlr" else "-")
    ax.set(xlabel="Time budget per network (seconds)", ylabel="Mean AUC")
    ticks = [t for t in (2, 5, 10, 30, 100, 300, 1000, 3000) if t <= ax.get_xlim()[1]]
    ax.set_xticks(ticks, labels=[str(t) for t in ticks], fontsize=10)
    ax.legend(frameon=False, ncol=3, loc="lower center", fontsize=10,
              columnspacing=.8, handlelength=1.3, handletextpad=.35)
    ax.set_ylim(bottom=ax.get_ylim()[0] - .04)

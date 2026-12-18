from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter

# Square canvas; height locked to match deploy-Pareto main panel.
FIG_H_IN = 4.3
FIG_W_IN = 4.3

# Timed length was 50 iters; paper default training uses 200.
# Report extrapolated wall time: REPORT_ITERS × median(iter_t).
TIMED_ITERS = 50
REPORT_ITERS = 200

FAMILIES = ("er", "powerlaw_cm", "random_geometric")
LABELS = {"er": "ER", "powerlaw_cm": "PowL", "random_geometric": "RandGeo"}
MARKERS = {"er": "o", "powerlaw_cm": "s", "random_geometric": "^"}
COLORS = {
    "er": "#1f77b4",
    "powerlaw_cm": "#9467bd",
    "random_geometric": "#ff7f0e",
}
REAL_COLOR = "#000000"
# Distinct markers per paper real network (B&W-friendly); names only in the legend.
REAL_MARKERS = {
    "US grid": "D",
    "Oregon AS": "v",
    "Chicago": "X",
    "OpenFlights": "*",
    "AS1221": "p",
}
REAL_ORDER = ("US grid", "Oregon AS", "Chicago", "OpenFlights", "AS1221")
REAL_LABELS = {
    "US grid": "US grid",
    "Oregon AS": "Oregon AS",
    "Chicago": "Chicago",
    "OpenFlights": "OpenFL",
    "AS1221": "AS1221",
}


def _minutes_from_median_iter_t(
    median_iter_t: float, *, report_iters: int = REPORT_ITERS
) -> float:
    return float(median_iter_t) * float(report_iters) / 60.0


def _apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 15,
            "axes.labelsize": 18,
            "axes.titlesize": 18,
            "legend.fontsize": 14,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "axes.linewidth": 1.1,
            "lines.linewidth": 2.2,
            "lines.markersize": 9.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _series(rows: list[dict], fam: str) -> tuple[np.ndarray, np.ndarray]:
    pts = sorted(
        [r for r in rows if r["family"] == fam],
        key=lambda r: r["n_nodes"],
    )
    x = np.array([r["n_nodes"] for r in pts], dtype=float)
    y = np.array([r["minutes"] for r in pts], dtype=float)
    return x, y


def _format_n(x: float, _pos: int | None = None) -> str:
    if x >= 1000:
        return f"{x / 1000.0:g}k"
    return f"{x:g}"


def _add_real_scatter(ax, real_rows: list[dict]) -> None:
    """One marker style per real network; names appear only in the legend."""
    if not real_rows:
        return
    by_name = {str(r["display_name"]): r for r in real_rows}
    names = [n for n in REAL_ORDER if n in by_name]
    names.extend(sorted(n for n in by_name if n not in REAL_ORDER))
    for name in names:
        r = by_name[name]
        marker = REAL_MARKERS.get(name, "D")
        filled = marker in {"*", "X", "P"}
        if name == "US grid":
            size = 40
        elif marker == "*":
            size = 80
        else:
            size = 60
        ax.scatter(
            [r["n_nodes"]],
            [r["minutes"]],
            marker=marker,
            s=size,
            facecolors=REAL_COLOR if filled else "none",
            edgecolors=REAL_COLOR,
            linewidths=1.6 if name == "US grid" else 1.8,
            zorder=4,
            label=REAL_LABELS.get(name, name),
        )


def _finalize_legend(ax) -> None:
    """Two legends: synth + O(N) upper-left; real markers lower-right."""
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    synth_labels = [LABELS[f] for f in FAMILIES if LABELS[f] in by_label]
    if r"$O(N)$" in by_label:
        synth_labels.append(r"$O(N)$")
    real_labels = [REAL_LABELS[n] for n in REAL_ORDER if REAL_LABELS[n] in by_label]
    # Catch any unexpected real labels not in REAL_ORDER.
    known = set(synth_labels) | set(real_labels)
    real_labels.extend(lab for lab in labels if lab not in known)

    kw = dict(
        frameon=True,
        facecolor="white",
        framealpha=1.0,
        edgecolor="0.35",
        fancybox=False,
        borderpad=0.4,
        borderaxespad=0.35,
        handlelength=1.8,
        labelspacing=0.35,
        handletextpad=0.5,
        fontsize=14,
        ncol=1,
        markerscale=1.25,
    )
    leg_synth = ax.legend(
        [by_label[lab] for lab in synth_labels],
        synth_labels,
        loc="upper left",
        title="Synthetic Net.",
        **kw,
    )
    leg_synth.get_frame().set_linewidth(0.6)
    if leg_synth.get_title() is not None:
        leg_synth.get_title().set_fontsize(14)
        leg_synth.get_title().set_fontweight("bold")
    ax.add_artist(leg_synth)
    leg_real = ax.legend(
        [by_label[lab] for lab in real_labels],
        real_labels,
        loc="lower right",
        title="Real Net.",
        **kw,
    )
    leg_real.get_frame().set_linewidth(0.6)
    if leg_real.get_title() is not None:
        leg_real.get_title().set_fontsize(14)
        leg_real.get_title().set_fontweight("bold")


def _make_figure():
    fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_H_IN))
    # Modest margins; no bbox_inches='tight' so labels aren't cropped.
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.14, top=0.97)
    return fig, ax


def _style_axes(ax, *, log: bool) -> None:
    ax.set_xlabel(r"Number of nodes $N$", labelpad=6)
    ax.set_ylabel(r"Training time (min)", labelpad=6)
    ax.tick_params(axis="both", which="major", length=4.5, width=0.9, pad=3)
    # Only labeled major ticks — no unlabeled minor ticks.
    ax.minorticks_off()
    ax.tick_params(axis="both", which="minor", length=0, width=0, labelsize=0)
    ax.grid(True, which="major", linestyle=":", linewidth=0.7, alpha=0.55)
    if log:
        ax.xaxis.set_major_formatter(FuncFormatter(_format_n))
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.set_xticks([2500, 5000, 10000, 20000, 40000])
        ax.set_yticks([1, 2, 5, 10, 20, 50])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        # Slight pad past outer ticks so large markers stay inside the frame.
        ax.set_xlim(2100, 48000)
        ax.set_ylim(0.85, 65)
    else:
        ax.xaxis.set_major_formatter(FuncFormatter(_format_n))
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.set_xticks([0, 10000, 20000, 30000, 40000])
        ax.set_yticks([0, 10, 20, 30, 40, 50])
        ax.set_xlim(0, 42000)
        ax.set_ylim(0, 55)


def plot_loglog(
    path: Path,
    rows: list[dict],
    real_rows: list[dict],
) -> None:
    fig, ax = _make_figure()
    xs_all: list[float] = []
    ys_all: list[float] = []

    for fam in FAMILIES:
        x, y = _series(rows, fam)
        if x.size == 0:
            continue
        ax.plot(
            x,
            y,
            marker=MARKERS[fam],
            color=COLORS[fam],
            markerfacecolor=COLORS[fam],
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=LABELS[fam],
            zorder=3,
        )
        xs_all.extend(x.tolist())
        ys_all.extend(y.tolist())

    if xs_all and ys_all:
        x0 = min(xs_all)
        y0 = min(ys_all)
        xref = np.array([min(xs_all), max(xs_all)], dtype=float)
        ax.plot(
            xref,
            y0 * (xref / x0),
            linestyle="--",
            color="0.45",
            linewidth=1.8,
            label=r"$O(N)$",
            zorder=2,
        )

    _add_real_scatter(ax, real_rows)
    ax.set_xscale("log")
    ax.set_yscale("log")
    _style_axes(ax, log=True)
    _finalize_legend(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    fig.savefig(path.with_suffix(".png"), format="png", dpi=160)
    plt.close(fig)

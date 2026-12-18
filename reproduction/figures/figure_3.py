"""ClusPowL realization 09, uniform loads, b=0.5, LR-FSA policy seed 0."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
out = root / "build/figure3"
out.mkdir(parents=True, exist_ok=True)
with open(root / "results/figure3.csv") as f:
    rows = list(csv.DictReader(f))
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
    }
)
fig, ax = plt.subplots(figsize=(5.4, 2.3))
for name, color in zip(
    ["Degree", "Load", "LR-FSA", "Equal", "TANGCO"],
    ["#ff7f0e", "#9467bd", "#1f77b4", "#2ca02c", "#d62728"],
):
    learned = name == "TANGCO"
    ax.plot(
        [float(r["p"]) for r in rows],
        [float(r[name]) for r in rows],
        label=name,
        color=color,
        lw=3.2 if learned else 2.4,
        zorder=6 if learned else 3,
    )
ax.set(xlim=(0, 0.15), ylim=(-0.02, 1.02))
ax.axhline(0.5, color="gray", linestyle="--", alpha=0.45, lw=1)
ax.grid(True, alpha=0.3)
ax.tick_params(labelsize=13)
ax.set_xlabel("Failure fraction $p$", fontsize=15)
ax.set_ylabel("Survival Frac. $J(p)$", fontsize=15)
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=12, frameon=True)
fig.tight_layout()
fig.savefig(out / "figure_3.pdf", bbox_inches="tight", dpi=200)

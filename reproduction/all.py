"""Regenerate the release outputs in build/ from local processed inputs."""

import argparse
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--nonlinear", action="store_true", help="Fit the smooths with R and mgcv"
)
parser.add_argument(
    "--pdf",
    action="store_true",
    help="Compile all previews, including the nonlinear fits",
)
args = parser.parse_args()
for name in (
    "figures/figure_1",
    "figures/figure_3",
    "effectiveness",
    "transfer",
    "depth",
    "rules",
    "robustness",
    "comparisons",
    "paper",
):
    print(f"Building {name}", flush=True)
    subprocess.run([sys.executable, f"reproduction/{name}.py"], cwd=root, check=True)
if args.nonlinear or args.pdf:
    subprocess.run(
        ["Rscript", "--vanilla", "reproduction/nonlinear.R"], cwd=root, check=True
    )
if args.pdf:
    for name in (
        "figure1",
        "effectiveness",
        "transfer",
        "depth",
        "rules",
        "robustness",
        "paper",
    ):
        source = "figures/preview" if name == "figure1" else "preview_" + name
        subprocess.run(
            [
                "pdflatex",
                "-halt-on-error",
                "-interaction=batchmode",
                f"../../reproduction/{source}.tex",
            ],
            cwd=root / "build" / name,
            check=True,
        )

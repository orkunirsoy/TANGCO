"""Isolate each simulator variant in its own process."""
import argparse
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
cases = {
    "betweenness": ("CascadeRobustness", "betw_equal_B075"),
    "degree": ("CascadeRobustness", "unif_degree_B075"),
    "residual": ("CascadeRobustness", "unif_residual_B075"),
    "activsg": ("DataDerivedLoads", "activsg_equal_B075"),
    "tntp": ("DataDerivedLoads", "tntp_equal_B075"),
    "chicago075": ("ChicagoRealLoads", "chicago_tntp_B075"),
    "chicago1": ("ChicagoRealLoads", "chicago_tntp_B1"),
    "maxload": ("MaxLoad", "maxload_equal_B075"),
    "fixed_grid": ("FixedGrid", "fixedgrid_uniform_B075"),
    "one_round": ("OneRoundReward", "oneround_uniform_B075"),
}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--case", choices=cases)
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()
for case in [args.case] if args.case else cases:
    name, tag = cases[case]
    folder = root / "experiments" / name
    out = root / "build/variants" / case
    cmd = [sys.executable, str(folder / "run_sweep.py"), "--manifest",
           str(folder / "configs" / (tag + ".json")), "--results-root", str(out), "--skip-existing"]
    if name in ("MaxLoad", "CascadeRobustness"):
        cmd.extend(["--mode", "gnn"])
    subprocess.run(cmd + (["--dry-run"] if args.dry_run else []), cwd=root, check=True)
    if not args.dry_run:
        subprocess.run([sys.executable, "experiments/rq1_effectiveness/summarize.py", str(out)],
                       cwd=root, check=True)
        if case not in ("fixed_grid", "one_round"):
            subprocess.run([sys.executable, "experiments/rq2_transferability/eval_robustness.py",
                            "--case", case, "--skip-existing"], cwd=root, check=True)

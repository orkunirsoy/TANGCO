"""Train the two free-vector baselines or the reduced-feature depth sweep."""
import argparse
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("method", choices=["free", "depth"])
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
names = ["nognn", "cmaes"] if args.method == "free" else [f"featdrop_K{i}" for i in range(6)]
for name in names:
    for load in ("uniform", "pareto"):
        tag = f"{name}_{load}_B075"
        out = root / "build/training" / tag
        cmd = [sys.executable, "scripts/run_gnn_sweep.py", "--manifest", f"configs/{tag}.json",
               "--results-root", str(out), "--skip-existing"]
        subprocess.run(cmd + (["--dry-run"] if args.dry_run else []), cwd=root, check=True)
        if not args.dry_run and args.method == "free":
            subprocess.run([sys.executable, "experiments/rq1_effectiveness/summarize.py", str(out)],
                           cwd=root, check=True)

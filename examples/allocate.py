"""Run with no inputs or supply an edge list and a column of loads."""
import argparse
from pathlib import Path
import numpy as np

from tangco.inference import allocate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--edges", type=Path)
parser.add_argument("--loads", type=Path)
parser.add_argument("--budget", type=float)
parser.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
parser.add_argument("--anchor", default="select", choices=("select", "uniform", "lrfsa"))
parser.add_argument("--output", type=Path, default=Path("build/allocation.csv"))
args = parser.parse_args()
if bool(args.edges) != bool(args.loads):
    parser.error("Supply both --edges and --loads")
if args.edges:
    edges = np.loadtxt(args.edges, dtype=int, ndmin=2)
    loads = np.loadtxt(args.loads, ndmin=1)
else:
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 5)]
    loads = np.array([260., 120., 305., 190., 340., 285.])
budget = .75 * loads.sum() if args.budget is None else args.budget
spare, winner = allocate(edges, loads, budget, seed=args.seed, anchor=args.anchor)
args.output.parent.mkdir(parents=True, exist_ok=True)
np.savetxt(args.output, np.column_stack((np.arange(len(loads)), loads, spare, loads + spare)),
           delimiter=",", header="node,load,spare,capacity", comments="", fmt=["%d"] + ["%.12g"]*3)
print(f"Anchor {winner}, allocated {spare.sum():.6g} of {budget:.6g}. Saved {args.output}")

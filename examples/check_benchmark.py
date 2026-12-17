"""Check inference, independent selection and reporting on ER realization 09."""
import csv
from pathlib import Path

import numpy as np

from tangco.engine.evaluation import estimate_auc
from tangco.engine.graphs import load_edgelist_graph, sample_loads
from tangco.inference import allocate

root = Path(__file__).resolve().parents[1]
path, = (root / "data/synthetic/common_config/er").glob("*_09.edgelist")
graph, n, edges = load_edgelist_graph(path)
loads = sample_loads(n, "uniform", mean=250, seed=1009)
spare, anchor = allocate(edges, loads, loads.sum() * .75)
with (root / "results/transfer/global.csv").open() as f:
    candidates = [r for r in csv.DictReader(f) if
                  (r["network"], r["realization"], r["load"], r["budget"], r["seed"]) ==
                  ("er", "09", "uniform", "0.75", "0")]
winner = max(candidates, key=lambda r: float(r["selection_auc"]))
if anchor != winner["candidate"]:
    raise ValueError("Global anchor choice changed")
folder = root / "allocations/instance"
with np.load(folder / "uniform_B075.npz", allow_pickle=False) as ar:
    instance = ar["er_r09_s0"]
with (folder / "index.csv").open() as f:
    ref, = [r for r in csv.DictReader(f) if r["archive"] == "uniform_B075.npz" and r["key"] == "er_r09_s0"]
for name, vector, target in [("Global", spare, winner["report_auc"]), ("Instance", instance, ref["auc"])]:
    auc = estimate_auc(graph, loads, vector, np.linspace(0, .5, 101), K=100, seed=999)[0]
    print(f"{name} AUC {auc:.9f}  reference {float(target):.9f}")
    np.testing.assert_allclose(auc, float(target), atol=1e-5, rtol=0)

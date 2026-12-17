"""Check the released artifacts. Training dependencies are optional for figure builds."""
import csv
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
ENGINE = all(importlib.util.find_spec(m) for m in ("numba", "torch", "tqdm"))


class Allocations(unittest.TestCase):
    def test_selected_arrays(self):
        folder = ROOT / "allocations/instance"
        with (folder / "index.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2475)
        self.assertEqual(sum(r["fallback"] == "True" for r in rows), 22)
        from reproduction.effectiveness import cells
        choices = cells()[1]
        def key(r):
            return r["network"], r["realization"], r["load"], float(r["budget"]), int(r["seed"])
        ref = {key(r): r for r in choices}
        for r in rows:
            x = ref.pop(key(r))
            self.assertEqual((r["anchor"], r["fallback"]), (x["anchor"], str(x["fallback"])))
            self.assertAlmostEqual(float(r["auc"]), x["auc"])
        self.assertFalse(ref)
        for filename in {r["archive"] for r in rows}:
            with np.load(folder / filename, allow_pickle=False) as data:
                subset = [r for r in rows if r["archive"] == filename]
                self.assertEqual(sorted(data.files), sorted(r["key"] for r in subset))
                for r in subset:
                    v = data[r["key"]]
                    self.assertEqual(v.shape, (int(r["nodes"]),))
                    self.assertTrue(np.isfinite(v).all() and v.min() >= 0)
                    self.assertTrue(np.isclose(v.sum(), float(r["total_budget"]), rtol=1e-5))

    def test_timing_components(self):
        with (ROOT / "results/figure1/global_timing.csv").open() as f:
            rows = list(csv.DictReader(f))
        with (ROOT / "results/figure1/trajectories.csv").open() as f:
            runs = {(r["network"], r["seed"]): r for r in csv.DictReader(f) if r["method"] == "global"}
        self.assertEqual(len(rows), 15)
        for r in rows:
            total = sum(float(v) for k, v in r.items() if k not in ("network", "seed", "total"))
            self.assertAlmostEqual(total, float(r["total"]))
            self.assertAlmostEqual(total, float(runs.pop((r["network"], r["seed"]))["seconds"]))
        self.assertFalse(runs)


@unittest.skipUnless(ENGINE, "Install the training dependencies to check the simulator and models")
class Engine(unittest.TestCase):
    def test_all_models(self):
        from tangco.inference import allocate
        edges = [(0, 1), (1, 2), (2, 3)]
        for i in range(3):
            for name in ("lrfsa", "uniform"):
                s, winner = allocate(edges, [120, 210, 290, 380], 750, seed=i, anchor=name)
                self.assertEqual(winner, name)
                self.assertTrue(s.min() >= 0 and np.isclose(s.sum(), 750))
        with self.assertRaises(ValueError):
            allocate(edges, [10, 20], 10)

    def test_cascade(self):
        from tangco.engine.evaluation import estimate_auc
        graph = [[1], [0, 2], [1]]
        mask = {0.: np.array([[True, False, False]])}
        for spare, survival in [([0., 0., 0.], 0.), ([0., 2., 2.], 2/3)]:
            score, _ = estimate_auc(graph, np.ones(3), spare, [0.], attacks_by_p=mask)
            self.assertAlmostEqual(score, survival)

from unittest.mock import patch
import unittest
from reproduction import effectiveness as e
from reproduction import robustness as r
from reproduction.figures.figure_1 import evaluate


class Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.choices = e.cells()

    def test_headlines(self):
        self.assertEqual(len(self.choices), 2475)
        self.assertEqual(sum(row["fallback"] for row in self.choices), 22)
        for names, wins, intervals in [(e.SYN,450,449), (e.REAL,40,35)]:
            subset = [row for row in self.data if row["network"] in names]
            self.assertEqual(sum(row["delta"] > 1e-12 for row in subset), wins)
            self.assertEqual(sum(row["lower"] > 1e-12 for row in subset), intervals)

    def test_figure_one_overlap(self):
        values, _ = evaluate()
        for (load,net), scores in values.items():
            row, = [r for r in self.data if (r["load"],r["network"],r["budget"])==(load,net,.75)]
            for key in ["heur","instance"]:
                self.assertAlmostEqual(row[key],scores[key],places=12)

    def test_breakdown(self):
        table, bars = e.tables(self.data)
        self.assertEqual(len(table),90)
        self.assertEqual(len(bars),42)
        self.assertEqual(sum(row["sd"]=="" for row in bars),12)
        self.assertEqual(sum(row["delta"] < -1e-12 for row in self.data),1)

    def test_sensitivity(self):
        data, summary = r.compute()
        self.assertEqual(len(data),62)
        for row in summary:
            self.assertEqual(row["n"],row["wins"]+row["inconclusive"]+row["losses"])
        attack, = [x for x in summary if x["method"]=="random_trained"]
        self.assertEqual((attack["wins"],attack["inconclusive"],attack["losses"]),(8,2,0))

    def test_robustness_selection(self):
        choices = []
        rows, _ = r.compute(choices)
        selected = [x for x in rows if x["instance"] != ""]
        self.assertEqual(len(selected), 32)
        self.assertEqual({x["case"] for x in rows if x["instance"] == ""},
                         {"betweenness", "degree", "residual"})
        picked = [x for x in choices if x["method"] == "instance"]
        self.assertEqual(len(picked), 160)
        for row in selected:
            seeds = [x for x in picked if (x["case"], x["network"]) == (row["case"], row["network"])]
            self.assertEqual({x["seed"] for x in seeds}, set(range(5)))
            self.assertAlmostEqual(sum(x["auc"] for x in seeds)/5, row["instance"])

    def test_partial_cascade_results_rejected(self):
        inputs = {name: r.read(name) for name in ("global", "instance", "random_trained_maxload")}
        row = next(x for x in inputs["instance"] if x["case"] == "degree")
        row.update(selection_auc="0.2", anchor_validation_auc="0.1")
        with patch.object(r, "read", side_effect=inputs.__getitem__):
            with self.assertRaisesRegex(ValueError, "Incomplete selection scores for degree"):
                r.compute()

    def test_selection_unchanged_by_report_scores(self):
        g = r.read("global")
        i = r.read("instance")
        for target in ("chicago075","chicago1"):
            rows = [x for x in g if x["case"] == target]
            for x in i:
                if x["case"] == target:
                    rows.append(dict(method="instance", seed=x["seed"], candidate=x["anchor"],
                                     selection_auc=x["selection_auc"], report_auc=x["auc"],
                                     validation_auc=x["best_val_auc"],
                                     anchor_validation_auc=x["anchor_validation_auc"]))
            _, before = r.select(rows, ("global", "instance"), with_tlr=False)
            for x in rows:
                x["report_auc"] = str(1 - float(x["report_auc"]))
            _, after = r.select(rows, ("global", "instance"), with_tlr=False)
            self.assertEqual([x[:-1] for x in before], [x[:-1] for x in after])

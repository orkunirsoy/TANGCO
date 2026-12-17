"""Select each freshly trained pair on independent attacks before taking means."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("folder", type=Path, help="Output of one manifest, with both anchors")
args = parser.parse_args()
cells = defaultdict(dict)
for path in sorted(args.folder.rglob("run_meta.json")):
    m = json.loads(path.read_text())
    if m["selection_seed"] != 20261004 or m["attack_seed"] != 999:
        raise ValueError(f"Unexpected evaluation seeds in {path}")
    k = (m["family"], m["realization_id"], m["load_seed"], m["policy"],
         m["condition"]["load_dist"], m["condition"]["budget_ratio"], m["train_seed"])
    if m["anchor"] in cells[k]:
        raise ValueError(f"Duplicate run for {k}")
    results = json.loads(path.with_name("result.json").read_text())
    cells[k][m["anchor"]] = results["learned_" + m["policy"]]
if not cells:
    parser.error("No training results found")
means = defaultdict(list)
with (args.folder / "choices.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    fields = ["network", "realization", "load_seed", "policy", "load", "budget"]
    writer.writerow(fields + ["seed", "anchor", "selection_auc", "report_auc"])
    for key, pair in cells.items():
        if set(pair) != {"uniform", "lrfsa"}:
            raise ValueError(f"Missing anchor for {key}")
        winner = max(("uniform", "lrfsa"), key=lambda a: pair[a]["selection_auc"])
        score = pair[winner]
        writer.writerow([*key, winner, score["selection_auc"], score["auc"]])
        means[key[:-1]].append(score["auc"])
with (args.folder / "means.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(fields + ["seeds", "mean_auc"])
    for key, values in means.items():
        writer.writerow([*key, len(values), mean(values)])

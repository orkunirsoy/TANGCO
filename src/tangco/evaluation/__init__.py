"""Select candidates independently per training seed, then average test AUC."""
from math import isfinite
from statistics import mean

ANCHORS = ("uniform", "lrfsa")
HEURISTICS = ("uniform", "degree", "load", "lrfsa")
SEEDS = {"instance": 5, "global": 3, "rule": 5, "nognn": 5, "family": 5,
         "pretrained_pla": 3, "cmaes": 5, "fixed_grid": 5, "one_round": 5}
FIGURE_METHODS = ("instance", "global", "rule", "nognn")


def fallback(row):
    return row["method"] in ("instance", "nognn", "cmaes", "fixed_grid", "one_round") and (
        float(row["validation_auc"]) <= float(row["anchor_validation_auc"])
    )


def select(rows, methods=FIGURE_METHODS, *, with_tlr=True):
    """Evaluate a single graph, load and budget. Return means and an audit trail."""
    candidates = {}
    for row in rows:
        key = row["method"], row["seed"], row["candidate"]
        if key in candidates:
            raise ValueError(f"Duplicate candidate {key}")
        for field in ("selection_auc", "report_auc", "validation_auc", "anchor_validation_auc"):
            if row[field] and not isfinite(float(row[field])):
                raise ValueError(f"Invalid {field} for {key}")
        candidates[key] = row

    def score(row):
        return float(row["selection_auc"])

    heur = {name: candidates["heur", "", name] for name in HEURISTICS}
    winner = max(heur.values(), key=score)
    means = {"heur": float(winner["report_auc"])}
    if with_tlr:
        means["tlr"] = float(candidates["tlr", "", "fixed"]["report_auc"])
    audit = [("heur", "", winner["candidate"], False, means["heur"])]
    for method in methods:
        count = SEEDS[method]
        reports = []
        for seed in range(count):
            options = []
            for anchor in ANCHORS:
                row = candidates[method, str(seed), anchor]
                use_anchor = fallback(row)
                # Replace both scores, never just the reported AUC.
                options.append((heur[anchor] if use_anchor else row, use_anchor))
            chosen, use_anchor = max(options, key=lambda item: score(item[0]))
            reports.append(float(chosen["report_auc"]))
            audit.append((method, seed, chosen["candidate"], use_anchor, reports[-1]))
        means[method] = mean(reports)
    if len(candidates) != len(HEURISTICS) + int(with_tlr) + 2 * sum(SEEDS[m] for m in methods):
        raise ValueError("Unexpected candidates")
    return means, audit

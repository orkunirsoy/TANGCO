"""RQ2. Evaluate transferred policies on the same targets as instance training."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduction.effectiveness import ROOT, SYN, REAL, LOADS, BUDGETS, save
from tangco.evaluation import select

OUT = ROOT / "build/transfer"
FAMILY_LOADS = ("uniform", "pareto")


def key(row):
    return row["network"], row["realization"], row["load"], float(row["budget"])


def read(name):
    with (ROOT / "results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def evaluate(method):
    family = method == "family"
    expected = {(n, r, l, b, s) for n in (SYN if family else [*SYN, *REAL])
                for r in (["09", "10"] if n in SYN else [""])
                for l in (FAMILY_LOADS if family else LOADS)
                for b in ([.75] if family else BUDGETS)
                for s in (SYN if family else ["global"])}
    benchmark = defaultdict(list)
    for row in read("effectiveness/scores"):
        benchmark[key(row)].append(row)
    groups = defaultdict(list)
    for row in read("transfer/" + method):
        row.update(method=method, validation_auc="", anchor_validation_auc="")
        groups[(*key(row), row["source"])].append(row)
    if set(groups) != expected:
        raise ValueError(f"Incomplete or unexpected {method} transfer grid")
    data, choices = [], []
    for (n, r, l, b, source), records in sorted(groups.items()):
        rows = benchmark[n, r, l, b] + records
        if len({x["load_seed"] for x in rows}) != 1:
            raise ValueError("Mismatched target loads")
        scores, audit = select(rows, ("instance", method), with_tlr=False)
        target = dict(network=n, realization=r, load=l, budget=b, source=source)
        data.append(dict(**target, **scores, delta=scores[method]-scores["heur"],
                         gap_to_instance=scores[method]-scores["instance"]))
        for name, seed, candidate, fallback, auc in audit:
            choices.append(dict(**target, method=name, seed=seed, candidate=candidate,
                                fallback=fallback, report_auc=auc))
    return data, choices


def summary(data):
    for kind, nets in [("Real", REAL), ("Synthetic", SYN)]:
        for load in (*LOADS, "All"):
            group = [x for x in data if x["network"] in nets and load in (x["load"], "All")]
            yield dict(target=kind, load=load, n=len(group),
                       **{m:mean(x[m] for x in group) for m in ("heur","global","instance","delta")},
                       wins=sum(x["delta"] > 1e-12 for x in group),
                       ties=sum(abs(x["delta"]) <= 1e-12 for x in group),
                       losses=sum(x["delta"] < -1e-12 for x in group))


def matrix(data, global_data):
    for load in FAMILY_LOADS:
        for source in (*SYN, "global", "instance"):
            row = dict(load=load, source=source)
            for net in SYN:
                group = [x for x in (data if source in SYN else global_data)
                         if x["network"] == net and x["load"] == load and x["budget"] == .75
                         and (source not in SYN or x["source"] == source)]
                if len(group) != 2:
                    raise ValueError((load, source, net))
                field = source if source not in SYN else "family"
                row[net] = mean(x[field]-x["heur"] for x in group)
            yield row


def table(name, header, rows):
    lines = [r"\begin{tabular}{@{}l" + "r"*(len(header)-1) + r"@{}}\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.append(r"\bottomrule\end{tabular}")
    (OUT / (name + ".tex")).write_text("\n".join(lines) + "\n")


def main():
    data, choices = evaluate("global")
    save("global", data, OUT)
    save("global_choices", choices, OUT)
    stats = list(summary(data))
    save("global_summary", stats, OUT)
    table("global", ["Targets", "Load", "$n$", "Heur.*", "Global", "Instance", "W/T/L"],
          [[x["target"], x["load"].title(), str(x["n"])] +
           [f"{x[m]:.4f}" for m in ("heur","global","instance")] +
           [f'{x["wins"]}/{x["ties"]}/{x["losses"]}'] for x in stats])
    family, choices = evaluate("family")
    save("family", family, OUT)
    save("family_choices", choices, OUT)
    rows = list(matrix(family, data))
    save("matrix", rows, OUT)
    for load in FAMILY_LOADS:
        table(load, ["Source", *SYN.values()],
              [[SYN.get(x["source"], x["source"].title())] +
               [f'${x[n]:+.4f}$' for n in SYN] for x in rows if x["load"] == load])


if __name__ == "__main__":
    main()

"""Assemble the numbered paper tables from the offline analyses."""

import csv
from pathlib import Path
from statistics import mean
from effectiveness import SYN, REAL, LOADS, BUDGETS

BUILD = Path(__file__).resolve().parents[1] / "build"
OUT = BUILD / "paper"


def rows(path):
    with (BUILD / (path + ".csv")).open() as f:
        return list(csv.DictReader(f))


def row(*fields):
    return " & ".join(fields) + r"\\"


def auc(v):
    return f"{float(v):.4f}".removeprefix("0")


def delta(x, digits=4):
    return "$" + f"{x:+.{digits}f}".replace("+0.", "+.").replace("-0.", "-.") + "$"


def counts(group, reverse=False):
    keys = ["win", "inconclusive", "loss"]
    return "/".join(
        str(sum(r["outcome"] == key for r in group))
        for key in (keys[::-1] if reverse else keys)
    )


def table(i, cols, lines, folder=OUT):
    body = [
        r"\begin{tabular}{@{}" + cols + r"@{}}",
        r"\toprule",
        *lines,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (folder / f"table_{i}.tex").write_text("\n".join(body) + "\n")


def primary(folder=OUT):
    values = {
        (r["network"], r["load"], float(r["budget"])): r
        for r in rows("effectiveness/table_1")
    }
    uncertain = {
        (r["network"], r["load"], float(r["budget"]))
        for r in rows("effectiveness/cells")
        if r["outcome"] == "inconclusive" and r["network"] in REAL
    }
    lines = []
    for nets in (SYN, REAL):
        if lines:
            lines.append(r"\midrule")
        lines.append(
            row(
                "Load",
                "$b$",
                *[
                    s.replace("Oregon AS", "Oregon").replace("OpenFlights", "OpenFl.")
                    for s in nets.values()
                ],
            )
        )
        for load in LOADS:
            lines.append(r"\midrule")
            for b in BUDGETS:
                cells = []
                for n in nets:
                    key = n, load, b
                    r = values[key]
                    d = float(r["delta"])
                    text = auc(d) if abs(d) >= 0.00005 else r"\approx 0"
                    pct = float(r["gain_pct"])
                    mark = r"^{\dagger}" if key in uncertain else ""
                    cells.append(f"$" + text + rf"\,({pct:.1f})" + mark + "$")
                lines.append(
                    row(load[:3].title() + "." if b == 0.5 else "", str(b), *cells)
                )
    table(1, "lcrrrrr", lines, folder)


def transfer():
    lines = [
        r"&\multicolumn{5}{c}{Target family}\\",
        r"\cmidrule(l){2-6}",
        row("Source", *SYN.values()),
        r"\midrule",
    ]
    for i, r in enumerate(x for x in rows("transfer/matrix") if x["load"] == "uniform"):
        if i == 5:
            lines.append(r"\midrule")
        cells = []
        for j, n in enumerate(SYN):
            value = delta(float(r[n]), 3)
            if i == j:
                value = r"{\boldmath " + value + "}"
            if 1 <= i <= 3 and 1 <= j <= 3:
                value = r"\cellcolor[gray]{.93}" + value
            cells.append(value)
        lines.append(
            row(
                {**SYN, "global": r"\methodpre", "instance": r"\method"}[r["source"]],
                *cells,
            )
        )
    table(2, "lrrrrr", lines)


def contrasts(i, data):
    def group(nets):
        subset = [r for r in data if r["network"] in nets]
        return delta(mean(float(r["delta"]) for r in subset)), counts(subset)

    header = [r"$\Delta$AUC", "W/I/L"]
    lines = [
        row("Synthetic", *header, "Real", *header),
        r"\cmidrule(r){1-3}\cmidrule(l){4-6}",
    ]
    for n, m in zip(SYN, REAL):
        lines.append(row(SYN[n], *group([n]), REAL[m], *group([m])))
    lines.extend([r"\midrule", row("All", *group(SYN), "All", *group(REAL))])
    table(i, r"lrr@{\hspace{1em}}lrr", lines)


def ablation():
    data = rows("comparisons/cells")
    lines = [
        r"& &\multicolumn{2}{c}{Free-vector optimization}&&\\",
        r"\cmidrule(lr){3-4}",
        row("Anchor", "TANGCO", "REINFORCE", "CMA-ES", "Heur.*", "W/I/L"),
        r"\midrule",
    ]
    for mode, label in [
        ("uniform", "Equal"),
        ("lrfsa", "LR-FSA"),
        ("selected", "Selected"),
    ]:

        def subset(method, ref):
            return [
                r
                for r in data
                if r["method"] == method and r["mode"] == mode and r["reference"] == ref
            ]

        a, b = [subset(m, "instance") for m in ("nognn", "cmaes")]
        if len(a) != 20 or len(b) != 20 or counts(a) != counts(b):
            raise ValueError(mode)

        def avg(group, k):
            return mean(float(r[k]) for r in group)

        base = avg(a, "reference_auc")

        def cell(v):
            return auc(v) + r"\,($" + f"{100*(v/base-1):.1f}" + r"$)"

        lines.append(
            row(
                label,
                auc(base),
                cell(avg(a, "auc")),
                cell(avg(b, "auc")),
                cell(avg(subset("nognn", "heur"), "reference_auc")),
                counts(a, True),
            )
        )
    table(4, "lrrrrr", lines)


def sensitivity():
    data = {(r["case"], r["method"]): r for r in rows("robustness/summary")}
    lines = [row("Setting", "Heur.*", r"\methodpre", r"\method", "W/I/L")]

    def heading(s):
        lines.append(r"\midrule\multicolumn{5}{@{}l}{\textit{" + s + r"}}\\")

    def add(k, label, method="instance"):
        r = data[k, method]
        scores = [
            r["mean_heur"],
            (
                data[k, "global"]["mean_auc"]
                if k != "maxload" or method == "random_trained"
                else None
            ),
            r["mean_auc"],
        ]
        best = max(float(x) for x in scores if x)

        def cell(x):
            if not x:
                return "---"
            return r"\textbf{" + auc(x) + "}" if float(x) == best else auc(x)

        lines.append(
            row(
                label,
                *map(cell, scores),
                "/".join(r[x] for x in ("wins", "inconclusive", "losses")),
            )
        )

    heading("Topology-dependent initial loads")
    add("betweenness", "Betweenness centrality")
    heading("Initial loads sampled from domain data")
    add("tntp", "Traffic flows (TNTP)")
    add("activsg", "Power demand (ACTIVSg)")
    heading("Load redistribution among surviving neighbors")
    add("degree", "Proportional to degree")
    add("residual", "Proportional to residual capacity")
    heading("Max-load attack (highest initial loads fail first)")
    add("maxload", "Without retraining", "random_trained")
    add("maxload", "Retrained for max-load attacks")
    heading("Traffic loads matched to the Chicago road network")
    add("chicago075", "Chicago, $b=0.75$")
    add("chicago1", "Chicago, $b=1.00$")
    table(5, "lrrrr", lines)


def rules():
    data = {
        r["network"]: r
        for r in rows("rules/comparison")
        if r["realization"] in ("", "01")
        and r["load"] == "uniform"
        and float(r["budget"]) == 0.75
    }
    lines = []
    for nets, label in [(SYN, "Synthetic"), (REAL, "Real")]:
        if lines:
            lines.append(r"\midrule")
        lines.extend([row(label, *nets.values()), r"\midrule"])
        for k, name in [
            ("heur", "Heur.*"),
            ("tlr", r"\tlr"),
            ("pla", "PLA"),
            ("instance", r"\method"),
        ]:
            lines.append(row(name, *[auc(data[n][k]) for n in nets]))
    table(6, "lrrrrr", lines)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    primary()
    transfer()
    contrasts(3, rows("transfer/global"))
    ablation()
    sensitivity()
    rules()
    contrasts(
        7,
        [
            r
            for r in rows("rules/intervals")
            if r["rule"] == "pla" and r["reference"] == "instance"
        ],
    )
    anchors = (BUILD / "rules/table_anchors.tex").read_text()
    (OUT / "table_8.tex").write_text(
        anchors[
            anchors.index(r"\begin{tabular*}") : anchors.index(r"\end{tabular*}")
            + len(r"\end{tabular*}")
        ]
        + "\n"
    )
    depth = (
        (BUILD / "depth/uniform.tex")
        .read_text()
        .replace("Anchor", "Equal")
        .replace("$K=", "$K{=}")
    )
    (OUT / "table_9.tex").write_text(depth)

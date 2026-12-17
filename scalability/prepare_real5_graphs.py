#!/usr/bin/env python3
"""Stage the five paper real-world graphs as edgelists under scalability/graphs/real/.

Uses the same loaders as the training stack (build_graph / load_edgelist_graph)
without modifying tangco.engine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "real5_suite_manifest.json"
DEFAULT_OUT = Path(__file__).resolve().parent / "graphs" / "real"


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (ROOT / p)


def _write_edgelist(path: Path, edges: list[tuple[int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for u, v in edges:
            fh.write(f"{int(u)} {int(v)}\n")


def prepare_one(job: dict, out_root: Path, *, skip_existing: bool) -> Path:
    from tangco.engine.experiment import build_graph
    from tangco.engine.graphs import load_edgelist_graph

    out = out_root / f"{job['graph_id']}.edgelist"
    meta_out = out_root / f"{job['graph_id']}_metadata.json"
    if skip_existing and out.is_file() and meta_out.is_file():
        print(f"[skip] {job['graph_id']}")
        return out

    src = job["source"]
    graph_type = str(src["graph_type"])
    src_path = _resolve(str(src["path"]))
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing source graph: {src_path}")

    if graph_type == "edgelist":
        neighbors, n, edges = load_edgelist_graph(src_path)
    elif graph_type == "western_us_power":
        neighbors, n, edges = build_graph(
            {"graph_type": "western_us_power"}, src_path.parent
        )
    elif graph_type == "oregon_as":
        neighbors, n, edges = build_graph(
            {"graph_type": "oregon_as"}, src_path.parent
        )
    else:
        raise ValueError(f"Unsupported graph_type {graph_type!r}")

    e = len(edges)
    mean_degree = 2.0 * e / n if n else float("nan")
    _write_edgelist(out, edges)
    meta = {
        "graph_id": job["graph_id"],
        "display_name": job.get("display_name", job["graph_id"]),
        "family": "real",
        "source": src,
        "n_nodes": int(n),
        "n_edges": int(e),
        "mean_degree": float(mean_degree),
        "staged_edgelist": str(out.relative_to(ROOT)),
    }
    meta_out.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[ok] {job['graph_id']} ({job.get('display_name')}) "
        f"N={n} E={e} k̄={mean_degree:.3f} -> {out}"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    jobs = list(manifest["jobs"])
    if args.only:
        want = set(args.only)
        jobs = [j for j in jobs if j["graph_id"] in want]

    for job in jobs:
        prepare_one(job, args.output_root, skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()

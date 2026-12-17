#!/usr/bin/env python3
"""Download and preprocess the five paper real networks into data/real/.

Writes the exact filenames expected by configs/paper/*.json:
  power.gml, oregon1_010331.txt,
  chicago_road.edgelist, openflights.edgelist, rocketfuel_as1221.edgelist

Power and Oregon are stored in upstream form (LCC is applied at load time in
tangco.experiment.build_graph). The three *.edgelist files are fully cleaned
(undirected, no loops, LCC, relabel 0..N-1) to match the paper pipeline.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
import tarfile
import zipfile
from pathlib import Path
from download import download as _download

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "real"
CACHE = ROOT / "data" / "real" / ".cache"

# Exact names / URLs (see THIRD_PARTY_NOTICES.md).
POWER_GML = "https://networkdata.ics.uci.edu/data/power/power.gml"
OREGON_GZ = "https://snap.stanford.edu/data/oregon1_010331.txt.gz"
CHICAGO_ZIP = "https://networks.skewed.de/net/chicago_road/files/chicago_road.csv.zip"
OPENFLIGHTS_ZIP = "https://networks.skewed.de/net/openflights/files/openflights.csv.zip"
ROCKETFUEL_TAR = (
    "https://research.cs.washington.edu/networking/rocketfuel/maps/"
    "rocketfuel_maps_cch.tar.gz"
)

# Paper sizes after the documented pipeline (LCC / cleaned edgelist).
EXPECT = {
    "power.gml": (4941, 6594),  # after LCC in build_graph
    "oregon1_010331.txt": (10670, 22002),
    "chicago_road.edgelist": (12979, 20627),
    "openflights.edgelist": (3188, 18833),
    "rocketfuel_as1221.edgelist": (3515, 4322),
}


def _clean(G: nx.Graph) -> nx.Graph:
    G = nx.Graph(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    lcc = max(nx.connected_components(G), key=len)
    return nx.convert_node_labels_to_integers(G.subgraph(lcc).copy(), ordering="sorted")


def _write_edgelist(G: nx.Graph, path: Path) -> None:
    with path.open("w") as fh:
        for u, v in sorted(G.edges()):
            a, b = (u, v) if u < v else (v, u)
            fh.write(f"{a} {b}\n")


def _netzschleuder_edges(zip_path: Path) -> nx.Graph:
    G = nx.Graph()
    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if n.endswith("edges.csv"))
        with zf.open(name) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8")
            for row in csv.reader(text):
                if not row or row[0].lstrip().startswith("#"):
                    continue
                G.add_edge(int(row[0]), int(row[1]))
    return G


def _rocketfuel_1221(tar_path: Path) -> nx.Graph:
    G = nx.Graph()
    with tarfile.open(tar_path, "r:gz") as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith("1221.cch"))
        f = tf.extractfile(member)
        assert f is not None
        for line in io.TextIOWrapper(f, encoding="latin-1"):
            m = re.match(r"\s*(-?\d+)\s+@", line)
            if not m:
                continue
            uid = int(m.group(1))
            if uid < 0:
                continue
            arrow = line.find("->")
            if arrow < 0:
                continue
            for nbr in re.findall(r"<(-?\d+)>", line[arrow:]):
                nbr_i = int(nbr)
                if nbr_i >= 0:
                    G.add_edge(uid, nbr_i)
    return G


def _check(path: Path, n: int, m: int, label: str) -> None:
    if path.suffix == ".gml":
        G = nx.read_gml(str(path), label="id")
        G = nx.convert_node_labels_to_integers(G)
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        got_n, got_m = G.number_of_nodes(), G.number_of_edges()
    elif path.name.startswith("oregon"):
        G = nx.read_edgelist(str(path), nodetype=int, comments="#")
        G = nx.convert_node_labels_to_integers(G)
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        got_n, got_m = G.number_of_nodes(), G.number_of_edges()
    else:
        edges = []
        with path.open() as fh:
            for line in fh:
                a, b = line.split()[:2]
                edges.append((int(a), int(b)))
        got_n = 1 + max(max(u, v) for u, v in edges)
        got_m = len(edges)
    if (got_n, got_m) != (n, m):
        raise SystemExit(
            f"{label}: expected N={n} E={m}, got N={got_n} E={got_m} ({path})"
        )
    print(f"  ok {label}: N={got_n} E={got_m}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    # 1) Western US power grid (Newman GML; LCC at load time).
    power_path = OUT / "power.gml"
    _download(POWER_GML, CACHE / "power.gml")
    power_path.write_bytes((CACHE / "power.gml").read_bytes())
    _check(power_path, *EXPECT["power.gml"], "us_power")

    # 2) SNAP Oregon-1 (raw SNAP list; LCC at load time).
    oregon_gz = _download(OREGON_GZ, CACHE / "oregon1_010331.txt.gz")
    oregon_path = OUT / "oregon1_010331.txt"
    with gzip.open(oregon_gz, "rt") as src, oregon_path.open("w") as dst:
        dst.write(src.read())
    _check(oregon_path, *EXPECT["oregon1_010331.txt"], "oregon_as")

    # 3–4) Netzschleuder graphs -> cleaned edgelists.
    for name, url, out_name in (
        ("chicago_road", CHICAGO_ZIP, "chicago_road.edgelist"),
        ("openflights", OPENFLIGHTS_ZIP, "openflights.edgelist"),
    ):
        zpath = _download(url, CACHE / f"{name}.csv.zip")
        H = _clean(_netzschleuder_edges(zpath))
        out = OUT / out_name
        _write_edgelist(H, out)
        _check(out, *EXPECT[out_name], name)

    # 5) Rocketfuel AS1221 -> cleaned edgelist.
    rtar = _download(ROCKETFUEL_TAR, CACHE / "rocketfuel_maps_cch.tar.gz")
    H = _clean(_rocketfuel_1221(rtar))
    out = OUT / "rocketfuel_as1221.edgelist"
    _write_edgelist(H, out)
    _check(out, *EXPECT["rocketfuel_as1221.edgelist"], "rocketfuel_as1221")

    print(f"\nWrote five networks under {OUT}")


if __name__ == "__main__":
    main()

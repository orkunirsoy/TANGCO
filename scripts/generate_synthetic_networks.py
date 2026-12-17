#!/usr/bin/env python3
"""
Generate synthetic networks for cascading-failure experiments (see synthetic_network_experiment_spec.md).

Examples:
    python scripts/generate_synthetic_networks.py er --realizations 1-10
    python scripts/generate_synthetic_networks.py powerlaw_cm --realizations 1
    python scripts/generate_synthetic_networks.py clustered_powerlaw_cm --realizations 1
    python scripts/generate_synthetic_networks.py core_periphery_dcsbm --realizations 1
    python scripts/generate_synthetic_networks.py random_geometric --realizations 1
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import igraph as ig
import numpy as np

# --- shared experiment constants (spec section 2.2) ---

N = 5000
TARGET_K = 12.0
TARGET_M = int(N * TARGET_K / 2)  # 30000
K_TOL = 0.25
M_TOL = int(K_TOL * N / 2)
SEED_BASE = 20260701

OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "Network Datasets" / "synthetic" / "common_config"

FAMILY_ID = {"er": 1, "powerlaw_cm": 2, "clustered_powerlaw_cm": 3, "core_periphery_dcsbm": 4, "random_geometric": 5}
OUT_DIR = {
    "er": "er",
    "powerlaw_cm": "powerlaw_cm",
    "clustered_powerlaw_cm": "clustered_powerlaw_cm",
    "core_periphery_dcsbm": "core_periphery_dcsbm",
    "random_geometric": "random_geometric",
}

# power-law CM — shared bounds for sampling and MLE validation
PL_GAMMA_TARGET = 2.5
PL_GAMMA_SAMPLE = 2.5
PL_KMIN = 5
PL_KMAX = 350
PL_GAMMA_PRESERVE_TOL = 0.05  # max |alpha_after - alpha_before| over [PL_KMIN, PL_KMAX]
PL_MLE_MIN_TAIL = 50          # minimum degrees in [PL_KMIN, PL_KMAX] for MLE

# clustered power-law CM — Miller–Newman triangle/stub model
CL_PHI_GRID = (0.80, 0.90, 1.00)
CL_CLUSTERING_METRIC = "average_local"
CL_C_TARGET = 0.15  # target average local clustering coefficient
CL_C_LO = 0.13
CL_C_HI = 0.17
CL_C_IMPROVEMENT_MIN = 0.08  # avg local Cc should exceed source power-law CM by at least this

# core-periphery DCSBM
CP_N_CORE = 1000
CP_OMEGA = np.array([[3.0, 1.0], [1.0, 0.3]])
CP_THETA_SIGMA = 0.5
CP_THETA_CLIP = (0.25, 4.0)
CP_RHO_RATIO_MIN = 5.0
CP_ISOLATE_MAX_FRAC = 0.01

# random geometric graph
RG_R_INIT = float(np.sqrt(TARGET_K / (np.pi * N)))
RG_EDGE_LEN_TOL = 1e-9

# Curated-set overrides. These remain inactive for the original common-config
# CLI, preserving its generation and validation behavior.
CURATED_MODE = False
CURATED_GRAPH_ID: str | None = None
CURATED_N_BAND: tuple[int, int] | None = None
CURATED_K_BAND: tuple[float, float] | None = None
CURATED_TAKE_LCC = False
CURATED_NO_DIAGNOSTICS = False
# Curated inventories: allow more CM+simplify+LCC distortion than Phase-0.
PL_CV_REL_SHIFT_TOL = 0.20
PL_MAX_RETAIN_MIN = 0.70
CURATED_PL_GAMMA_PRESERVE_TOL = 0.15
CURATED_PL_CV_REL_SHIFT_TOL = 0.40
CURATED_PL_MAX_RETAIN_MIN = 0.50


def seed_for(family: str, rid: int, attempt: int = 0) -> int:
    return SEED_BASE + 1000 * FAMILY_ID[family] + rid + 10_000 * attempt


def rng_for(family: str, rid: int, attempt: int) -> np.random.Generator:
    s = seed_for(family, rid, attempt)
    random.seed(s)
    np.random.seed(s)
    return np.random.default_rng(s)


def mean_k(g: ig.Graph) -> float:
    return 2 * g.ecount() / g.vcount()


def avg_local_clustering(g: ig.Graph) -> float:
    return float(g.transitivity_avglocal_undirected(mode="zero"))


def hard_check(g: ig.Graph) -> tuple[bool, list[str]]:
    notes: list[str] = []
    ok = True
    k = mean_k(g)
    m = g.ecount()

    checks = [
        (g.vcount() == N, f"N={g.vcount()}"),
        (not g.is_directed(), "directed"),
        (g.is_simple(), "not simple"),
        (g.is_connected(), "disconnected"),
        (abs(k - TARGET_K) <= K_TOL, f"k_mean={k:.4f}"),
        (abs(m - TARGET_M) <= M_TOL, f"M={m}"),
        (min(g.degree()) > 0, "isolates"),
    ]
    for passed, msg in checks:
        if not passed:
            ok = False
            notes.append(msg)
    return ok, notes


def curated_hard_check(g: ig.Graph) -> tuple[bool, list[str]]:
    """Validate a curated candidate against its assigned realized-value cell."""
    if CURATED_N_BAND is None or CURATED_K_BAND is None:
        raise RuntimeError("Curated N/degree bands were not configured")
    n_lo, n_hi = CURATED_N_BAND
    k_lo, k_hi = CURATED_K_BAND
    k = mean_k(g)
    checks = [
        (n_lo <= g.vcount() <= n_hi, f"N={g.vcount()} outside [{n_lo}, {n_hi}]"),
        (not g.is_directed(), "directed"),
        (g.is_simple(), "not simple"),
        (g.is_connected(), "disconnected"),
        (k_lo <= k <= k_hi, f"k_mean={k:.4f} outside [{k_lo}, {k_hi}]"),
        (g.vcount() > 0 and min(g.degree()) > 0, "isolates"),
    ]
    return all(passed for passed, _ in checks), [msg for passed, msg in checks if not passed]


def candidate_hard_check(g: ig.Graph) -> tuple[bool, list[str]]:
    return curated_hard_check(g) if CURATED_MODE else hard_check(g)


def maybe_take_lcc(g: ig.Graph) -> tuple[ig.Graph, np.ndarray, dict[str, Any]]:
    """Return the candidate/LCC, original vertex IDs, and retention provenance."""
    sampled_n, sampled_m = g.vcount(), g.ecount()
    sampled_deg = np.asarray(g.degree(), dtype=np.int64)
    if CURATED_MODE and CURATED_TAKE_LCC and not g.is_connected():
        components = g.connected_components()
        keep = np.asarray(max(components, key=len), dtype=np.int64)
        out = g.induced_subgraph(keep.tolist(), implementation="create_from_scratch")
    else:
        keep = np.arange(sampled_n, dtype=np.int64)
        out = g
    realized_deg = np.asarray(out.degree(), dtype=np.int64)
    info = {
        "pre_lcc_N": sampled_n,
        "pre_lcc_M": sampled_m,
        "pre_lcc_mean_degree": float(sampled_deg.mean()) if sampled_n else 0.0,
        "post_lcc_N": out.vcount(),
        "post_lcc_M": out.ecount(),
        "post_lcc_mean_degree": mean_k(out) if out.vcount() else 0.0,
        "lcc_retained_fraction": out.vcount() / sampled_n if sampled_n else 0.0,
        "lcc_applied": out.vcount() != sampled_n,
        "post_lcc_degree_cv": (
            float(realized_deg.std() / realized_deg.mean())
            if len(realized_deg) and realized_deg.mean() > 0
            else 0.0
        ),
    }
    return out, keep, info


def diagnostics(g: ig.Graph) -> dict[str, Any]:
    deg = np.array(g.degree(), dtype=np.int64)
    x = np.sort(deg.astype(float))
    gini = float((2 * np.sum(np.arange(1, len(x) + 1) * x) / (len(x) * x.sum())) - (len(x) + 1) / len(x)) if x.sum() else 0.0
    return {
        "N": g.vcount(),
        "M": g.ecount(),
        "mean_degree": mean_k(g),
        "min_degree": int(deg.min()),
        "max_degree": int(deg.max()),
        "median_degree": float(np.median(deg)),
        "std_degree": float(deg.std()),
        "degree_cv": float(deg.std() / deg.mean()) if deg.mean() else 0.0,
        "degree_gini": gini,
        "connected": g.is_connected(),
        "num_components": len(g.connected_components()),
        "average_clustering_coefficient": float(g.transitivity_avglocal_undirected(mode="zero")),
        "global_transitivity": float(g.transitivity_undirected(mode="zero")),
        "degree_assortativity": float(g.assortativity_degree(directed=False)) if g.ecount() else float("nan"),
        "average_shortest_path_length": float(g.average_path_length(directed=False)),
        "diameter": int(g.diameter(directed=False)),
        "edge_density": 2 * g.ecount() / (g.vcount() * (g.vcount() - 1)),
    }


def write_edgelist(g: ig.Graph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for u, v in g.get_edgelist():
            if u < v:
                f.write(f"{u} {v}\n")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def write_degrees(degrees: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "degree"])
        for i, d in enumerate(degrees):
            w.writerow([i, int(d)])


def write_blocks(blocks: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "block"])
        for i, b in enumerate(blocks):
            w.writerow([i, "core" if b == 0 else "periphery"])


def write_positions(xy: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "x", "y"])
        for i, (x, y) in enumerate(xy):
            w.writerow([i, float(x), float(y)])


def append_diag_row(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows, fields = [], []
    if csv_path.exists():
        with csv_path.open(newline="") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
    for k in row:
        if k not in fields:
            fields.append(k)
    rows.append({k: row.get(k, "") for k in fields})
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def save_graph(
    family: str,
    rid: int,
    g: ig.Graph,
    seed: int,
    attempts: int,
    params: dict,
    diag: dict,
    out_root: Path,
    stem: str,
    extra_meta: dict | None = None,
    sidecars: dict[str, Callable[[Path], None]] | None = None,
    validation: tuple[bool, list[str]] | None = None,
) -> dict[str, Any]:
    if validation is not None:
        ok, notes = validation
    else:
        ok, notes = candidate_hard_check(g)

    out = out_root / OUT_DIR[family]
    write_edgelist(g, out / f"{stem}.edgelist")
    meta = {
        "family": family,
        "realization_id": rid,
        "seed": seed,
        "N": g.vcount() if CURATED_MODE else N,
        "target_mean_degree": TARGET_K,
        "target_edges": TARGET_M,
        "realized_edges": g.ecount(),
        "realized_mean_degree": mean_k(g),
        "connected": g.is_connected(),
        "simple": g.is_simple(),
        "generation_parameters": params,
        "generation_attempts": attempts,
        "validation_passed": ok,
        "validation_notes": notes,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if CURATED_MODE:
        meta.update(
            {
                "graph_id": CURATED_GRAPH_ID,
                "sampled_N": N,
                "realized_N": g.vcount(),
                "target_N_band": list(CURATED_N_BAND or ()),
                "target_mean_degree_band": list(CURATED_K_BAND or ()),
                "largest_connected_component_policy": CURATED_TAKE_LCC,
            }
        )
    if extra_meta:
        meta.update(extra_meta)
    write_json(out / f"{stem}_metadata.json", meta)

    for name, writer in (sidecars or {}).items():
        writer(out / name)

    row = {
        "family": family,
        "realization_id": rid,
        "seed": seed,
        "generation_attempts": attempts,
        "validation_passed": ok,
        "validation_notes": "; ".join(notes),
        **diag,
        **{k: v for k, v in (extra_meta or {}).items() if k not in ("degree_sequence_file",)},
    }
    if not (CURATED_MODE and CURATED_NO_DIAGNOSTICS):
        diag_name = "diagnostics_curated_64.csv" if CURATED_MODE else "diagnostics_common_config.csv"
        append_diag_row(out_root / diag_name, row)
    return row


# --- generators ---


def generate_er(rid: int, max_attempts: int = 200) -> tuple[ig.Graph, int, int, dict]:
    p = TARGET_K / (N - 1)
    for attempt in range(1, max_attempts + 1):
        rng_for("er", rid, attempt)
        g = ig.Graph.Erdos_Renyi(n=N, p=p, directed=False)
        g.simplify(loops=True, multiple=True)
        g, _, lcc_info = maybe_take_lcc(g)
        if candidate_hard_check(g)[0]:
            return g, seed_for("er", rid, attempt), attempt, {
                "p": p,
                "model": "G(N,p)",
                **(lcc_info if CURATED_MODE else {}),
            }
    raise RuntimeError(f"ER realization {rid}: failed after {max_attempts} attempts")


def pl_mle_gamma(
    deg: np.ndarray, k_min: int | None = None, k_max: int | None = None
) -> tuple[float, float]:
    """
    Discrete power-law MLE (Clauset et al.) on degrees in [k_min, k_max].

    Uses the same bounds as degree sampling. Both the sampled sequence and the
    realized network degrees are fit over [PL_KMIN, PL_KMAX] so the before/after
    exponents refer to the same truncated distribution.
    """
    k_min = PL_KMIN if k_min is None else int(k_min)
    k_max = PL_KMAX if k_max is None else int(k_max)
    tail = deg[(deg >= k_min) & (deg <= k_max)]
    if len(tail) < PL_MLE_MIN_TAIL:
        return float("nan"), float("nan")

    fit = ig.power_law_fit(tail.tolist(), xmin=k_min, method="discrete", p_precision=0.05)
    alpha = float(fit.alpha)
    sigma = (alpha - 1.0) / np.sqrt(len(tail))
    return alpha, float(sigma)


def pl_accept(g: ig.Graph, sampled_deg: np.ndarray, target_k: float | None = None) -> tuple[bool, list[str]]:
    """Accept if mean degree ~ target and CM+simplify preserved the sampled tail exponent."""
    notes: list[str] = []
    if CURATED_MODE:
        ok_basic, basic_notes = curated_hard_check(g)
        if not ok_basic:
            notes.extend(basic_notes)
    else:
        k_target = TARGET_K if target_k is None else target_k
        k = mean_k(g)
        if abs(k - k_target) > K_TOL:
            notes.append(f"k_mean={k:.4f} (target {k_target} ± {K_TOL})")

    realized = np.array(g.degree(), dtype=np.int64)
    alpha_before, sigma_before = pl_mle_gamma(sampled_deg)
    alpha_after, sigma_after = pl_mle_gamma(realized)

    if np.isnan(alpha_before) or np.isnan(alpha_after):
        notes.append("gamma MLE fit failed (too few degrees in fit window)")
    else:
        shift = abs(alpha_after - alpha_before)
        sigma_combined = float(np.sqrt(sigma_before**2 + sigma_after**2))
        gamma_tol = CURATED_PL_GAMMA_PRESERVE_TOL if CURATED_MODE else PL_GAMMA_PRESERVE_TOL
        allowed = max(gamma_tol, 2.0 * sigma_combined)
        if shift > allowed:
            notes.append(
                f"gamma shift={shift:.3f} (sampled={alpha_before:.3f}, "
                f"realized={alpha_after:.3f}, allowed {allowed:.3f})"
            )
    if CURATED_MODE and len(realized):
        sampled_mean = float(sampled_deg.mean())
        realized_mean = float(realized.mean())
        sampled_cv = float(sampled_deg.std() / sampled_mean) if sampled_mean > 0 else 0.0
        realized_cv = float(realized.std() / realized_mean) if realized_mean > 0 else 0.0
        cv_shift = abs(realized_cv - sampled_cv) / max(sampled_cv, 1e-12)
        max_retain = float(realized.max() / max(int(sampled_deg.max()), 1))
        cv_tol = CURATED_PL_CV_REL_SHIFT_TOL
        max_retain_min = CURATED_PL_MAX_RETAIN_MIN
        if cv_shift > cv_tol:
            notes.append(
                f"degree_cv relative shift={cv_shift:.3f} > {cv_tol}"
            )
        if max_retain < max_retain_min:
            notes.append(
                f"max-degree retention={max_retain:.3f} < {max_retain_min}"
            )

    return len(notes) == 0, notes


def _pl_sample_degrees(rng: np.random.Generator) -> np.ndarray | None:
    """Sample truncated power-law degrees; enforce even sum only."""
    ks = np.arange(PL_KMIN, PL_KMAX + 1)
    p = ks ** -PL_GAMMA_SAMPLE
    p /= p.sum()
    deg = rng.choice(ks, size=N, replace=True, p=p)
    if deg.sum() % 2:
        i = rng.integers(N)
        if deg[i] < PL_KMAX:
            deg[i] += 1
        elif deg[i] > PL_KMIN:
            deg[i] -= 1
        else:
            return None
    return deg if deg.sum() % 2 == 0 else None


def generate_powerlaw_cm(
    rid: int, max_attempts: int = 2000
) -> tuple[ig.Graph, int, int, dict, np.ndarray, np.ndarray]:
    print(f"  sampling up to {max_attempts} attempts ...", flush=True)
    for attempt in range(1, max_attempts + 1):
        if attempt == 1 or attempt % 50 == 0:
            print(f"  attempt {attempt}/{max_attempts} ...", flush=True)

        rng = rng_for("powerlaw_cm", rid, attempt)
        deg = _pl_sample_degrees(rng)
        if deg is None:
            continue

        g = ig.Graph.Degree_Sequence(deg.tolist(), method="configuration")
        g.simplify(combine_edges=None, loops=True, multiple=True)
        g, _, lcc_info = maybe_take_lcc(g)
        ok, fail_notes = pl_accept(g, deg)
        if not ok:
            if attempt == 1 or attempt % 50 == 0:
                print(f"    rejected: {'; '.join(fail_notes)}", flush=True)
            continue

        realized = np.array(g.degree(), dtype=np.int64)
        alpha_before, sigma_before = pl_mle_gamma(deg)
        alpha_after, sigma_after = pl_mle_gamma(realized)
        shift = abs(alpha_after - alpha_before)
        print(
            f"  accepted on attempt {attempt}: k={mean_k(g):.3f}, "
            f"gamma sampled={alpha_before:.3f}, realized={alpha_after:.3f}, shift={shift:.3f}",
            flush=True,
        )
        curated_params = (
            {
                "sampled_degree_cv": float(deg.std() / deg.mean()),
                "sampled_max_degree": int(deg.max()),
                "realized_degree_cv": float(realized.std() / realized.mean()),
                "realized_max_degree": int(realized.max()),
                **lcc_info,
            }
            if CURATED_MODE
            else {}
        )
        params = {
            "gamma_target": PL_GAMMA_TARGET,
            "gamma_sample": PL_GAMMA_SAMPLE,
            "gamma_mle_before": alpha_before,
            "gamma_mle_after": alpha_after,
            "gamma_mle_sigma_before": sigma_before,
            "gamma_mle_sigma_after": sigma_after,
            "gamma_mle_shift": shift,
            "gamma_preserve_tol": PL_GAMMA_PRESERVE_TOL,
            "k_min": PL_KMIN,
            "k_max": PL_KMAX,
            "sampled_sequence_mean": float(deg.mean()),
            "model": "configuration_simplify",
            "gamma_estimation": "discrete_mle_preservation",
            **curated_params,
        }
        return g, seed_for("powerlaw_cm", rid, attempt), attempt, params, deg, realized

    raise RuntimeError(
        f"powerlaw_cm realization {rid}: failed after {max_attempts} attempts "
        f"(k_min={PL_KMIN}, k_max={PL_KMAX}, gamma_sample={PL_GAMMA_SAMPLE}, "
        f"gamma_target={PL_GAMMA_TARGET})"
    )


def _powerlaw_stem(rid: int) -> str:
    gl = str(PL_GAMMA_TARGET).replace(".", "p")
    return f"powerlaw_cm_n{N}_k{int(TARGET_K)}_gamma{gl}_realization_{rid:02d}"


def load_powerlaw_source_degrees(out_root: Path, rid: int) -> np.ndarray:
    path = out_root / OUT_DIR["powerlaw_cm"] / f"{_powerlaw_stem(rid)}_degrees.csv"
    if not path.exists():
        raise FileNotFoundError(f"Source degrees not found: {path}")
    degs = np.zeros(N, dtype=np.int64)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            degs[int(row["node_id"])] = int(row["degree"])
    if degs.shape[0] != N:
        raise ValueError(f"Expected {N} source degrees, got {degs.shape[0]}")
    return degs


def load_powerlaw_source_clustering(out_root: Path, rid: int) -> tuple[float, float]:
    """Return (source avg local Cc, source global transitivity) from powerlaw_cm graph."""
    path = out_root / OUT_DIR["powerlaw_cm"] / f"{_powerlaw_stem(rid)}.edgelist"
    if not path.exists():
        raise FileNotFoundError(f"Source power-law graph not found: {path}")
    g = ig.Graph.Read_Edgelist(str(path), directed=False)
    return avg_local_clustering(g), float(g.transitivity_undirected(mode="zero"))


def _repair_triangle_corners_mod3(t: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Adjust t_i minimally so sum(t) is divisible by 3."""
    t = t.astype(np.int64, copy=True)
    cap = k // 2
    remainder = int(t.sum() % 3)
    if remainder == 0:
        return t

    def _remove(total: int) -> np.ndarray | None:
        tt = t.copy()
        left = total
        for i in np.argsort(-tt):
            if left == 0:
                break
            take = min(left, int(tt[i]))
            tt[i] -= take
            left -= take
        return tt if left == 0 and tt.sum() % 3 == 0 else None

    def _add(total: int) -> np.ndarray | None:
        tt = t.copy()
        slack = cap - tt
        left = total
        for i in np.argsort(-slack):
            if left == 0:
                break
            take = min(left, int(slack[i]))
            tt[i] += take
            left -= take
        return tt if left == 0 and tt.sum() % 3 == 0 else None

    if remainder == 1:
        for fn in (_remove(1), _add(2)):
            if fn is not None:
                return fn
    elif remainder == 2:
        for fn in (_remove(2), _add(1)):
            if fn is not None:
                return fn
    return t


def _assign_triangle_corners(k: np.ndarray, phi: float) -> np.ndarray:
    cap = k // 2
    t = np.round(phi * cap).astype(np.int64)
    np.clip(t, 0, cap, out=t)
    return _repair_triangle_corners_mod3(t, k)


def _wire_miller_newman(k: np.ndarray, t: np.ndarray, rng: np.random.Generator) -> ig.Graph | None:
    if int(t.sum()) % 3 != 0:
        return None
    s = k - 2 * t
    if np.any(s < 0) or int(s.sum()) % 2 != 0:
        return None

    tri_stubs: list[int] = []
    for i, ti in enumerate(t):
        tri_stubs.extend([i] * int(ti))
    rng.shuffle(tri_stubs)
    edges: list[tuple[int, int]] = []
    for j in range(0, len(tri_stubs), 3):
        a, b, c = tri_stubs[j], tri_stubs[j + 1], tri_stubs[j + 2]
        edges.extend([(a, b), (b, c), (c, a)])

    single: list[int] = []
    for i, si in enumerate(s):
        single.extend([i] * int(si))
    rng.shuffle(single)
    for j in range(0, len(single), 2):
        edges.append((single[j], single[j + 1]))

    g = ig.Graph(n=len(k), edges=edges, directed=False)
    g.simplify(loops=True, multiple=True)
    return g


def _degree_preservation_errors(source: np.ndarray, realized: np.ndarray) -> dict[str, float]:
    diff = np.abs(realized.astype(np.int64) - source.astype(np.int64))
    return {
        "degree_preservation_error_L1": float(diff.sum()),
        "degree_preservation_error_max": float(diff.max()),
    }


def _clustering_selection_score(c: float) -> tuple[float, bool]:
    """Lower is better. In-band candidates sort before out-of-band."""
    if CL_C_LO <= c <= CL_C_HI:
        return abs(c - CL_C_TARGET), True
    if c < CL_C_LO:
        return 100.0 + (CL_C_LO - c), False
    return 100.0 + (c - CL_C_HI), False


def cl_hard_check(g: ig.Graph, source_deg: np.ndarray) -> tuple[bool, list[str]]:
    """Hard checks relative to source power-law CM degrees (MN+simplify loses edges)."""
    notes: list[str] = []
    ok = True
    source_k = float(source_deg.mean())
    source_m = int(source_deg.sum() // 2)
    k = mean_k(g)
    m = g.ecount()

    checks = [
        (g.vcount() == N, f"N={g.vcount()}"),
        (not g.is_directed(), "directed"),
        (g.is_simple(), "not simple"),
        (g.is_connected(), "disconnected"),
        (abs(k - source_k) <= K_TOL, f"k_mean={k:.4f} (source {source_k:.4f} ± {K_TOL})"),
        (abs(m - source_m) <= M_TOL, f"M={m} (source {source_m} ± {M_TOL})"),
        (min(g.degree()) > 0, "isolates"),
    ]
    for passed, msg in checks:
        if not passed:
            ok = False
            notes.append(msg)
    return ok, notes


def cl_accept(g: ig.Graph, source_deg: np.ndarray, source_avg_cc: float) -> tuple[bool, list[str]]:
    """Hard checks, approximate tail preservation, and average local clustering band."""
    notes: list[str] = []
    ok_hard, hard_notes = cl_hard_check(g, source_deg)
    if not ok_hard:
        notes.extend(hard_notes)

    ok_pl, pl_notes = pl_accept(g, source_deg, target_k=float(source_deg.mean()))
    if not ok_pl:
        notes.extend(pl_notes)

    cc = avg_local_clustering(g)
    if not (CL_C_LO <= cc <= CL_C_HI):
        notes.append(f"avg_local_Cc={cc:.4f} outside [{CL_C_LO}, {CL_C_HI}]")
    if cc < source_avg_cc + CL_C_IMPROVEMENT_MIN:
        notes.append(
            f"avg_local_Cc={cc:.4f} < source+{CL_C_IMPROVEMENT_MIN} "
            f"({source_avg_cc + CL_C_IMPROVEMENT_MIN:.4f})"
        )

    return len(notes) == 0, notes


def generate_clustered_powerlaw_cm(
    rid: int, max_attempts: int = 500, out_root: Path = OUTPUT_ROOT
) -> tuple[ig.Graph, int, int, dict, np.ndarray, np.ndarray]:
    source_deg = load_powerlaw_source_degrees(out_root, rid)
    source_avg_cc, source_global_c = load_powerlaw_source_clustering(out_root, rid)
    alpha_before, sigma_before = pl_mle_gamma(source_deg)

    print(
        f"  source: powerlaw_cm r{rid:02d}, k_mean={source_deg.mean():.3f}, "
        f"source_avg_local_Cc={source_avg_cc:.4f}, phi grid={CL_PHI_GRID}",
        flush=True,
    )

    best: dict[str, Any] | None = None
    best_score = float("inf")
    best_in_band = False

    for attempt in range(1, max_attempts + 1):
        phi = CL_PHI_GRID[(attempt - 1) % len(CL_PHI_GRID)]
        t = _assign_triangle_corners(source_deg, phi)
        rng = rng_for("clustered_powerlaw_cm", rid, attempt)
        g = _wire_miller_newman(source_deg, t, rng)
        if g is None:
            continue

        ok_hard, _ = cl_hard_check(g, source_deg)
        if not ok_hard:
            continue
        ok_pl, _ = pl_accept(g, source_deg, target_k=float(source_deg.mean()))
        if not ok_pl:
            continue

        cc = avg_local_clustering(g)
        score, in_band = _clustering_selection_score(cc)
        if in_band and (not best_in_band or score < best_score):
            best_in_band = True
            best_score = score
            best = {
                "g": g,
                "seed": seed_for("clustered_powerlaw_cm", rid, attempt),
                "attempts": attempt,
                "phi": phi,
                "avg_cc": cc,
                "t_sum": int(t.sum()),
            }
        elif not best_in_band and (best is None or score < best_score):
            best_score = score
            best = {
                "g": g,
                "seed": seed_for("clustered_powerlaw_cm", rid, attempt),
                "attempts": attempt,
                "phi": phi,
                "avg_cc": cc,
                "t_sum": int(t.sum()),
            }

        if in_band and score < 0.005:
            break

        if attempt == 1 or attempt % 20 == 0:
            tag = f"best_avg_local_Cc={best['avg_cc']:.4f}" if best else "no candidate yet"
            print(
                f"  attempt {attempt}/{max_attempts} phi={phi:.2f} avg_local_Cc={cc:.4f} ({tag})",
                flush=True,
            )

    if best is None:
        raise RuntimeError(
            f"clustered_powerlaw_cm realization {rid}: no valid candidate after {max_attempts} attempts"
        )

    g = best["g"]
    realized = np.array(g.degree(), dtype=np.int64)
    alpha_after, sigma_after = pl_mle_gamma(realized)
    shift = abs(alpha_after - alpha_before) if not (np.isnan(alpha_before) or np.isnan(alpha_after)) else float("nan")
    pres_err = _degree_preservation_errors(source_deg, realized)
    in_band = CL_C_LO <= best["avg_cc"] <= CL_C_HI

    print(
        f"  selected attempt {best['attempts']}: phi={best['phi']:.2f}, "
        f"avg_local_Cc={best['avg_cc']:.4f}, k={mean_k(g):.3f}, "
        f"gamma shift={shift:.3f}, in_band={in_band}",
        flush=True,
    )

    params = {
        "model": "miller_newman_triangle_stub_simplify",
        "clustering_metric": CL_CLUSTERING_METRIC,
        "source_powerlaw_realization_id": rid,
        "source_degree_sequence_file": f"{_powerlaw_stem(rid)}_degrees.csv",
        "source_average_local_clustering": source_avg_cc,
        "source_global_transitivity": source_global_c,
        "target_average_local_clustering": CL_C_TARGET,
        "clustering_accept_lo": CL_C_LO,
        "clustering_accept_hi": CL_C_HI,
        "realized_average_local_clustering": best["avg_cc"],
        "triangle_corner_intensity_phi": best["phi"],
        "phi_grid": list(CL_PHI_GRID),
        "triangle_corners_assigned": best["t_sum"],
        "gamma_mle_before": alpha_before,
        "gamma_mle_after": alpha_after,
        "gamma_mle_sigma_before": sigma_before,
        "gamma_mle_sigma_after": sigma_after,
        "gamma_mle_shift": shift,
        "gamma_preserve_tol": PL_GAMMA_PRESERVE_TOL,
        "k_min": PL_KMIN,
        "k_max": PL_KMAX,
        "gamma_estimation": "discrete_mle_preservation",
        "clustering_in_accept_band": in_band,
        **pres_err,
    }
    return g, best["seed"], best["attempts"], params, source_deg, realized


def _cp_pair_p(i: int, j: int, blocks: np.ndarray, theta: np.ndarray, scale: float) -> float:
    if i > j:
        i, j = j, i
    return float(min(1.0, scale * theta[i] * theta[j] * CP_OMEGA[blocks[i], blocks[j]]))


def _cp_repair_isolates(
    g: ig.Graph, blocks: np.ndarray, theta: np.ndarray, scale: float, rng: np.random.Generator
) -> ig.Graph | None:
    """Resample edges for isolates (<1% of nodes) until connected; else None."""
    g = g.copy()
    max_isolates = int(N * CP_ISOLATE_MAX_FRAC)
    for _ in range(1000):
        deg = np.array(g.degree(), dtype=np.int64)
        isolates = np.flatnonzero(deg == 0)
        if len(isolates) > max_isolates:
            return None
        if len(isolates) == 0 and g.is_connected():
            return g
        if len(isolates) > 0:
            v = int(rng.choice(isolates))
            for j in rng.permutation(N):
                if j == v or g.are_adjacent(v, int(j)):
                    continue
                if rng.random() < _cp_pair_p(v, int(j), blocks, theta, scale):
                    g.add_edges([(v, int(j))])
                    break
            continue
        comps = g.connected_components()
        if len(comps) <= 1:
            return g
        small = list(comps[0])
        rest = [v for ci in range(1, len(comps)) for v in comps[ci]]
        u, v = int(rng.choice(small)), int(rng.choice(rest))
        if not g.are_adjacent(u, v) and rng.random() < _cp_pair_p(u, v, blocks, theta, scale):
            g.add_edges([(u, v)])
    return None


def generate_core_periphery_dcsbm(
    rid: int, max_attempts: int = 200
) -> tuple[ig.Graph, int, int, dict, np.ndarray]:
    sampled_n_c, sampled_n_p = CP_N_CORE, N - CP_N_CORE
    tri_i, tri_j = np.triu_indices(N, 1)
    curated_scale_adjustment = 1.0

    for attempt in range(1, max_attempts + 1):
        rng = rng_for("core_periphery_dcsbm", rid, attempt)
        blocks = np.ones(N, dtype=np.int8)
        blocks[rng.choice(N, sampled_n_c, replace=False)] = 0

        theta = rng.lognormal(0.0, CP_THETA_SIGMA, N)
        theta = np.clip(theta / theta.mean(), *CP_THETA_CLIP)

        w = CP_OMEGA[blocks[tri_i], blocks[tri_j]]
        base = theta[tri_i] * theta[tri_j] * w
        generation_target_k = TARGET_K * curated_scale_adjustment
        scale = generation_target_k * N / (2.0 * base.sum())
        p = np.clip(scale * base, 0.0, 1.0)
        if p.max() > 1.0 - 1e-12:
            scale *= (1.0 - 1e-9) / p.max()
            p = np.clip(scale * base, 0.0, 1.0)

        mask = rng.random(len(tri_i)) < p
        g = ig.Graph(n=N, edges=list(zip(tri_i[mask], tri_j[mask])), directed=False)
        if CURATED_MODE:
            g, keep, lcc_info = maybe_take_lcc(g)
            blocks = blocks[keep]
        else:
            g = _cp_repair_isolates(g, blocks, theta, float(scale), rng)
            if g is None:
                continue
            lcc_info = {}

        n_c = int((blocks == 0).sum())
        n_p = int((blocks == 1).sum())
        n_cc = n_c * (n_c - 1) // 2
        n_cp = n_c * n_p
        n_pp = n_p * (n_p - 1) // 2

        ok, notes = cp_accept(g, blocks, n_cc, n_cp, n_pp)
        if ok:
            stats = _cp_block_stats(g, blocks, n_cc, n_cp, n_pp)
            curated_params = (
                {
                    "sampled_core_fraction": sampled_n_c / N,
                    "sampled_N_core": sampled_n_c,
                    "sampled_N_periphery": sampled_n_p,
                    "pre_lcc_generation_target_k": generation_target_k,
                    **lcc_info,
                }
                if CURATED_MODE
                else {}
            )
            params = {
                "model": "degree_corrected_core_periphery_sbm",
                "core_fraction": n_c / g.vcount(),
                "N_core": n_c,
                "N_periphery": n_p,
                "omega": CP_OMEGA.tolist(),
                "theta_distribution": "lognormal_sigma_0.5_rescaled_mean_1_clipped_0.25_4.0",
                "theta_sigma": CP_THETA_SIGMA,
                "probability_scale": float(scale),
                **curated_params,
                **stats,
            }
            print(
                f"  accepted attempt {attempt}: k={mean_k(g):.3f}, "
                f"rho_cc/rho_pp={stats['rho_cc']/stats['rho_pp']:.1f}",
                flush=True,
            )
            return g, seed_for("core_periphery_dcsbm", rid, attempt), attempt, params, blocks

        if CURATED_MODE and g.vcount() > 0 and mean_k(g) > 0:
            curated_scale_adjustment = float(
                np.clip(curated_scale_adjustment * TARGET_K / mean_k(g), 0.25, 2.0)
            )

        if attempt == 1 or attempt % 20 == 0:
            print(f"  attempt {attempt}/{max_attempts} rejected: {'; '.join(notes)}", flush=True)

    raise RuntimeError(f"core_periphery_dcsbm realization {rid}: failed after {max_attempts} attempts")


def _cp_block_stats(
    g: ig.Graph, blocks: np.ndarray, n_cc: int, n_cp: int, n_pp: int
) -> dict[str, float]:
    el = np.asarray(g.get_edgelist(), dtype=np.int64)
    bc = blocks[el[:, 0]] + blocks[el[:, 1]]
    e_cc, e_cp, e_pp = int((bc == 0).sum()), int((bc == 1).sum()), int((bc == 2).sum())
    m = g.ecount()
    deg = np.array(g.degree(), dtype=np.float64)
    is_core = blocks == 0
    return {
        "block_density_core_core": e_cc / n_cc,
        "block_density_core_periphery": e_cp / n_cp,
        "block_density_periphery_periphery": e_pp / n_pp,
        "mean_degree_core": float(deg[is_core].mean()),
        "mean_degree_periphery": float(deg[~is_core].mean()),
        "fraction_edges_core_core": e_cc / m,
        "fraction_edges_core_periphery": e_cp / m,
        "fraction_edges_periphery_periphery": e_pp / m,
        "rho_cc": e_cc / n_cc,
        "rho_cp": e_cp / n_cp,
        "rho_pp": e_pp / n_pp,
    }


def cp_accept(
    g: ig.Graph, blocks: np.ndarray, n_cc: int, n_cp: int, n_pp: int
) -> tuple[bool, list[str]]:
    notes: list[str] = []
    ok_hard, hard_notes = candidate_hard_check(g)
    if not ok_hard:
        notes.extend(hard_notes)
    s = _cp_block_stats(g, blocks, n_cc, n_cp, n_pp)
    if not (s["rho_cc"] > s["rho_cp"] > s["rho_pp"]):
        notes.append(f"block order rho_cc={s['rho_cc']:.4f} rho_cp={s['rho_cp']:.4f} rho_pp={s['rho_pp']:.4f}")
    if s["rho_pp"] > 0 and s["rho_cc"] / s["rho_pp"] < CP_RHO_RATIO_MIN:
        notes.append(f"rho_cc/rho_pp={s['rho_cc']/s['rho_pp']:.2f} < {CP_RHO_RATIO_MIN}")
    return len(notes) == 0, notes


def generate_random_geometric(
    rid: int, max_attempts: int = 200
) -> tuple[ig.Graph, int, int, dict, np.ndarray]:
    for attempt in range(1, max_attempts + 1):
        rng_for("random_geometric", rid, attempt)
        mult = 0.85 + 0.30 * ((attempt - 1) % 31) / 30.0
        r = RG_R_INIT * mult
        g = ig.Graph.GRG(n=N, radius=r, torus=False)
        g.simplify(loops=True, multiple=True)
        g, _, lcc_info = maybe_take_lcc(g)
        ok, notes = rg_accept(g, r)
        if not ok:
            if attempt == 1 or attempt % 20 == 0:
                print(f"  attempt {attempt}/{max_attempts} r={r:.5f}: {'; '.join(notes)}", flush=True)
            continue
        xy = np.column_stack([g.vs["x"], g.vs["y"]])
        lens = _rg_edge_lengths(g, xy)
        params = {
            "model": "random_geometric_unit_square",
            "dimension": 2,
            "domain": "unit_square",
            "target_radius_initial": RG_R_INIT,
            "realized_radius": float(r),
            "radius_multiplier": float(mult),
            "mean_edge_length": float(lens.mean()),
            "median_edge_length": float(np.median(lens)),
            "max_edge_length": float(lens.max()),
            **(lcc_info if CURATED_MODE else {}),
        }
        print(f"  accepted attempt {attempt}: r={r:.5f}, k={mean_k(g):.3f}", flush=True)
        return g, seed_for("random_geometric", rid, attempt), attempt, params, xy
    raise RuntimeError(f"random_geometric realization {rid}: failed after {max_attempts} attempts")


def _rg_edge_lengths(g: ig.Graph, xy: np.ndarray) -> np.ndarray:
    el = np.asarray(g.get_edgelist(), dtype=np.int64)
    return np.linalg.norm(xy[el[:, 0]] - xy[el[:, 1]], axis=1)


def rg_accept(g: ig.Graph, r: float) -> tuple[bool, list[str]]:
    notes: list[str] = []
    ok_hard, hard_notes = candidate_hard_check(g)
    if not ok_hard:
        notes.extend(hard_notes)
    xy = np.column_stack([g.vs["x"], g.vs["y"]])
    if float(xy.min()) < -RG_EDGE_LEN_TOL or float(xy.max()) > 1.0 + RG_EDGE_LEN_TOL:
        notes.append("positions outside unit square")
    if g.ecount():
        if float(_rg_edge_lengths(g, xy).max()) > r + RG_EDGE_LEN_TOL:
            notes.append(f"edge longer than r={r:.6f}")
    return len(notes) == 0, notes


# --- family registry ---

GENERATORS = {
    "er": generate_er,
    "powerlaw_cm": generate_powerlaw_cm,
    "clustered_powerlaw_cm": generate_clustered_powerlaw_cm,
    "core_periphery_dcsbm": generate_core_periphery_dcsbm,
    "random_geometric": generate_random_geometric,
}


def run(family: str, rids: list[int], out_root: Path, max_attempts: int) -> None:
    gen = GENERATORS[family]
    for rid in rids:
        print(f"[{family}] realization {rid:02d} ...", flush=True)

        if family == "er":
            g, seed, attempts, params = gen(rid, max_attempts)
            stem = CURATED_GRAPH_ID if CURATED_MODE else f"er_n{N}_k{int(TARGET_K)}_realization_{rid:02d}"
            extra, sidecars, validation = None, None, None

        elif family == "powerlaw_cm":
            g, seed, attempts, params, sampled_deg, realized = gen(rid, max_attempts)
            gl = str(PL_GAMMA_TARGET).replace(".", "p")
            stem = (
                CURATED_GRAPH_ID
                if CURATED_MODE
                else f"powerlaw_cm_n{N}_k{int(TARGET_K)}_gamma{gl}_realization_{rid:02d}"
            )
            deg_file = f"{stem}_degrees.csv"
            extra = {
                "gamma_target": PL_GAMMA_TARGET,
                "gamma_sample": PL_GAMMA_SAMPLE,
                "gamma_mle_before": params["gamma_mle_before"],
                "gamma_mle_after": params["gamma_mle_after"],
                "gamma_mle_sigma_before": params["gamma_mle_sigma_before"],
                "gamma_mle_sigma_after": params["gamma_mle_sigma_after"],
                "gamma_mle_shift": params["gamma_mle_shift"],
                "k_min": PL_KMIN,
                "k_max": PL_KMAX,
                "degree_sequence_file": deg_file,
            }
            sidecars = {deg_file: lambda p, d=realized: write_degrees(d, p)}
            validation = pl_accept(g, sampled_deg)

        elif family == "clustered_powerlaw_cm":
            g, seed, attempts, params, source_deg, realized = gen(rid, max_attempts, out_root)
            ctag = str(CL_C_TARGET).replace(".", "p")
            stem = f"clustered_powerlaw_cm_n{N}_k{int(TARGET_K)}_Ctarget{ctag}_realization_{rid:02d}"
            extra = {
                "source_powerlaw_realization_id": rid,
                "same_degree_sequence_as_source": False,
                "clustering_metric": CL_CLUSTERING_METRIC,
                "target_average_local_clustering": CL_C_TARGET,
                "realized_average_local_clustering": params["realized_average_local_clustering"],
                "triangle_corner_intensity_phi": params["triangle_corner_intensity_phi"],
                "degree_preservation_error": params["degree_preservation_error_L1"],
                "source_degree_sequence_file": params["source_degree_sequence_file"],
                "clustering_in_accept_band": params["clustering_in_accept_band"],
            }
            sidecars = None
            validation = cl_accept(g, source_deg, params["source_average_local_clustering"])

        elif family == "core_periphery_dcsbm":
            g, seed, attempts, params, blocks = gen(rid, max_attempts)
            stem = (
                CURATED_GRAPH_ID
                if CURATED_MODE
                else f"core_periphery_dcsbm_n{N}_k{int(TARGET_K)}_realization_{rid:02d}"
            )
            blocks_file = f"{stem}_node_blocks.csv"
            extra = {
                "core_fraction": params["core_fraction"],
                "N_core": params["N_core"],
                "N_periphery": params["N_periphery"],
                "omega": params["omega"],
                "block_density_core_core": params["block_density_core_core"],
                "block_density_core_periphery": params["block_density_core_periphery"],
                "block_density_periphery_periphery": params["block_density_periphery_periphery"],
                "node_blocks_file": blocks_file,
            }
            sidecars = {blocks_file: lambda p, b=blocks: write_blocks(b, p)}
            validation = cp_accept(g, blocks, params["N_core"] * (params["N_core"] - 1) // 2,
                                   params["N_core"] * params["N_periphery"],
                                   params["N_periphery"] * (params["N_periphery"] - 1) // 2)

        elif family == "random_geometric":
            g, seed, attempts, params, xy = gen(rid, max_attempts)
            stem = (
                CURATED_GRAPH_ID
                if CURATED_MODE
                else f"random_geometric_n{N}_k{int(TARGET_K)}_realization_{rid:02d}"
            )
            pos_file = f"{stem}_positions.csv"
            extra = {
                "dimension": 2,
                "domain": "unit_square",
                "target_radius_initial": params["target_radius_initial"],
                "realized_radius": params["realized_radius"],
                "positions_file": pos_file,
            }
            sidecars = {pos_file: lambda p, x=xy: write_positions(x, p)}
            validation = rg_accept(g, params["realized_radius"])

        else:
            g, seed, attempts, params = gen(rid, max_attempts)  # type: ignore[misc]
            stem = CURATED_GRAPH_ID if CURATED_MODE else f"{family}_n{N}_k{int(TARGET_K)}_realization_{rid:02d}"
            extra, sidecars, validation = None, None, None

        if CURATED_MODE:
            extra = {
                **(extra or {}),
                "graph_id": CURATED_GRAPH_ID,
                "sampled_N": N,
                "target_N_band": list(CURATED_N_BAND or ()),
                "target_mean_degree_band": list(CURATED_K_BAND or ()),
                "largest_connected_component_policy": CURATED_TAKE_LCC,
            }

        diag = diagnostics(g)
        if family == "powerlaw_cm":
            diag["gamma_mle_before"] = params.get("gamma_mle_before")
            diag["gamma_mle_after"] = params.get("gamma_mle_after")
            diag["gamma_mle_shift"] = params.get("gamma_mle_shift")
        if family == "clustered_powerlaw_cm":
            diag["gamma_mle_before"] = params.get("gamma_mle_before")
            diag["gamma_mle_after"] = params.get("gamma_mle_after")
            diag["gamma_mle_shift"] = params.get("gamma_mle_shift")
            diag["realized_average_local_clustering"] = params.get("realized_average_local_clustering")
            diag["triangle_corner_intensity_phi"] = params.get("triangle_corner_intensity_phi")
            diag["degree_preservation_error_L1"] = params.get("degree_preservation_error_L1")

        if family == "core_periphery_dcsbm":
            diag["rho_cc"] = params.get("rho_cc")
            diag["rho_cp"] = params.get("rho_cp")
            diag["rho_pp"] = params.get("rho_pp")

        row = save_graph(
            family, rid, g, seed, attempts, params, diag, out_root, stem, extra, sidecars, validation
        )
        tag = "OK" if row["validation_passed"] else "FLAG"
        extra_line = ""
        if family == "clustered_powerlaw_cm":
            extra_line = (
                f", avg_local_Cc={diag['average_clustering_coefficient']:.4f}, "
                f"phi={params['triangle_corner_intensity_phi']:.2f}"
            )
        elif family == "core_periphery_dcsbm":
            extra_line = f", rho_cc/rho_pp={params['rho_cc']/params['rho_pp']:.1f}"
        elif family == "random_geometric":
            extra_line = f", r={params['realized_radius']:.5f}"
        print(
            f"  {tag}: M={diag['M']}, k={diag['mean_degree']:.3f}, attempts={attempts}{extra_line}",
            flush=True,
        )


def parse_rids(spec: str) -> list[int]:
    if "-" in spec and "," not in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


def main() -> None:
    global N, TARGET_K, TARGET_M, K_TOL, M_TOL, OUTPUT_ROOT
    global PL_GAMMA_TARGET, PL_GAMMA_SAMPLE, PL_KMIN, PL_KMAX
    global CP_N_CORE, CP_OMEGA, CP_RHO_RATIO_MIN, RG_R_INIT
    global CURATED_MODE, CURATED_GRAPH_ID, CURATED_N_BAND, CURATED_K_BAND
    global CURATED_TAKE_LCC, CURATED_NO_DIAGNOSTICS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=[*GENERATORS, "all"])
    p.add_argument("--realizations", default="1-10")
    p.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    p.add_argument("--max-attempts", type=int, default=200)
    p.add_argument("--curated", action="store_true", help="Enable isolated curated-set validation semantics")
    p.add_argument("--graph-id", default=None)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--target-k", type=float, default=None)
    p.add_argument("--n-band", type=int, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--k-band", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--k-min", type=int, default=None)
    p.add_argument("--k-max", type=int, default=None)
    p.add_argument("--core-fraction", type=float, default=None)
    p.add_argument("--omega", type=float, nargs=4, default=None, metavar=("CC", "CP1", "CP2", "PP"))
    p.add_argument("--take-largest-component", action="store_true")
    p.add_argument("--no-diagnostics", action="store_true")
    args = p.parse_args()

    if args.curated:
        if args.family in ("all", "clustered_powerlaw_cm"):
            p.error("Curated jobs must select one non-clustered family")
        if not args.graph_id or args.n is None or args.target_k is None:
            p.error("--curated requires --graph-id, --n, and --target-k")
        if args.n_band is None or args.k_band is None:
            p.error("--curated requires --n-band and --k-band")
        CURATED_MODE = True
        CURATED_GRAPH_ID = str(args.graph_id)
        CURATED_N_BAND = (int(args.n_band[0]), int(args.n_band[1]))
        CURATED_K_BAND = (float(args.k_band[0]), float(args.k_band[1]))
        CURATED_TAKE_LCC = bool(args.take_largest_component)
        CURATED_NO_DIAGNOSTICS = bool(args.no_diagnostics)

        N = int(args.n)
        TARGET_K = float(args.target_k)
        TARGET_M = int(round(N * TARGET_K / 2))
        K_TOL = max(0.25, 0.05 * TARGET_K)
        M_TOL = int(np.ceil(K_TOL * N / 2))
        RG_R_INIT = float(np.sqrt(TARGET_K / (np.pi * N)))

        if args.gamma is not None:
            PL_GAMMA_TARGET = PL_GAMMA_SAMPLE = float(args.gamma)
        if args.k_min is not None:
            PL_KMIN = int(args.k_min)
        if args.k_max is not None:
            PL_KMAX = int(args.k_max)
        if args.core_fraction is not None:
            CP_N_CORE = max(1, min(N - 1, int(round(float(args.core_fraction) * N))))
        if args.omega is not None:
            CP_OMEGA = np.asarray(args.omega, dtype=np.float64).reshape(2, 2)
            requested_ratio = float(CP_OMEGA[0, 0] / max(CP_OMEGA[1, 1], 1e-12))
            CP_RHO_RATIO_MIN = max(1.01, math.sqrt(requested_ratio))

    OUTPUT_ROOT = args.output_root

    rids = parse_rids(args.realizations)
    families = list(GENERATORS) if args.family == "all" else [args.family]
    print(f"Output: {args.output_root.resolve()}  Realizations: {rids}")

    for family in families:
        try:
            run(family, rids, args.output_root, args.max_attempts)
        except NotImplementedError as e:
            print(f"[{family}] skipped: {e}", file=sys.stderr)
            if args.family != "all":
                sys.exit(1)


if __name__ == "__main__":
    main()

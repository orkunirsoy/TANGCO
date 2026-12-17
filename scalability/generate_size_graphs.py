#!/usr/bin/env python3
"""Generate size-scaling graphs by calling scripts/generate_synthetic_networks.py.

Does not reimplement sampling. Writes under scalability/graphs/.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "scripts" / "generate_synthetic_networks.py"
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "size_suite_manifest.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "graphs"


def _command(job: dict, output_root: Path) -> list[str]:
    family = str(job["family"])
    if family == "powerlaw_cm":
        max_attempts = "3000"
    elif family == "random_geometric":
        max_attempts = "8000"
    else:
        max_attempts = "500"
    cmd = [
        sys.executable,
        str(GENERATOR),
        family,
        "--realizations",
        str(int(job["realization_id"])),
        "--output-root",
        str(output_root),
        "--max-attempts",
        max_attempts,
        "--curated",
        "--graph-id",
        str(job["graph_id"]),
        "--n",
        str(int(job["N"])),
        "--target-k",
        str(float(job["target_k"])),
        "--n-band",
        *map(str, job["N_band"]),
        "--k-band",
        *map(str, job["mean_degree_band"]),
        "--take-largest-component",
        "--no-diagnostics",
    ]
    if family == "powerlaw_cm":
        cmd.extend(
            [
                "--gamma",
                str(job["gamma"]),
                "--k-min",
                str(job["k_min"]),
                "--k-max",
                str(job["k_max"]),
            ]
        )
    return cmd


def _metadata_path(job: dict, output_root: Path) -> Path:
    return output_root / str(job["family"]) / f"{job['graph_id']}_metadata.json"


def _metadata_ok(job: dict, output_root: Path) -> bool:
    path = _metadata_path(job, output_root)
    if not path.is_file():
        return False
    payload = json.loads(path.read_text())
    if not payload.get("validation_passed"):
        return False
    if payload.get("graph_id") != job["graph_id"]:
        return False
    if list(payload.get("target_N_band", [])) != list(job["N_band"]):
        return False
    if list(payload.get("target_mean_degree_band", [])) != list(job["mean_degree_band"]):
        return False
    if not math.isclose(
        float(payload.get("target_mean_degree", float("nan"))),
        float(job["target_k"]),
        abs_tol=1e-6,
    ):
        return False
    return True


def run_job(job: dict, output_root: Path, logs_root: Path, skip_existing: bool) -> str:
    graph_id = str(job["graph_id"])
    if skip_existing and _metadata_ok(job, output_root):
        return "skip"
    logs_root.mkdir(parents=True, exist_ok=True)
    log_path = logs_root / f"{graph_id}.log"
    cmd = _command(job, output_root)
    with log_path.open("w") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        completed = subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"{graph_id} failed (exit {completed.returncode}); see {log_path}")
    if not _metadata_ok(job, output_root):
        raise RuntimeError(f"{graph_id} finished without valid metadata; see {log_path}")
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--only", nargs="*", default=None, help="Optional graph_id filters")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    jobs = list(manifest["jobs"])
    if args.only:
        want = set(args.only)
        jobs = [j for j in jobs if j["graph_id"] in want]
        missing = want - {j["graph_id"] for j in jobs}
        if missing:
            raise SystemExit(f"Unknown --only graph IDs: {sorted(missing)}")

    output_root = args.output_root
    logs_root = output_root / "logs"
    output_root.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for job in jobs:
            print(" ".join(_command(job, output_root)))
        return

    failures: list[str] = []
    for job in jobs:
        try:
            status = run_job(job, output_root, logs_root, args.skip_existing)
            print(f"[{status}] {job['graph_id']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{job['graph_id']}: {exc}")
            print(f"[fail] {job['graph_id']}: {exc}", flush=True)

    index = {
        "manifest": str(args.manifest),
        "output_root": str(output_root),
        "requested": [j["graph_id"] for j in jobs],
        "present": [
            j["graph_id"] for j in jobs if _metadata_path(j, output_root).is_file()
        ],
        "failures": failures,
    }
    (output_root / "generation_index.json").write_text(json.dumps(index, indent=2) + "\n")
    if failures:
        raise SystemExit(f"{len(failures)} generation job(s) failed")


if __name__ == "__main__":
    main()

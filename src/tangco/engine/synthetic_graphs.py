"""Discover and resolve on-disk synthetic network edgelist files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GraphJob:
    family: str
    realization_id: int
    edgelist_path: Path

    @property
    def job_key(self) -> str:
        return f"{self.family}:{self.realization_id:02d}"

    @property
    def result_dir_name(self) -> str:
        return f"realization_{self.realization_id:02d}"


def resolve_edgelist(
    graphs_root: Path,
    family: str,
    realization_id: int,
    *,
    family_globs: dict[str, str] | None = None,
) -> Path:
    """
    Find the edgelist for ``family`` / realization ``realization_id``.

    Uses ``family_globs[family]`` when provided (``{id:02d}`` is substituted).
    Otherwise matches ``{family}/*realization_{id:02d}.edgelist``.
    """
    family_dir = graphs_root / family
    if not family_dir.is_dir():
        raise FileNotFoundError(f"Family directory not found: {family_dir}")

    if family_globs and family in family_globs:
        pattern = family_globs[family].format(id=realization_id)
        matches = sorted(family_dir.glob(pattern))
    else:
        pattern = f"*realization_{realization_id:02d}.edgelist"
        matches = sorted(family_dir.glob(pattern))

    if not matches:
        raise FileNotFoundError(
            f"No edgelist for family={family!r} realization={realization_id:02d} "
            f"under {family_dir} (pattern {pattern!r})"
        )
    if len(matches) > 1:
        preferred = [m for m in matches if "Ctarget0p15" in m.name]
        if len(preferred) == 1:
            return preferred[0]
        paths = "\n  ".join(str(p) for p in matches)
        raise ValueError(
            f"Ambiguous edgelist for family={family!r} realization={realization_id:02d}:\n  {paths}\n"
            "Add configs/manifest family_globs to disambiguate."
        )
    return matches[0]


def discover_graph_jobs(
    graphs_root: Path,
    families: list[str],
    realizations: list[int],
    *,
    family_globs: dict[str, str] | None = None,
) -> list[GraphJob]:
    jobs: list[GraphJob] = []
    for family in families:
        for rid in realizations:
            path = resolve_edgelist(
                graphs_root, family, rid, family_globs=family_globs
            )
            jobs.append(GraphJob(family=family, realization_id=rid, edgelist_path=path))
    return jobs


def parse_only_filter(specs: list[str]) -> set[str]:
    """Parse ``--only`` values like ``er:01`` or ``powerlaw_cm:3``."""
    keys: set[str] = set()
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"Invalid --only value {spec!r}; expected family:NN")
        family, rid_str = spec.split(":", 1)
        keys.add(f"{family}:{int(rid_str):02d}")
    return keys

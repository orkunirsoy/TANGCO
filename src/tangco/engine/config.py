"""Experiment configuration and run profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

VALID_PROFILES = ("smoke", "dev", "prod")

CONFIGS_ALL: list[dict[str, Any]] = [
    dict(
        name="scale_free_m3_uniform_R1",
        graph_type="scale_free",
        N=10_000,
        m_attach=3,
        avg_degree=None,
        graph_seed=42,
        load_dist="uniform",
        load_mean=250.0,
        load_seed=43,
        budget_ratio=0.5,
        anchor="lrfsa",
    ),
    dict(
        name="er_deg6_uniform_R1",
        graph_type="er",
        N=10_000,
        m_attach=None,
        avg_degree=6.0,
        graph_seed=42,
        load_dist="uniform",
        load_mean=250.0,
        load_seed=43,
        budget_ratio=0.5,
        anchor="lrfsa",
    ),
    dict(
        name="western_us_power_uniform_R2",
        graph_type="western_us_power",
        N=None,
        m_attach=None,
        avg_degree=None,
        graph_seed=42,
        load_dist="uniform",
        load_mean=250.0,
        load_seed=43,
        budget_ratio=1.0,
        anchor="lrfsa",
    ),
    dict(
        name="oregon_as_uniform_R2",
        graph_type="oregon_as",
        N=None,
        m_attach=None,
        avg_degree=None,
        graph_seed=42,
        load_dist="uniform",
        load_mean=250.0,
        load_seed=43,
        budget_ratio=1.0,
        anchor="uniform",
    ),
]

DEV_CONFIG: dict[str, Any] = dict(
    name="dev_er_deg6_uniform_Rmed",
    graph_type="er",
    N=2_000,
    m_attach=None,
    avg_degree=6.0,
    graph_seed=42,
    load_dist="uniform",
    load_mean=250.0,
    load_seed=43,
    budget_ratio=0.5,
    anchor="lrfsa",
)


@dataclass
class ExperimentSettings:
    run_profile: str
    in_colab: bool
    data_dir: Path
    results_root: Path
    configs: list[dict[str, Any]]
    train_seeds: list[int]
    k_train: int = 10
    k_eval: int = 100
    iters: int = 200
    batch_size: int = 32
    device: str = "cuda"
    extended_features: bool = True
    p_grid_eval: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 0.5, 51))
    show_progress: bool = True
    run_smoke_test: bool = False
    run_full_experiment: bool = True

    def data_path(self, filename: str) -> Path:
        return self.data_dir / filename

    def print_summary(self) -> None:
        print(f"RUN_PROFILE={self.run_profile}")
        print(f"RESULTS_ROOT={self.results_root}")
        print(f"DATA_DIR={self.data_dir.resolve()}")
        print(f"run_smoke_test={self.run_smoke_test}  run_full_experiment={self.run_full_experiment}")
        if self.run_profile != "smoke":
            print(f"Configs: {[c['name'] for c in self.configs]}")
            print(
                f"ITERS={self.iters}  K_TRAIN={self.k_train}  K_EVAL={self.k_eval}  "
                f"seeds={len(self.train_seeds)}"
            )
            print(f"Total runs: {len(self.configs) * len(self.train_seeds)}")
        else:
            print("Smoke profile: run smoke test only (no batch loop).")


def filter_configs_with_data(configs: list[dict], data_dir: Path) -> list[dict]:
    required = {
        "western_us_power": "power.gml",
        "oregon_as": "oregon1_010331.txt",
    }
    kept, skipped = [], []
    for cfg in configs:
        fname = required.get(cfg["graph_type"])
        if fname and not (data_dir / fname).is_file():
            skipped.append((cfg["name"], fname))
            continue
        kept.append(cfg)
    for name, fname in skipped:
        print(f"  SKIP {name}: upload {data_dir / fname}")
    return kept


def build_settings(
    profile: str = "dev",
    *,
    data_dir: str | Path | None = None,
    results_root: str | Path | None = None,
    in_colab: bool | None = None,
    dev_config: dict | None = None,
    show_progress: bool = True,
) -> ExperimentSettings:
    """Build experiment settings for smoke, dev, or prod profile."""
    if profile not in VALID_PROFILES:
        raise ValueError(f"profile must be one of {VALID_PROFILES}, got {profile!r}")

    if in_colab is None:
        try:
            import google.colab  # noqa: F401
            in_colab = True
        except ImportError:
            in_colab = False

    if data_dir is None:
        data_dir = Path("/content/data") if in_colab else Path("data")
    else:
        data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if results_root is None:
        results_root = Path("/content/results") if in_colab else Path("results")
    else:
        results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)

    n_seeds = 5
    k_train, k_eval, iters = 10, 100, 200
    p_grid_eval = np.linspace(0.0, 0.5, 51)
    run_smoke_test = False
    run_full_experiment = True
    configs: list[dict] = []

    if profile == "smoke":
        run_smoke_test = True
        run_full_experiment = False

    elif profile == "dev":
        results_root = results_root / "dev"
        results_root.mkdir(parents=True, exist_ok=True)
        n_seeds = 1
        iters = 40
        k_train = 5
        k_eval = 30
        p_grid_eval = np.linspace(0.0, 0.5, 21)
        cfg = dev_config or DEV_CONFIG
        configs = filter_configs_with_data([cfg], data_dir)

    elif profile == "prod":
        if not in_colab:
            results_root = results_root / "prod"
            results_root.mkdir(parents=True, exist_ok=True)
        configs = filter_configs_with_data(CONFIGS_ALL, data_dir)

    settings = ExperimentSettings(
        run_profile=profile,
        in_colab=in_colab,
        data_dir=data_dir,
        results_root=results_root,
        configs=configs,
        train_seeds=list(range(n_seeds)),
        k_train=k_train,
        k_eval=k_eval,
        iters=iters,
        p_grid_eval=p_grid_eval,
        show_progress=show_progress,
        run_smoke_test=run_smoke_test,
        run_full_experiment=run_full_experiment,
    )
    settings.print_summary()
    return settings

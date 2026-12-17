"""GNN + REINFORCE pipeline for topology-aware capacity allocation."""

__all__ = ["ExperimentSettings", "build_settings", "run_smoke_test", "run_full_experiment"]


def __getattr__(name: str):
    """Lazy imports so CPU-only baseline scripts avoid requiring PyTorch."""
    if name == "ExperimentSettings":
        from .config import ExperimentSettings

        return ExperimentSettings
    if name == "build_settings":
        from .config import build_settings

        return build_settings
    if name == "run_smoke_test":
        from .experiment import run_smoke_test

        return run_smoke_test
    if name == "run_full_experiment":
        from .experiment import run_full_experiment

        return run_full_experiment
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

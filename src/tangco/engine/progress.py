import time

import numpy as np

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, **kwargs):
        total = kwargs.get("total")
        if iterable is None:
            class _Dummy:
                def __init__(self, total=total):
                    self.total = total or 0
                def update(self, n=1): pass
                def set_postfix(self, **kw): pass
                def set_description(self, desc): pass
                def close(self): pass
                def __enter__(self): return self
                def __exit__(self, *a): pass
            return _Dummy(total=total)
        return iterable


def format_duration(seconds: float) -> str:
    """Human-readable duration (e.g. 3.2m, 1.5h)."""
    if seconds < 0 or not np.isfinite(seconds):
        return "?"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.2f}h"


class ExperimentTracker:
    """Track overall experiment progress across (config, seed) runs."""

    def __init__(self, pending_jobs, label="Full experiment"):
        self.pending_jobs = list(pending_jobs)
        self.total = len(self.pending_jobs)
        self.done = 0
        self.skipped = 0
        self.label = label
        self.t0 = time.perf_counter()
        self.run_times = []
        self._bar = None
        if self.total > 0:
            print(f"{label}: {self.total} run(s) pending")
            self._bar = tqdm(total=self.total, desc=label, unit="run", dynamic_ncols=True)

    def skip(self, reason: str):
        self.skipped += 1
        tqdm.write(f"  skip: {reason}")

    def start_run(self, cfg_name: str, seed: int):
        self._run_t0 = time.perf_counter()
        msg = f"[{self.done + 1}/{self.total}] {cfg_name}  seed={seed:02d}"
        if self._bar is not None:
            self._bar.set_description(f"{cfg_name} s{seed:02d}")
        tqdm.write("\n" + "=" * 60)
        tqdm.write(msg)

    def finish_run(self, summary: str = ""):
        elapsed = time.perf_counter() - self._run_t0
        self.run_times.append(elapsed)
        self.done += 1
        eta = self.eta_overall()
        line = (
            f"  finished in {format_duration(elapsed)}"
            f"  |  overall {self.done}/{self.total}"
            f"  |  ETA remaining {format_duration(eta)}"
        )
        if summary:
            line += f"  |  {summary}"
        tqdm.write(line)
        if self._bar is not None:
            self._bar.update(1)
            self._bar.set_postfix(eta=format_duration(eta), last=format_duration(elapsed))

    def eta_overall(self) -> float:
        if not self.run_times:
            return float("nan")
        remaining = self.total - self.done
        return remaining * (sum(self.run_times) / len(self.run_times))

    def close(self):
        if self._bar is not None:
            self._bar.close()
        total_elapsed = time.perf_counter() - self.t0
        print(
            f"\n{self.label} complete: {self.done} run(s), "
            f"{self.skipped} skipped, wall time {format_duration(total_elapsed)}"
        )

"""Import first. Keeps caches in this folder and caps the numeric threads."""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]

os.environ["NUMBA_CACHE_DIR"] = str(HERE / ".numba_cache")
os.environ["PYTHONPYCACHEPREFIX"] = str(HERE / ".pycache")
sys.dont_write_bytecode = True

# Default to one thread unless the launch script sets E2_THREADS.
# Assign, do not setdefault: a host profile may already export a large OMP value.
_threads = os.environ.get("E2_THREADS", "1")
for _var in (
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = _threads

for _path in (PROJECT_ROOT, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

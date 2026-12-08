"""Load FAISS so that it coexists with PyTorch on macOS.

The macOS wheels of ``torch`` and ``faiss-cpu`` each bundle their own
``libomp.dylib``. With both runtimes active, the first BGE encode next to a
FAISS search over the real index aborts (``OMP: Error #179``), silently dies,
or deadlocks, depending on import order and thread counts. Measured on the M2:
the only stable setup is torch imported first and FAISS kept single-threaded.
An exact ``IndexFlatIP`` search over the 31.9k-passage index still takes
~7 ms per query single-threaded, and the thread count does not change results.

Linux and Windows are unaffected and keep the configured thread count. Every
module that needs FAISS imports it from here and sets threads through
:func:`set_faiss_threads`.
"""

import os
import sys

if sys.platform == "darwin":
    # Two libomp copies are unavoidable with these wheels; let the second one
    # start instead of aborting with OMP Error #15. Safe here only because FAISS
    # is kept single-threaded below.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch  # noqa: F401  # isort: skip  (must load before faiss; see docstring)
import faiss  # isort: skip

MACOS = sys.platform == "darwin"


def set_faiss_threads(threads: int) -> int:
    """Set FAISS's OpenMP thread count (forced to 1 on macOS); return the value used."""
    used = 1 if MACOS else threads
    faiss.omp_set_num_threads(used)
    return used


if MACOS:
    set_faiss_threads(1)

__all__ = ["MACOS", "faiss", "set_faiss_threads"]

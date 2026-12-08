"""PyTorch's OpenMP runtime must load before FAISS's (macOS crash, see ragopt._faiss)."""

from __future__ import annotations

import subprocess
import sys

import pytest

MODULES = ["ragopt._faiss", "ragopt.retrieval", "ragopt.index", "ragopt.answer", "ragopt.demo"]


@pytest.mark.parametrize("module", MODULES)
def test_torch_is_imported_before_faiss(module: str) -> None:
    code = (
        f"import sys, {module}\n"
        "names = list(sys.modules)\n"
        "print(names.index('torch') < names.index('faiss'))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True"


def test_faiss_threads_are_forced_to_one_on_macos(monkeypatch) -> None:
    from ragopt import _faiss

    calls: list[int] = []
    monkeypatch.setattr(_faiss.faiss, "omp_set_num_threads", calls.append)
    monkeypatch.setattr(_faiss, "MACOS", True)
    assert _faiss.set_faiss_threads(4) == 1
    monkeypatch.setattr(_faiss, "MACOS", False)
    assert _faiss.set_faiss_threads(4) == 4
    assert calls == [1, 4]


def test_search_pins_faiss_threads_on_the_calling_thread(monkeypatch) -> None:
    """OpenMP's thread count is per thread; a worker thread must be pinned too (#55)."""
    import threading

    import numpy as np

    from ragopt import _faiss
    from ragopt.retrieval import DenseRetriever, PassageRecord

    monkeypatch.setattr(_faiss, "MACOS", True)
    passages = [PassageRecord.from_row({"passage_id": f"p{i}", "text": f"t{i}"}) for i in range(3)]
    retriever = DenseRetriever(passages, np.eye(3, dtype=np.float32))
    seen: list[int] = []

    def work() -> None:
        _faiss.faiss.omp_set_num_threads(4)
        retriever.top(np.array([1.0, 0.0, 0.0], dtype=np.float32), 1)
        seen.append(_faiss.faiss.omp_get_max_threads())

    worker = threading.Thread(target=work)
    worker.start()
    worker.join()
    assert seen == [1]

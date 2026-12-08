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

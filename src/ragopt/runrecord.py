"""Provenance helpers for index manifests and ADR 0001 run records."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import urllib.error
import urllib.request
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from ragopt.dataset import file_sha256

PACKAGES = (
    "numpy",
    "faiss-cpu",
    "torch",
    "sentence-transformers",
    "transformers",
    "tokenizers",
    "rank-bm25",
    "ollama",
)


def git_state(root: Path = Path(".")) -> tuple[str, bool]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    try:
        sha = run("rev-parse", "HEAD")
        dirty = bool(run("status", "--porcelain"))
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return ("unknown", False)
    return (sha, dirty)


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str]:
    found: dict[str, str] = {}
    for name in names:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = "not installed"
    return found


def python_version() -> str:
    return sys.version.split()[0]


def uv_lock_sha256(path: Path = Path("uv.lock")) -> str | None:
    return file_sha256(path) if path.exists() else None


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _memory_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / (1024 * 1024), 1)
    except OSError:
        pass
    return None


def _gpu() -> tuple[str | None, str | None]:
    try:
        import torch

        if not torch.cuda.is_available():
            return (None, None)
        name = torch.cuda.get_device_name(0)
    except Exception:  # pragma: no cover - hardware probe only
        name = None
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=2,
        ).strip()
        driver = driver.splitlines()[0] if driver else None
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired, OSError):
        driver = None
    return (name, driver)


def hardware(threads: int | None = None) -> dict[str, Any]:
    gpu, driver = _gpu()
    return {
        "machine": platform.node(),
        "platform": platform.platform(),
        "os": platform.system(),
        "release": platform.release(),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "memory_gb": _memory_gb(),
        "gpu": gpu,
        "driver": driver,
        "faiss_threads": threads,
    }


def ollama_version(timeout: float = 0.5) -> str | None:
    """Best-effort version probe; evaluation does not need Ollama running."""
    base = os.environ.get("RAGOPT_OLLAMA_URL", "http://localhost:11434").rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/version", timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return str(payload.get("version", "")) or None
    except (OSError, ValueError, urllib.error.URLError):
        return None

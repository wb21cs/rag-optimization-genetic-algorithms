"""Load pipeline configs and compare their genomes.

A pipeline config is the full set of choices for one RAG pipeline. Only the
genome fields vary between the baseline and a GA winner; prompt construction
and decoding are fixed (see GLOSSARY.md). The genome follows the #41
resolution: ``top_k``, ``candidate_depth`` and ``alpha`` over a fixed 512/0
chunking.
"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

MAX_TOP_K = 10
NUM_CTX = 4096
CANDIDATE_DEPTHS = (10, 20, 50, 100)

# The fields a genome may change. The demo's genome-diff panel reads this list.
GENOME_FIELDS = ("top_k", "candidate_depth", "alpha")


class PipelineConfigError(ValueError):
    """A pipeline config is missing a key or holds a value outside its bounds."""


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    name: str
    tag: str
    path: Path
    sha256: str
    index: Path
    chunk_size: int
    overlap: int
    top_k: int
    candidate_depth: int
    alpha: float
    rrf_k: int
    num_ctx: int
    num_predict: int
    temperature: float
    seed: int
    sampler_top_k: int = 40
    top_p: float = 0.9
    min_p: float = 0.0
    repeat_penalty: float = 1.1
    num_parallel: int = 1

    def genome(self) -> dict[str, int | float]:
        return {field: getattr(self, field) for field in GENOME_FIELDS}


def load_pipeline_config(path: Path) -> PipelineConfig:
    raw = path.read_bytes()
    try:
        config = tomllib.loads(raw.decode("utf-8"))
        chunking = config["chunking"]
        retrieval = config["retrieval"]
        generation = config["generation"]
        parsed = PipelineConfig(
            name=str(config["name"]),
            tag=str(config["tag"]),
            path=path,
            sha256=hashlib.sha256(raw).hexdigest(),
            index=Path(retrieval["index"]),
            chunk_size=int(chunking["chunk_size"]),
            overlap=int(chunking["overlap"]),
            top_k=int(retrieval["top_k"]),
            candidate_depth=int(retrieval["candidate_depth"]),
            alpha=float(retrieval["alpha"]),
            rrf_k=int(retrieval["rrf_k"]),
            num_ctx=int(generation["num_ctx"]),
            num_predict=int(generation["num_predict"]),
            temperature=float(generation["temperature"]),
            seed=int(generation["seed"]),
            sampler_top_k=int(generation.get("top_k", 40)),
            top_p=float(generation.get("top_p", 0.9)),
            min_p=float(generation.get("min_p", 0.0)),
            repeat_penalty=float(generation.get("repeat_penalty", 1.1)),
            num_parallel=int(generation.get("num_parallel", 1)),
        )
    except KeyError as error:
        raise PipelineConfigError(f"{path}: missing key {error}") from error
    except (TypeError, ValueError, tomllib.TOMLDecodeError) as error:
        raise PipelineConfigError(f"{path}: {error}") from error

    if not 1 <= parsed.top_k <= MAX_TOP_K:
        raise PipelineConfigError(f"{path}: top_k={parsed.top_k} is outside 1..{MAX_TOP_K}")
    if parsed.candidate_depth < parsed.top_k:
        raise PipelineConfigError(f"{path}: candidate_depth must be >= top_k")
    if not 0.0 <= parsed.alpha <= 1.0:
        raise PipelineConfigError(f"{path}: alpha={parsed.alpha} is outside 0..1")
    if parsed.num_ctx != NUM_CTX:
        raise PipelineConfigError(f"{path}: num_ctx must be {NUM_CTX}, got {parsed.num_ctx}")
    if parsed.sampler_top_k < 0:
        raise PipelineConfigError(f"{path}: generation top_k must be non-negative")
    if not 0.0 <= parsed.top_p <= 1.0:
        raise PipelineConfigError(f"{path}: top_p={parsed.top_p} is outside 0..1")
    if not 0.0 <= parsed.min_p <= 1.0:
        raise PipelineConfigError(f"{path}: min_p={parsed.min_p} is outside 0..1")
    if parsed.repeat_penalty <= 0.0:
        raise PipelineConfigError(f"{path}: repeat_penalty must be positive")
    if parsed.num_parallel < 1:
        raise PipelineConfigError(f"{path}: num_parallel must be at least 1")
    return parsed


def genome_diff(
    left: PipelineConfig, right: PipelineConfig
) -> list[tuple[str, int | float, int | float]]:
    """Return ``(field, left_value, right_value)`` for every genome field that differs."""
    a, b = left.genome(), right.genome()
    return [(field, a[field], b[field]) for field in GENOME_FIELDS if a[field] != b[field]]

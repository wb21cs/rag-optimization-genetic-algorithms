"""Hybrid retrieval for the demo: dense + BM25, fused with weighted RRF.

Reads an index directory in the layout #42 writes (``data/index/512/``):
``passages.jsonl`` and ``vectors.npy`` row-aligned, plus an optional
``index.faiss``. Until #42 lands, the demo runs against the small fixture in
``tests/fixtures/demo-index/``; when the shared scorer exists, the demo should
import its retrieval path instead of this module.

Fusion follows the #41 genome: each retriever returns ``candidate_depth``
candidates, and a passage scores
``alpha / (rrf_k + dense_rank) + (1 - alpha) / (rrf_k + bm25_rank)``.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ragopt.prompt import Passage

MODELS_PATH = Path("config/models.toml")
TOKEN = re.compile(r"[a-z0-9_]+")


class IndexMissingError(FileNotFoundError):
    """The index directory or one of its files is missing."""


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    model_id: str
    revision: str
    max_seq_length: int
    normalize_embeddings: bool
    query_prefix: str
    omp_num_threads: int


@dataclass(frozen=True, slots=True)
class Hit:
    rank: int
    score: float
    dense_rank: int | None
    bm25_rank: int | None
    passage: Passage


class Encoder(Protocol):
    def encode(self, texts: Sequence[str], **kwargs: Any) -> np.ndarray: ...


def load_embedding_config(path: Path = MODELS_PATH) -> EmbeddingConfig:
    embedding = tomllib.loads(path.read_bytes().decode("utf-8"))["models"]["embedding"]
    return EmbeddingConfig(
        model_id=str(embedding["model_id"]),
        revision=str(embedding["revision"]),
        max_seq_length=int(embedding["max_seq_length"]),
        normalize_embeddings=bool(embedding["normalize_embeddings"]),
        query_prefix=str(embedding["query_prefix"]),
        omp_num_threads=int(embedding["omp_num_threads"]),
    )


def load_encoder(config: EmbeddingConfig) -> Encoder:
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(config.omp_num_threads)
    model = SentenceTransformer(config.model_id, revision=config.revision, device="cpu")
    model.max_seq_length = config.max_seq_length
    return model


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def index_problems(index_dir: Path) -> list[str]:
    """Describe what is missing from an index directory, without loading it."""
    missing = [
        name for name in ("passages.jsonl", "vectors.npy") if not (index_dir / name).exists()
    ]
    if missing:
        return [f"{index_dir}: missing {', '.join(missing)} (build the index, #42)"]
    return []


class HybridRetriever:
    def __init__(
        self,
        passages: Sequence[dict[str, Any]],
        vectors: np.ndarray,
        encoder: Encoder,
        config: EmbeddingConfig,
    ) -> None:
        import faiss

        if len(passages) != vectors.shape[0]:
            raise ValueError(f"{len(passages)} passages but {vectors.shape[0]} vectors")
        self.passages = list(passages)
        self.encoder = encoder
        self.config = config
        faiss.omp_set_num_threads(config.omp_num_threads)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self._bm25: Any = None

    @classmethod
    def open(cls, index_dir: Path, config: EmbeddingConfig, encoder: Encoder) -> HybridRetriever:
        problems = index_problems(index_dir)
        if problems:
            raise IndexMissingError(problems[0])
        with (index_dir / "passages.jsonl").open(encoding="utf-8") as handle:
            passages = [json.loads(line) for line in handle if line.strip()]
        return cls(passages, np.load(index_dir / "vectors.npy"), encoder, config)

    @property
    def bm25(self) -> Any:
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([tokenize(p["text"]) for p in self.passages])
        return self._bm25

    def dense(self, question: str, depth: int) -> list[int]:
        query = self.encoder.encode(
            [self.config.query_prefix + question],
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        _, ids = self.index.search(np.asarray(query, dtype=np.float32), depth)
        return [int(i) for i in ids[0] if i >= 0]

    def lexical(self, question: str, depth: int) -> list[int]:
        tokens = tokenize(question)
        if not tokens:
            return []
        scores = np.asarray(self.bm25.get_scores(tokens))
        depth = min(depth, len(scores))
        top = np.argpartition(-scores, depth - 1)[:depth]
        # Stable order: score descending, then passage position.
        ordered = sorted(top.tolist(), key=lambda i: (-scores[i], i))
        return [i for i in ordered if scores[i] > 0]

    def search(
        self, question: str, *, top_k: int, candidate_depth: int, alpha: float, rrf_k: int = 60
    ) -> list[Hit]:
        dense = self.dense(question, candidate_depth) if alpha > 0 else []
        lexical = self.lexical(question, candidate_depth) if alpha < 1 else []
        dense_rank = {idx: rank for rank, idx in enumerate(dense, start=1)}
        bm25_rank = {idx: rank for rank, idx in enumerate(lexical, start=1)}

        fused: dict[int, float] = {}
        for idx, rank in dense_rank.items():
            fused[idx] = fused.get(idx, 0.0) + alpha / (rrf_k + rank)
        for idx, rank in bm25_rank.items():
            fused[idx] = fused.get(idx, 0.0) + (1 - alpha) / (rrf_k + rank)

        ranked = sorted(fused, key=lambda idx: (-fused[idx], idx))[:top_k]
        hits = []
        for rank, idx in enumerate(ranked, start=1):
            row = self.passages[idx]
            hits.append(
                Hit(
                    rank=rank,
                    score=fused[idx],
                    dense_rank=dense_rank.get(idx),
                    bm25_rank=bm25_rank.get(idx),
                    passage=Passage(row["passage_id"], row["title"], row["text"]),
                )
            )
        return hits

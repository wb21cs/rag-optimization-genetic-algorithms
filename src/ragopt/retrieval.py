"""Hybrid retrieval shared by the demo and the evaluation path.

The dense half is an exact FAISS ``IndexFlatIP`` over L2-normalised BGE
vectors. The lexical half is BM25 over the same passages. Fusion is reciprocal
rank fusion (RRF), so the two retrievers do not need comparable score scales.

``HybridRetriever`` keeps the demo's single-question API. The GA and
``ragopt-eval`` use :class:`DenseRetriever`, :class:`BM25Retriever` and
:func:`fuse` directly so they can precompute candidate lists once per split and
fuse many genomes against them.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ragopt._faiss import faiss, pin_search_thread, set_faiss_threads
from ragopt.prompt import Passage

MODELS_PATH = Path("config/models.toml")
TOKEN = re.compile(r"[a-z0-9_]+")
RRF_K = 60
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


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
    batch_size: int = 32
    device: str = "cpu"


@dataclass(frozen=True, slots=True)
class PassageRecord:
    """One indexed passage, with the offsets its gold span is compared against."""

    passage_id: str
    section_id: str
    corpus: str
    doc_path: str
    title: str
    heading_path: tuple[str, ...]
    ordinal: int
    char_start: int
    char_end: int
    content_hash: str
    text: str

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> PassageRecord:
        """Build a record, tolerating the demo fixture's minimal rows."""
        return cls(
            passage_id=str(row["passage_id"]),
            section_id=str(row.get("section_id", "")),
            corpus=str(row.get("corpus", "")),
            doc_path=str(row.get("doc_path", "")),
            title=str(row.get("title", "")),
            heading_path=tuple(str(heading) for heading in row.get("heading_path") or ()),
            ordinal=int(row.get("ordinal", 1)),
            char_start=int(row.get("char_start", 0)),
            char_end=int(row.get("char_end", 0)),
            content_hash=str(row.get("content_hash", "")),
            text=str(row["text"]),
        )

    def as_passage(self) -> Passage:
        return Passage(self.passage_id, self.title, self.text)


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
        batch_size=int(embedding.get("batch_size", 32)),
        device=str(embedding.get("device", "cpu")),
    )


def load_encoder(config: EmbeddingConfig) -> Encoder:
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(config.omp_num_threads)
    model = SentenceTransformer(config.model_id, revision=config.revision, device=config.device)
    model.max_seq_length = config.max_seq_length
    return model


def tokenize(text: str) -> list[str]:
    """Lower-case word/number tokens; code identifiers survive as one token."""
    return TOKEN.findall(text.lower())


def load_passages(path: Path) -> list[PassageRecord]:
    with path.open(encoding="utf-8-sig") as handle:
        return [PassageRecord.from_row(json.loads(line)) for line in handle if line.strip()]


def index_problems(index_dir: Path) -> list[str]:
    """Describe what is missing from an index directory, without loading it."""
    missing = [
        name for name in ("passages.jsonl", "vectors.npy") if not (index_dir / name).exists()
    ]
    if missing:
        return [f"{index_dir}: missing {', '.join(missing)} (build the index, #42)"]
    return []


class BM25Retriever:
    """Lexical retriever over the same passage order as the dense index.

    ``rank_bm25`` scores every document in Python on every query. The split
    precompute issues 663 queries, so this class builds an inverted index once
    and evaluates the same BM25 formula with NumPy postings instead. Scores and
    rankings are identical to ``BM25Okapi.get_scores``; the test suite checks
    that equality, including duplicate query terms and tie-breaking.
    """

    def __init__(self, passages: Sequence[PassageRecord]) -> None:
        from rank_bm25 import BM25Okapi

        self.passage_ids = [passage.passage_id for passage in passages]
        self._corpus = [tokenize(passage.text) for passage in passages]
        self._bm25 = BM25Okapi(self._corpus)

        postings: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        for doc_id, frequencies in enumerate(self._bm25.doc_freqs):
            for term, frequency in frequencies.items():
                if frequency:
                    doc_ids, values = postings[term]
                    doc_ids.append(doc_id)
                    values.append(frequency)
        self._postings = {
            term: (
                np.asarray(doc_ids, dtype=np.intp),
                np.asarray(values, dtype=np.float64),
            )
            for term, (doc_ids, values) in postings.items()
        }
        self._doc_len = np.asarray(self._bm25.doc_len, dtype=np.float64)
        self._avgdl = float(self._bm25.avgdl)
        self._k1 = float(self._bm25.k1)
        self._b = float(self._bm25.b)
        self._idf = self._bm25.idf
        self._n_docs = len(self._doc_len)

    def top(self, query: str, k: int) -> list[str]:
        if k <= 0:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = np.zeros(self._n_docs, dtype=np.float64)
        for token in tokens:
            entry = self._postings.get(token)
            if entry is None:
                continue
            doc_ids, frequencies = entry
            denominator = frequencies + self._k1 * (
                1.0 - self._b + self._b * self._doc_len[doc_ids] / self._avgdl
            )
            scores[doc_ids] += self._idf[token] * (frequencies * (self._k1 + 1.0) / denominator)
        # Deterministic tie-break on passage index; argsort alone is not stable.
        order = np.lexsort((np.arange(scores.size), -scores))[:k]
        return [self.passage_ids[int(index)] for index in order]


class DenseRetriever:
    """Exact inner-product search over the pinned embedding vectors."""

    def __init__(self, passages: Sequence[PassageRecord], vectors: np.ndarray) -> None:
        self.passage_ids = [passage.passage_id for passage in passages]
        self.vectors = np.asarray(vectors, dtype=np.float32)
        if self.vectors.ndim != 2:
            raise ValueError(f"vectors must be 2-D, got shape {self.vectors.shape}")
        if self.vectors.shape[0] != len(self.passage_ids):
            raise ValueError(
                f"vector/passage count mismatch: {self.vectors.shape[0]} vectors, "
                f"{len(self.passage_ids)} passages"
            )
        self.index = faiss.IndexFlatIP(int(self.vectors.shape[1]))
        self.index.add(self.vectors)

    @classmethod
    def load(cls, passages_path: Path, vectors_path: Path) -> DenseRetriever:
        return cls(load_passages(passages_path), np.load(vectors_path))

    def search(self, query_vectors: np.ndarray, k: int) -> list[list[str]]:
        """Return passage IDs for each row of ``query_vectors``, best first."""
        if k <= 0:
            return [[] for _ in range(len(query_vectors))]
        pin_search_thread()
        _, indices = self.index.search(np.asarray(query_vectors, dtype=np.float32), k)
        return [
            [self.passage_ids[int(index)] for index in row if int(index) >= 0] for row in indices
        ]

    def top(self, query_vector: np.ndarray, k: int) -> list[str]:
        return self.search(np.asarray(query_vector, dtype=np.float32).reshape(1, -1), k)[0]


def fuse_scores(
    dense_ids: Sequence[str],
    bm25_ids: Sequence[str],
    *,
    alpha: float,
    depth: int,
    rrf_k: int = RRF_K,
) -> list[tuple[str, float]]:
    """Reciprocal rank fusion with deterministic ties.

    ``alpha`` is the dense weight: 1.0 is dense only, 0.0 is BM25 only.
    ``depth`` caps how many candidates each list contributes.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    scores: dict[str, float] = {}
    if alpha:
        for rank, passage_id in enumerate(dense_ids[:depth], start=1):
            scores[passage_id] = scores.get(passage_id, 0.0) + alpha / (rrf_k + rank)
    if alpha < 1.0:
        for rank, passage_id in enumerate(bm25_ids[:depth], start=1):
            scores[passage_id] = scores.get(passage_id, 0.0) + (1.0 - alpha) / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def fuse(
    dense_ids: Sequence[str],
    bm25_ids: Sequence[str],
    *,
    alpha: float,
    depth: int,
    top_k: int,
    rrf_k: int = RRF_K,
) -> list[str]:
    """Return the top fused passage IDs, best first."""
    return [
        passage_id
        for passage_id, _ in fuse_scores(
            dense_ids, bm25_ids, alpha=alpha, depth=depth, rrf_k=rrf_k
        )[:top_k]
    ]


class HybridRetriever:
    """One-question dense + BM25 retrieval over a shared index directory."""

    def __init__(
        self,
        passages: Sequence[PassageRecord | dict[str, Any]],
        vectors: np.ndarray,
        encoder: Encoder,
        config: EmbeddingConfig,
    ) -> None:
        self.passages = [
            passage if isinstance(passage, PassageRecord) else PassageRecord.from_row(passage)
            for passage in passages
        ]
        self.encoder = encoder
        self.config = config
        set_faiss_threads(config.omp_num_threads)
        self._dense = DenseRetriever(self.passages, vectors)
        self._bm25 = BM25Retriever(self.passages)
        self._by_id = {passage.passage_id: passage for passage in self.passages}

    @classmethod
    def open(cls, index_dir: Path, config: EmbeddingConfig, encoder: Encoder) -> HybridRetriever:
        problems = index_problems(index_dir)
        if problems:
            raise IndexMissingError(problems[0])
        return cls(
            load_passages(index_dir / "passages.jsonl"),
            np.load(index_dir / "vectors.npy"),
            encoder,
            config,
        )

    def _encode_query(self, question: str) -> np.ndarray:
        return np.asarray(
            self.encoder.encode(
                [self.config.query_prefix + question],
                normalize_embeddings=self.config.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        )

    def search(
        self, question: str, *, top_k: int, candidate_depth: int, alpha: float, rrf_k: int = RRF_K
    ) -> list[Hit]:
        dense = self._dense.top(self._encode_query(question), candidate_depth) if alpha > 0 else []
        lexical = self._bm25.top(question, candidate_depth) if alpha < 1 else []
        dense_rank = {passage_id: rank for rank, passage_id in enumerate(dense, start=1)}
        bm25_rank = {passage_id: rank for rank, passage_id in enumerate(lexical, start=1)}

        fused = fuse_scores(dense, lexical, alpha=alpha, depth=candidate_depth, rrf_k=rrf_k)
        hits = []
        for rank, (passage_id, score) in enumerate(fused[:top_k], start=1):
            record = self._by_id[passage_id]
            hits.append(
                Hit(
                    rank=rank,
                    score=score,
                    dense_rank=dense_rank.get(passage_id),
                    bm25_rank=bm25_rank.get(passage_id),
                    passage=record.as_passage(),
                )
            )
        return hits

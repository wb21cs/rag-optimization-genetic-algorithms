"""Build and load the shared 512-token retrieval index.

``data/index/512/`` holds the row-aligned ``passages.jsonl`` and
``vectors.npy``, the FAISS ``index.faiss`` derived from those vectors, and a
``manifest.json`` recording the corpus, embedding and index provenance.

The cache key follows docs/setup/embeddings.md: corpus text + chunking +
embedding pin + index type. A matching manifest reuses the artifacts; a
mismatch rebuilds. ``vectors.partial.npy`` lets an interrupted embedding build
resume from where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ragopt._faiss import faiss, set_faiss_threads
from ragopt.dataset import corpus_hash, file_sha256, read_jsonl, write_json
from ragopt.retrieval import (
    EmbeddingConfig,
    IndexMissingError,
    PassageRecord,
    index_problems,
    load_embedding_config,
    load_encoder,
    load_passages,
)
from ragopt.runrecord import git_state, hardware, package_versions, python_version, uv_lock_sha256

DEFAULT_PASSAGES = Path("corpus/out/passages.jsonl")
DEFAULT_INDEX_ROOT = Path("data/index")
DEFAULT_CHUNK_SIZE = 512
DEFAULT_OVERLAP = 0
INDEX_VERSION = 1
MODELS_CONFIG = Path("config/models.toml")


class IndexBuildError(ValueError):
    """The corpus or index inputs are not usable."""


@dataclass(frozen=True, slots=True)
class IndexConfig:
    index_type: str
    metric: str
    dtype: str
    cache_dir: Path


@dataclass(frozen=True, slots=True)
class LoadedIndex:
    passages: list[PassageRecord]
    vectors: np.ndarray
    manifest: dict[str, Any]

    @property
    def index_key(self) -> str:
        return str(self.manifest["index_key"])


def default_index_dir(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    root: Path = DEFAULT_INDEX_ROOT,
) -> Path:
    suffix = str(chunk_size) if overlap == 0 else f"{chunk_size}-{overlap}"
    return root / suffix


def load_index_config(path: Path = MODELS_CONFIG) -> IndexConfig:
    index = tomllib.loads(path.read_bytes().decode("utf-8"))["models"]["index"]
    return IndexConfig(
        index_type=str(index["type"]),
        metric=str(index["metric"]),
        dtype=str(index["dtype"]),
        cache_dir=Path(index["cache_dir"]),
    )


def index_key(
    *,
    corpus_sha256: str,
    chunk_size: int,
    overlap: int,
    embedding: EmbeddingConfig,
    index_type: str,
    metric: str,
    dtype: str = "float32",
) -> str:
    payload = {
        "corpus": corpus_sha256,
        "chunking": {"chunk_size": chunk_size, "overlap": overlap},
        "embedding": {
            "model_id": embedding.model_id,
            "revision": embedding.revision,
            "max_seq_length": embedding.max_seq_length,
            "normalize_embeddings": embedding.normalize_embeddings,
            "dtype": dtype,
        },
        "index": {"type": index_type, "metric": metric},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def encode_passages(
    model: Any, texts: list[str], out_dir: Path, batch_size: int, chunk: int = 1000
) -> tuple[np.ndarray, int]:
    """Encode in checkpointed chunks so an interrupted build resumes, not restarts."""
    checkpoint = out_dir / "vectors.partial.npy"
    dimension = int(model.get_sentence_embedding_dimension())
    vectors: np.ndarray | None = None
    start = 0
    if checkpoint.exists():
        cached = np.load(checkpoint)
        if cached.ndim == 2 and cached.shape[0] <= len(texts) and cached.shape[1] == dimension:
            start = int(cached.shape[0])
            vectors = np.empty((len(texts), dimension), dtype=np.float32)
            vectors[:start] = cached
            print(f"resuming {start}/{len(texts)} cached passage vectors", flush=True)
        else:
            print(
                f"ignoring incompatible vector checkpoint {cached.shape} "
                f"(expected (*, {dimension}))",
                flush=True,
            )
    if vectors is None:
        vectors = np.empty((len(texts), dimension), dtype=np.float32)

    for chunk_start in range(start, len(texts), chunk):
        chunk_end = min(chunk_start + chunk, len(texts))
        vectors[chunk_start:chunk_end] = model.encode(
            texts[chunk_start:chunk_end],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        np.save(checkpoint, vectors[:chunk_end])
    return vectors[: len(texts)], start


def _index_files_present(index_dir: Path) -> bool:
    return all(
        (index_dir / name).exists()
        for name in ("passages.jsonl", "vectors.npy", "index.faiss", "manifest.json")
    )


def build_index(
    *,
    passages_path: Path = DEFAULT_PASSAGES,
    index_dir: Path | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    embedding: EmbeddingConfig | None = None,
    index_config: IndexConfig | None = None,
    batch_size: int | None = None,
    threads: int | None = None,
    encoder: Any | None = None,
    force: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Embed the corpus and write the four index artifacts."""
    if chunk_size <= 0:
        raise IndexBuildError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0:
        raise IndexBuildError(f"overlap must be non-negative, got {overlap}")
    if not passages_path.exists():
        raise IndexBuildError(f"{passages_path}: corpus output missing; run `make corpus` first")

    embedding = embedding or load_embedding_config()
    index_config = index_config or load_index_config()
    if index_config.index_type != "IndexFlatIP" or index_config.metric != "inner_product":
        raise IndexBuildError(
            f"{MODELS_CONFIG}: only IndexFlatIP/inner_product is supported, got "
            f"{index_config.index_type}/{index_config.metric}"
        )
    if index_config.dtype != "float32":
        raise IndexBuildError(f"{MODELS_CONFIG}: only float32 vectors are supported")
    batch_size = embedding.batch_size if batch_size is None else batch_size
    threads = embedding.omp_num_threads if threads is None else threads
    index_dir = index_dir or default_index_dir(chunk_size, overlap, index_config.cache_dir)

    rows = read_jsonl(passages_path)
    if not rows:
        raise IndexBuildError(f"{passages_path}: no passages")
    missing = [row["passage_id"] for row in rows if not row.get("text")]
    if missing:
        raise IndexBuildError(f"{passages_path}: {len(missing)} passages have no text")

    corpus_sha256 = corpus_hash(rows)
    key = index_key(
        corpus_sha256=corpus_sha256,
        chunk_size=chunk_size,
        overlap=overlap,
        embedding=embedding,
        index_type=index_config.index_type,
        metric=index_config.metric,
        dtype=index_config.dtype,
    )
    manifest_path = index_dir / "manifest.json"

    if not force and _index_files_present(index_dir):
        existing = read_manifest(manifest_path)
        if existing.get("index_key") == key:
            print(f"index up to date: {index_dir} ({key[:12]})", flush=True)
            return existing
    if force or (manifest_path.exists() and read_manifest(manifest_path).get("index_key") != key):
        (index_dir / "vectors.partial.npy").unlink(missing_ok=True)

    index_dir.mkdir(parents=True, exist_ok=True)
    passages_out = index_dir / "passages.jsonl"
    shutil.copyfile(passages_path, passages_out)

    texts = [str(row["text"]) for row in rows]
    if encoder is None:
        encoder = load_encoder(embedding)
    vectors, resumed_from = encode_passages(encoder, texts, index_dir, batch_size)
    vectors = np.asarray(vectors, dtype=np.float32)
    dimension = int(vectors.shape[1])

    set_faiss_threads(threads)
    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(vectors)
    faiss_path = index_dir / "index.faiss"
    faiss.write_index(faiss_index, str(faiss_path))
    vectors_path = index_dir / "vectors.npy"
    np.save(vectors_path, vectors)
    (index_dir / "vectors.partial.npy").unlink(missing_ok=True)

    git_sha, dirty = git_state()
    created_at = (now or datetime.now(UTC)).isoformat()
    manifest: dict[str, Any] = {
        "index_version": INDEX_VERSION,
        "index_key": key,
        "created_at": created_at,
        "chunking": {"chunk_size": chunk_size, "overlap": overlap},
        "corpus": {
            "path": str(passages_path),
            "sha256": file_sha256(passages_path),
            "corpus_sha256": corpus_sha256,
            "n_passages": len(rows),
        },
        "embedding": {
            "model_id": embedding.model_id,
            "revision": embedding.revision,
            "dimension": dimension,
            "max_seq_length": embedding.max_seq_length,
            "normalize_embeddings": embedding.normalize_embeddings,
            "device": embedding.device,
            "batch_size": batch_size,
            "omp_num_threads": threads,
        },
        "index": {
            "type": index_config.index_type,
            "metric": index_config.metric,
            "dtype": index_config.dtype,
            "dimension": dimension,
            "n_vectors": int(vectors.shape[0]),
        },
        "files": {
            "passages": {"path": "passages.jsonl", "sha256": file_sha256(passages_out)},
            "vectors": {"path": "vectors.npy", "sha256": file_sha256(vectors_path)},
            "faiss": {"path": "index.faiss", "sha256": file_sha256(faiss_path)},
        },
        "resumed_from_vectors": resumed_from,
        "git_sha": git_sha,
        "dirty": dirty,
        "python": python_version(),
        "uv_lock_sha256": uv_lock_sha256(),
        "packages": package_versions(),
        "hardware": hardware(threads),
    }
    write_json(manifest_path, manifest)
    print(
        f"wrote {index_dir} ({len(rows)} passages, {dimension}-d, "
        f"index_key={key[:12]}, resumed_from={resumed_from})",
        flush=True,
    )
    return manifest


def read_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_index(index_dir: Path) -> LoadedIndex:
    """Open an index for evaluation, refusing a directory without a manifest."""
    problems = index_problems(index_dir)
    if problems:
        raise IndexMissingError(problems[0])
    manifest_path = index_dir / "manifest.json"
    if not manifest_path.exists():
        raise IndexMissingError(
            f"{index_dir}: missing manifest.json (build the index with `make index`)"
        )
    manifest = read_manifest(manifest_path)
    if "index_key" not in manifest:
        raise IndexBuildError(f"{manifest_path}: missing index_key")
    passages = load_passages(index_dir / "passages.jsonl")
    vectors = np.load(index_dir / "vectors.npy")
    if vectors.ndim != 2 or vectors.shape[0] != len(passages):
        raise IndexBuildError(
            f"{index_dir}: {len(passages)} passages but vectors shape {vectors.shape}"
        )
    return LoadedIndex(
        passages=passages, vectors=np.asarray(vectors, dtype=np.float32), manifest=manifest
    )

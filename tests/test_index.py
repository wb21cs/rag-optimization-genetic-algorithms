"""The shared index layout, cache key and resumable embedding path."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ragopt.index import (
    IndexBuildError,
    IndexConfig,
    build_index,
    default_index_dir,
    index_key,
    load_index,
    load_index_config,
)
from ragopt.retrieval import EmbeddingConfig, IndexMissingError


class FakeEncoder:
    def __init__(self) -> None:
        self.calls = 0

    def get_sentence_embedding_dimension(self) -> int:
        return 4

    def encode(self, texts, **_kwargs):
        self.calls += 1
        rows = []
        for text in texts:
            size = max(1, len(text))
            rows.append([size, size + 1, size + 2, size + 3])
        return np.asarray(rows, dtype=np.float32)


EMBEDDING = EmbeddingConfig(
    model_id="fake/embedding",
    revision="0" * 40,
    max_seq_length=512,
    normalize_embeddings=True,
    query_prefix="",
    omp_num_threads=1,
    batch_size=2,
)


def passage(passage_id: str, text: str, *, start: int = 0, end: int = 10) -> dict:
    return {
        "passage_id": passage_id,
        "section_id": "doc#s",
        "corpus": "test",
        "doc_path": "doc",
        "title": f"Title {passage_id}",
        "heading_path": [],
        "ordinal": 1,
        "char_start": start,
        "char_end": end,
        "content_hash": "0" * 12,
        "text": text,
    }


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    path = tmp_path / "passages.jsonl"
    rows = [passage("p1", "alpha"), passage("p2", "beta"), passage("p3", "gamma")]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_build_index_writes_the_four_artifacts_and_manifest(corpus: Path, tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    manifest = build_index(
        passages_path=corpus,
        index_dir=index_dir,
        embedding=EMBEDDING,
        encoder=FakeEncoder(),
        threads=1,
    )

    assert {path.name for path in index_dir.iterdir()} >= {
        "passages.jsonl",
        "vectors.npy",
        "index.faiss",
        "manifest.json",
    }
    assert manifest["index_key"] == index_key(
        corpus_sha256=manifest["corpus"]["corpus_sha256"],
        chunk_size=512,
        overlap=0,
        embedding=EMBEDDING,
        index_type="IndexFlatIP",
        metric="inner_product",
    )
    assert manifest["index"]["n_vectors"] == 3
    assert manifest["index"]["dimension"] == 4
    assert manifest["corpus"]["n_passages"] == 3
    assert manifest["files"]["passages"]["sha256"] == manifest["corpus"]["sha256"]
    assert manifest["embedding"]["model_id"] == "fake/embedding"

    loaded = load_index(index_dir)
    assert [record.passage_id for record in loaded.passages] == ["p1", "p2", "p3"]
    assert loaded.vectors.shape == (3, 4)
    assert loaded.index_key == manifest["index_key"]


def test_build_index_reuses_a_matching_manifest(corpus: Path, tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    first = build_index(
        passages_path=corpus,
        index_dir=index_dir,
        embedding=EMBEDDING,
        encoder=FakeEncoder(),
        threads=1,
    )
    second = build_index(
        passages_path=corpus,
        index_dir=index_dir,
        embedding=EMBEDDING,
        encoder=FakeEncoder(),
        threads=1,
    )

    assert second["index_key"] == first["index_key"]
    assert second["files"] == first["files"]


def test_build_index_rebuilds_when_the_pin_changes(corpus: Path, tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    build_index(
        passages_path=corpus,
        index_dir=index_dir,
        embedding=EMBEDDING,
        encoder=FakeEncoder(),
        threads=1,
    )
    changed = replace(EMBEDDING, revision="1" * 40)
    second_encoder = FakeEncoder()

    manifest = build_index(
        passages_path=corpus,
        index_dir=index_dir,
        embedding=changed,
        encoder=second_encoder,
        threads=1,
    )

    assert second_encoder.calls == 1
    assert manifest["embedding"]["revision"] == "1" * 40


def test_build_index_resumes_from_cached_vectors(corpus: Path, tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    np.save(index_dir / "vectors.partial.npy", FakeEncoder().encode(["a", "b", "c"]))
    encoder = FakeEncoder()

    manifest = build_index(
        passages_path=corpus,
        index_dir=index_dir,
        embedding=EMBEDDING,
        encoder=encoder,
        threads=1,
    )

    assert encoder.calls == 0
    assert manifest["resumed_from_vectors"] == 3


def test_load_index_refuses_a_directory_without_a_manifest(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "passages.jsonl").write_text("", encoding="utf-8")
    np.save(index_dir / "vectors.npy", np.zeros((0, 4), dtype=np.float32))

    with pytest.raises(IndexMissingError, match="manifest.json"):
        load_index(index_dir)


def test_default_index_dir_uses_the_chunk_size(tmp_path: Path) -> None:
    assert default_index_dir(root=tmp_path) == tmp_path / "512"
    assert default_index_dir(chunk_size=256, overlap=32, root=tmp_path) == tmp_path / "256-32"


def test_load_index_config_reads_the_model_lock(tmp_path: Path) -> None:
    path = tmp_path / "models.toml"
    path.write_text(
        '[models.index]\ntype = "IndexFlatIP"\nmetric = "inner_product"\n'
        'dtype = "float32"\ncache_dir = "data/index"\n',
        encoding="utf-8",
    )

    assert load_index_config(path) == IndexConfig(
        index_type="IndexFlatIP",
        metric="inner_product",
        dtype="float32",
        cache_dir=Path("data/index"),
    )


def test_build_index_rejects_an_empty_corpus(tmp_path: Path) -> None:
    path = tmp_path / "passages.jsonl"
    path.write_text("", encoding="utf-8")

    with pytest.raises(IndexBuildError, match="no passages"):
        build_index(passages_path=path, index_dir=tmp_path / "index", embedding=EMBEDDING)


def test_build_index_rejects_an_unsupported_index_pin(corpus: Path, tmp_path: Path) -> None:
    pinned = IndexConfig(index_type="IndexFlatL2", metric="l2", dtype="float32", cache_dir=tmp_path)

    with pytest.raises(IndexBuildError, match="only IndexFlatIP/inner_product"):
        build_index(
            passages_path=corpus,
            index_dir=tmp_path / "index",
            embedding=EMBEDDING,
            index_config=pinned,
        )

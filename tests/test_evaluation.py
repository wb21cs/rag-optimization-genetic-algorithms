"""Frozen hash refusal and the deterministic baseline evaluation run."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from ragopt.dataset import FrozenHashError, canonical_jsonl_bytes, verify_frozen_split
from ragopt.evaluation import EvaluationError, run_eval
from ragopt.index import build_index
from ragopt.prompt import PromptTemplate
from ragopt.retrieval import EmbeddingConfig

VOCAB = ("alpha", "beta", "gamma", "delta")
EMBEDDING = EmbeddingConfig(
    model_id="fake/embedding",
    revision="0" * 40,
    max_seq_length=512,
    normalize_embeddings=True,
    query_prefix="",
    omp_num_threads=1,
    batch_size=2,
)


class WordCounter:
    model_id = "test/word"
    revision = "0" * 40

    def count(self, text: str) -> int:
        return len(text.split())


class KeywordEncoder:
    def get_sentence_embedding_dimension(self) -> int:
        return len(VOCAB)

    def encode(self, texts, **_kwargs):
        rows = []
        for text in texts:
            lower = text.lower()
            row = np.asarray([lower.count(word) for word in VOCAB], dtype=np.float32) + 0.01
            rows.append(row / np.linalg.norm(row))
        return np.stack(rows)


TEMPLATE = PromptTemplate(
    prompt_id="test",
    version=1,
    max_context_tokens=2000,
    max_system_tokens=200,
    max_question_tokens=100,
    citation_style="numeric",
    refusal="I don't know.",
    system_template="Refuse: $refusal",
    user_template="$context\n$question",
    sha256="a" * 64,
)


def passage(passage_id: str, section: str, start: int, end: int, text: str) -> dict:
    return {
        "passage_id": passage_id,
        "section_id": section,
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


PASSAGES = [
    passage("p1", "doc#a", 0, 50, "alpha alpha beta"),
    passage("p2", "doc#a", 50, 100, "alpha beta beta"),
    passage("p3", "doc#b", 100, 150, "gamma gamma delta"),
    passage("p4", "doc#b", 150, 200, "gamma delta delta"),
]

GENERATED = [
    {
        "id": "gen-1",
        "domain": "test",
        "question": "alpha?",
        "section_id": "doc#a",
        "split": "dev",
        "support_span": [0, 5],
    },
    {
        "id": "gen-2",
        "domain": "test",
        "question": "gamma?",
        "section_id": "doc#b",
        "split": "dev",
        "support_span": [100, 105],
    },
    {
        "id": "gen-3",
        "domain": "test",
        "question": "missing?",
        "section_id": "doc#missing",
        "split": "dev",
        "support_span": [0, 5],
    },
]

HUMAN = [
    {
        "id": "hum-1",
        "domain": "test",
        "question": "beta?",
        "section_id": "doc#a",
        "split": "dev",
        "support_span": [50, 60],
    },
    {
        "id": "hum-2",
        "domain": "test",
        "question": "delta?",
        "section_id": "doc#b",
        "split": "dev",
        "support_span": [150, 160],
    },
]


def write_frozen(path: Path, rows: list[dict]) -> None:
    data = canonical_jsonl_bytes(rows)
    path.write_bytes(data)
    split_rows = [row for row in rows if row["split"] == "dev"]
    split_hash = hashlib.sha256(canonical_jsonl_bytes(split_rows)).hexdigest()
    file_hash = hashlib.sha256(data).hexdigest()
    path.with_suffix(".sha256").write_text(
        f"{file_hash}  {path.name}\n{split_hash}  {path.name}#split=dev\n",
        encoding="utf-8",
    )


def write_config(path: Path, index: Path) -> Path:
    path.write_text(
        'name = "baseline"\ntag = "baseline"\n'
        "[chunking]\nchunk_size = 512\noverlap = 0\n"
        f'[retrieval]\nindex = "{index.as_posix()}"\n'
        "top_k = 10\ncandidate_depth = 10\nalpha = 1.0\nrrf_k = 60\n"
        "[generation]\nnum_ctx = 4096\nnum_predict = 256\n"
        "temperature = 0.0\nseed = 42\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def workspace(tmp_path: Path):
    corpus = tmp_path / "passages.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in PASSAGES), encoding="utf-8")
    index = tmp_path / "index"
    build_index(
        passages_path=corpus,
        index_dir=index,
        embedding=EMBEDDING,
        encoder=KeywordEncoder(),
        threads=1,
    )
    generated = tmp_path / "generated.jsonl"
    human = tmp_path / "questions.jsonl"
    write_frozen(generated, GENERATED)
    write_frozen(human, HUMAN)
    config = write_config(tmp_path / "baseline.toml", index)
    runtime = {
        "git_sha": "test",
        "dirty": False,
        "python": "3.13.0",
        "uv_lock_sha256": None,
        "packages": {},
        "ollama_version": None,
        "hardware": {"machine": "test"},
    }
    return {
        "config": config,
        "generated": generated,
        "human": human,
        "runtime": runtime,
        "tmp_path": tmp_path,
    }


def run(workspace, when: datetime, out: Path) -> Path:
    return run_eval(
        config_path=workspace["config"],
        generated_path=workspace["generated"],
        human_path=workspace["human"],
        out_dir=out,
        encoder=KeywordEncoder(),
        counter=WordCounter(),
        template=TEMPLATE,
        embedding=EMBEDDING,
        batch_size=2,
        threads=1,
        now=when,
        runtime=workspace["runtime"],
    )


def test_run_eval_refuses_the_test_split_before_the_ledger_lands(workspace) -> None:
    with pytest.raises(EvaluationError, match="winner test ledger"):
        run_eval(
            config_path=workspace["config"],
            split="test",
            generated_path=workspace["generated"],
            human_path=workspace["human"],
            out_dir=workspace["tmp_path"] / "runs",
            runtime=workspace["runtime"],
        )


def test_verify_frozen_split_accepts_matching_hashes(workspace) -> None:
    frozen = verify_frozen_split(workspace["generated"], "dev")

    assert frozen.n_total == 3
    assert len(frozen.questions) == 3
    assert frozen.file_sha256 == hashlib.sha256(workspace["generated"].read_bytes()).hexdigest()


def test_verify_frozen_split_refuses_a_full_file_mismatch(workspace) -> None:
    workspace["generated"].write_bytes(workspace["generated"].read_bytes() + b"\n")

    with pytest.raises(FrozenHashError, match="full-file hash mismatch"):
        verify_frozen_split(workspace["generated"], "dev")


def test_verify_frozen_split_refuses_a_split_mismatch(workspace) -> None:
    path = workspace["generated"]
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".sha256").write_text(
        f"{file_hash}  {path.name}\n{'0' * 64}  {path.name}#split=dev\n",
        encoding="utf-8",
    )

    with pytest.raises(FrozenHashError, match="split hash mismatch"):
        verify_frozen_split(path, "dev")


def test_baseline_eval_is_reproducible(workspace) -> None:
    out = workspace["tmp_path"] / "runs"
    first = run(workspace, datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC), out)
    second = run(workspace, datetime(2026, 12, 8, 12, 0, 1, tzinfo=UTC), out)

    first_manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    second_manifest = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
    assert first_manifest["metrics"] == second_manifest["metrics"]
    assert first_manifest["retrieval_sha256"] == second_manifest["retrieval_sha256"]

    first_genomes = [
        json.loads(line) for line in (first / "genomes.jsonl").read_text().splitlines()
    ]
    second_genomes = [
        json.loads(line) for line in (second / "genomes.jsonl").read_text().splitlines()
    ]
    assert first_genomes[0]["genome_id"] == second_genomes[0]["genome_id"]
    assert first_genomes[0]["generated_dev"] == second_genomes[0]["generated_dev"]
    assert first_genomes[0]["human_dev"] == second_genomes[0]["human_dev"]


def test_baseline_eval_manifest_carries_adr_fields(workspace) -> None:
    run_dir = run(
        workspace, datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC), workspace["tmp_path"] / "runs"
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["protocol_version"] == 1
    assert manifest["eval_config_sha256"]
    assert manifest["prompt"]["prompt_id"] == "test"
    assert manifest["tokenizer"]["model_id"] == "test/word"
    assert manifest["embedding"]["model_id"] == "fake/embedding"
    assert manifest["index"]["index_key"]
    assert manifest["corpus"]["n_passages"] == 4
    assert manifest["questions"]["generated_dev"]["split_sha256"]
    assert manifest["questions"]["generated_dev"]["n"] == 3
    assert manifest["questions"]["generated_dev"]["n_unscorable"] == 1
    assert manifest["questions"]["human_dev"]["split_sha256"]
    assert manifest["k_genomes_evaluated"] == 1
    assert manifest["bootstrap"]["resamples"] == 10_000
    assert manifest["fitness"] == {"ndcg_k": 10, "lambda": 0.01}
    assert manifest["sampler"]["top_k"] == 40
    assert manifest["sampler"]["top_p"] == 0.9
    assert manifest["sampler"]["min_p"] == 0.0
    assert manifest["sampler"]["repeat_penalty"] == 1.1
    assert manifest["sampler"]["num_parallel"] == 1
    assert manifest["guards"]["generated_dev"]["status"] == "not_applicable"
    assert set(manifest["retrieval_sha256"]) == {"generated_dev", "human_dev"}

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


eb = _load("embedding_benchmark", ROOT / "scripts" / "embedding_benchmark.py")

TOKENS = np.full(20, 10.0, dtype=np.float32)
CHARS = np.full(20, 100.0, dtype=np.float32)


def test_question_scores_perfect_rank():
    scores = eb.question_scores([3, 7, 9, 11, 13, 15, 17, 19, 1, 2], {3}, TOKENS, CHARS)
    for key in ("recall@5", "recall@10", "ndcg@10", "mrr@10", "map@10"):
        assert scores[key] == 1.0
    assert scores["retrieved_tokens"] == 100.0
    assert scores["retrieved_chars"] == 1000.0


def test_question_scores_partial_recall_and_rank():
    ranked = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    scores = eb.question_scores(ranked, {5, 11}, TOKENS, CHARS)
    assert scores["recall@5"] == 0.0
    assert scores["recall@10"] == 0.5
    assert scores["mrr@10"] == 1 / 6
    assert scores["map@10"] == (1 / 6) / 2
    assert 0.0 < scores["ndcg@10"] < 1.0


def test_summarise_reports_means_and_p95():
    scores = [
        {
            "recall@5": 1.0,
            "recall@10": 1.0,
            "ndcg@10": 1.0,
            "mrr@10": 1.0,
            "map@10": 1.0,
            "retrieved_tokens": 100.0,
            "retrieved_chars": 1000.0,
        },
        {
            "recall@5": 0.0,
            "recall@10": 0.0,
            "ndcg@10": 0.0,
            "mrr@10": 0.0,
            "map@10": 0.0,
            "retrieved_tokens": 300.0,
            "retrieved_chars": 3000.0,
        },
    ]
    summary = eb.summarise(scores)
    assert summary["ndcg@10"] == 0.5
    assert summary["retrieved_tokens_mean"] == 200.0
    assert summary["retrieved_tokens_p95"] == 300.0


def test_relevance_map_selects_passages_overlapping_the_span():
    passages = [
        {"section_id": "s", "passage_id": "p1", "char_start": 0, "char_end": 10},
        {"section_id": "s", "passage_id": "p2", "char_start": 10, "char_end": 20},
        {"section_id": "other", "passage_id": "p3", "char_start": 10, "char_end": 20},
    ]
    questions = [{"section_id": "s", "support_span": [12, 18]}]
    assert eb.relevance_map(passages, questions) == [{1}]


def test_split_questions_filters_and_hashes_match_the_sidecar(tmp_path: Path):
    items = [
        {"id": "a", "split": "dev"},
        {"id": "b", "split": "test"},
        {"id": "c", "split": "dev"},
    ]
    path = tmp_path / "questions.jsonl"
    path.write_bytes(
        b"".join(
            json.dumps(item, sort_keys=True, separators=(",", ":")).encode() + b"\n"
            for item in items
        )
    )
    dev = eb.split_questions(path, "dev")
    assert [item["id"] for item in dev] == ["a", "c"]

    digest = hashlib.sha256(eb.canonical_jsonl_bytes(dev)).hexdigest()
    assert eb.expected_split_hash(path, "dev") is None

    (tmp_path / "questions.sha256").write_text(
        f"{digest}  questions.jsonl#split=dev\n", encoding="utf-8"
    )
    assert eb.expected_split_hash(path, "dev") == digest

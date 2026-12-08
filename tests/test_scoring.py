"""ADR 0001 gold mapping, post-render scoring, and cache/hash helpers."""

from __future__ import annotations

import math

import pytest

from ragopt.prompt import PromptTemplate, render_context
from ragopt.retrieval import PassageRecord
from ragopt.scoring import (
    GoldIndex,
    QuestionMetrics,
    bootstrap_mean,
    genome_cache_key,
    genome_id,
    retrieval_sha256,
    score_question,
    score_questions,
    summarise,
    wilson_interval,
)


class WordCounter:
    model_id = "test/word"
    revision = "0" * 40

    def count(self, text: str) -> int:
        return len(text.split())


def record(passage_id: str, *, start: int, end: int, section: str = "doc#s") -> PassageRecord:
    return PassageRecord(
        passage_id=passage_id,
        section_id=section,
        corpus="test",
        doc_path="doc",
        title=f"Title {passage_id}",
        heading_path=(),
        ordinal=1,
        char_start=start,
        char_end=end,
        content_hash="0" * 12,
        text="alpha beta",
    )


def template(max_context: int = 2000) -> PromptTemplate:
    return PromptTemplate(
        prompt_id="test",
        version=1,
        max_context_tokens=max_context,
        max_system_tokens=200,
        max_question_tokens=100,
        citation_style="numeric",
        refusal="I don't know.",
        system_template="Refuse: $refusal",
        user_template="$context\n$question",
        sha256="0" * 64,
    )


def test_gold_index_maps_support_span_to_overlapping_passages() -> None:
    records = [
        record("p1", start=0, end=10),
        record("p2", start=8, end=20),
        record("p3", start=30, end=40),
    ]
    gold = GoldIndex(records)

    assert gold.ids_for({"section_id": "doc#s", "support_span": [5, 12]}) == {"p1", "p2"}
    assert gold.ids_for({"section_id": "doc#s", "support_span": [11, 12]}) == {"p2"}
    assert gold.ids_for({"section_id": "other", "support_span": [0, 1]}) == set()


def test_gold_index_accepts_dict_support_spans() -> None:
    gold = GoldIndex([record("p1", start=0, end=10), record("p2", start=8, end=20)])
    question = {"section_id": "doc#s", "support_span": {"start": 9, "end": 10}}

    assert gold.ids_for(question) == {"p1", "p2"}


def test_score_question_rewards_a_gold_passage_at_rank_two() -> None:
    records = {
        p.passage_id: p for p in (record("p1", start=0, end=10), record("p2", start=10, end=20))
    }
    result = score_question(
        question="where?",
        ranked_ids=["p1", "p2"],
        gold_ids={"p2"},
        passages_by_id=records,
        template=template(),
        counter=WordCounter(),
    )

    assert result.used_passage_ids == ("p1", "p2")
    assert result.ndcg10 == pytest.approx(1.0 / math.log2(3))
    assert result.recall5 == 1.0
    assert result.recall10 == 1.0
    assert result.retrieved_tokens == 14


def test_score_question_uses_the_configured_ndcg_cutoff() -> None:
    records = {
        p.passage_id: p for p in (record("p1", start=0, end=10), record("p2", start=10, end=20))
    }
    result = score_question(
        question="where?",
        ranked_ids=["p1", "p2"],
        gold_ids={"p2"},
        passages_by_id=records,
        template=template(),
        counter=WordCounter(),
        ndcg_k=1,
    )

    assert result.ndcg10 == 0.0


def test_score_question_drops_passages_over_budget_before_scoring() -> None:
    records = {
        p.passage_id: p for p in (record("p1", start=0, end=10), record("p2", start=10, end=20))
    }
    result = score_question(
        question="where?",
        ranked_ids=["p1", "p2"],
        gold_ids={"p2"},
        passages_by_id=records,
        template=template(max_context=7),
        counter=WordCounter(),
    )

    assert result.used_passage_ids == ("p1",)
    assert result.ndcg10 == 0.0
    assert result.recall5 == 0.0
    assert result.recall10 == 0.0
    assert result.retrieved_tokens == 7


def test_retrieved_tokens_are_the_rendered_context_block() -> None:
    records = {
        p.passage_id: p for p in (record("p1", start=0, end=10), record("p2", start=10, end=20))
    }
    counter = WordCounter()
    result = score_question(
        question="where?",
        ranked_ids=["p1", "p2"],
        gold_ids={"p2"},
        passages_by_id=records,
        template=template(),
        counter=counter,
    )

    block = render_context([records["p1"].as_passage(), records["p2"].as_passage()])
    assert result.retrieved_tokens == counter.count(block)


def test_score_question_uses_idcg_one_for_a_multi_passage_gold_span() -> None:
    records = {
        p.passage_id: p for p in (record("p1", start=0, end=10), record("p2", start=10, end=20))
    }
    result = score_question(
        question="where?",
        ranked_ids=["p1", "p2"],
        gold_ids={"p1", "p2"},
        passages_by_id=records,
        template=template(),
        counter=WordCounter(),
    )

    assert result.ndcg10 == 1.0


def test_score_questions_preserves_order_and_empty_retrieval() -> None:
    records = {
        p.passage_id: p for p in (record("p1", start=0, end=10), record("p2", start=10, end=20))
    }
    single = score_question(
        question="where?",
        ranked_ids=["p1", "p2"],
        gold_ids={"p2"},
        passages_by_id=records,
        template=template(),
        counter=WordCounter(),
    )

    batch = score_questions(
        questions=["where?", "nothing?"],
        ranked_ids=[["p1", "p2"], []],
        gold_ids=[{"p2"}, set()],
        passages_by_id=records,
        template=template(),
        counter=WordCounter(),
    )

    assert batch[0] == single
    assert batch[1] == QuestionMetrics(0.0, 0.0, 0.0, 0, ())


def test_summarise_uses_the_frozen_fitness_formula() -> None:
    metrics = [
        QuestionMetrics(1.0, 1.0, 1.0, 1000, ("p1",)),
        QuestionMetrics(0.0, 0.0, 1.0, 2000, ("p2",)),
    ]

    summary = summarise(metrics)

    assert summary["n"] == 2
    assert summary["ndcg@10"] == 0.5
    assert summary["recall@5"] == 0.5
    assert summary["retrieved_tokens"] == 1500.0
    assert summary["fitness"] == pytest.approx(0.5 - 0.01 * 1.5)


def test_summarise_uses_the_configured_fitness_lambda() -> None:
    metrics = [QuestionMetrics(1.0, 1.0, 1.0, 1000, ("p1",))]

    assert summarise(metrics, lambda_=0.05)["fitness"] == pytest.approx(0.95)


def test_summarise_adds_intervals_only_when_asked() -> None:
    metrics = [QuestionMetrics(1.0, 1.0, 1.0, 100, ("p1",))]

    assert "ndcg@10_ci95" not in summarise(metrics)
    summary = summarise(metrics, bootstrap=True)
    assert len(summary["ndcg@10_ci95"]) == 2
    assert summary["ndcg@10_ci95"] == [1.0, 1.0]
    assert summary["recall@5_ci95"][0] < 1.0 <= summary["recall@5_ci95"][1]
    assert summary["recall@10_ci95"][0] < 1.0 <= summary["recall@10_ci95"][1]


def test_bootstrap_mean_is_deterministic_for_a_seed() -> None:
    values = [0.0, 1.0, 0.5]
    first = bootstrap_mean(values, resamples=200, seed=7)
    second = bootstrap_mean(values, resamples=200, seed=7)

    assert first == second
    assert first[0] <= 0.5 <= first[1]


def test_wilson_interval_stays_inside_the_unit_interval() -> None:
    low, high = wilson_interval(9, 10)
    assert 0.0 <= low < 0.9 < high <= 1.0

    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_retrieval_hash_is_stable_and_order_sensitive() -> None:
    first = retrieval_sha256([["a", "b"], ["c"]])
    assert first == retrieval_sha256([["a", "b"], ["c"]])
    assert first != retrieval_sha256([["b", "a"], ["c"]])


def test_genome_cache_key_changes_with_every_input() -> None:
    genome = {"top_k": 10, "candidate_depth": 100, "alpha": 1.0}
    base = genome_cache_key(genome, index_key="index", prompt_sha256="prompt", split_sha256="split")

    assert base == genome_cache_key(
        {"alpha": 1.0, "candidate_depth": 100, "top_k": 10},
        index_key="index",
        prompt_sha256="prompt",
        split_sha256="split",
    )
    assert base != genome_cache_key(
        {**genome, "top_k": 9}, index_key="index", prompt_sha256="prompt", split_sha256="split"
    )
    assert base != genome_cache_key(
        genome, index_key="other", prompt_sha256="prompt", split_sha256="split"
    )
    assert base != genome_cache_key(
        genome, index_key="index", prompt_sha256="other", split_sha256="split"
    )
    assert base != genome_cache_key(
        genome, index_key="index", prompt_sha256="prompt", split_sha256="other"
    )


def test_genome_id_is_deterministic_and_key_order_independent() -> None:
    assert genome_id({"top_k": 10, "alpha": 1.0}) == genome_id({"alpha": 1.0, "top_k": 10})

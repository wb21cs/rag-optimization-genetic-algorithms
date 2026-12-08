"""ADR 0001 scoring: post-render nDCG@10, recall@5/10 and context tokens.

The scoring set is the passages that survive prompt rendering. A passage
dropped to satisfy the 2000-token context budget is not retrieved for scoring.
Gold labels are section ID + support span, so chunking changes do not
invalidate them.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ragopt.prompt import PromptTemplate, render_prompt
from ragopt.retrieval import PassageRecord
from ragopt.tokenizer import TokenCounter

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261204
BOOTSTRAP_CONFIDENCE = 0.95


@dataclass(frozen=True, slots=True)
class QuestionMetrics:
    ndcg10: float
    recall5: float
    recall10: float
    retrieved_tokens: int
    used_passage_ids: tuple[str, ...]


class GoldIndex:
    """Map a question's section + support span to the passages it rewards."""

    def __init__(self, passages: Sequence[PassageRecord]) -> None:
        self.by_id = {passage.passage_id: passage for passage in passages}
        self.by_section: dict[str, list[PassageRecord]] = defaultdict(list)
        for passage in passages:
            self.by_section[passage.section_id].append(passage)

    def ids_for(self, question: Mapping[str, Any]) -> set[str]:
        section = str(question["section_id"])
        support_span = question["support_span"]
        if isinstance(support_span, Mapping):
            start, end = int(support_span["start"]), int(support_span["end"])
        else:
            start, end = int(support_span[0]), int(support_span[1])

        return {
            passage.passage_id
            for passage in self.by_section.get(section, [])
            if passage.char_start < end and passage.char_end > start
        }


def score_question(
    *,
    question: str,
    ranked_ids: Sequence[str],
    gold_ids: set[str],
    passages_by_id: Mapping[str, PassageRecord],
    template: PromptTemplate,
    counter: TokenCounter,
    ndcg_k: int = 10,
) -> QuestionMetrics:
    """Score one question on the passages that survive prompt rendering."""
    ranked_passages = [
        passages_by_id[pid].as_passage() for pid in ranked_ids if pid in passages_by_id
    ]
    rendered = render_prompt(template, question, ranked_passages, counter)
    used = rendered.used_passage_ids
    top_k = used[:ndcg_k]

    first_hit = next((rank for rank, pid in enumerate(top_k, start=1) if pid in gold_ids), None)
    # ADR 0001: one gold span per question, binary gain, IDCG = 1.
    ndcg = 1.0 / math.log2(first_hit + 1) if first_hit is not None else 0.0

    recall5 = 1.0 if any(pid in gold_ids for pid in used[:5]) else 0.0
    recall10 = 1.0 if any(pid in gold_ids for pid in used[:10]) else 0.0

    return QuestionMetrics(
        ndcg10=ndcg,
        recall5=recall5,
        recall10=recall10,
        retrieved_tokens=int(rendered.token_counts.context),
        used_passage_ids=used,
    )


def summarise(
    metrics: Sequence[QuestionMetrics],
    *,
    bootstrap: bool = False,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = BOOTSTRAP_CONFIDENCE,
    lambda_: float = 0.01,
) -> dict[str, Any]:
    """Aggregate one split. Bootstrap is opt-in because it is only for reports."""
    if not metrics:
        return {
            "n": 0,
            "ndcg@10": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "retrieved_tokens": 0.0,
            "fitness": 0.0,
        }

    ndcg = np.asarray([metric.ndcg10 for metric in metrics], dtype=np.float64)
    recall5 = np.asarray([metric.recall5 for metric in metrics], dtype=np.float64)
    recall10 = np.asarray([metric.recall10 for metric in metrics], dtype=np.float64)
    tokens = np.asarray([metric.retrieved_tokens for metric in metrics], dtype=np.float64)

    summary: dict[str, Any] = {
        "n": len(metrics),
        "ndcg@10": round(float(ndcg.mean()), 6),
        "recall@5": round(float(recall5.mean()), 6),
        "recall@10": round(float(recall10.mean()), 6),
        "retrieved_tokens": round(float(tokens.mean()), 3),
        "fitness": round(float(ndcg.mean() - lambda_ * tokens.mean() / 1000.0), 6),
    }
    if bootstrap:
        summary["ndcg@10_ci95"] = [
            round(value, 6)
            for value in bootstrap_mean(ndcg, resamples=resamples, seed=seed, confidence=confidence)
        ]
        summary["retrieved_tokens_ci95"] = [
            round(value, 3)
            for value in bootstrap_mean(
                tokens, resamples=resamples, seed=seed, confidence=confidence
            )
        ]
        summary["recall@5_ci95"] = [
            round(value, 6) for value in wilson_interval(float(recall5.sum()), len(recall5))
        ]
        summary["recall@10_ci95"] = [
            round(value, 6) for value in wilson_interval(float(recall10.sum()), len(recall10))
        ]
    return summary


def bootstrap_mean(
    values: Iterable[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = BOOTSTRAP_CONFIDENCE,
) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, array.size, size=(resamples, array.size))
    means = array[draws].mean(axis=1)
    low = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [low, 1.0 - low])
    return (float(lower), float(upper))


def wilson_interval(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    proportion = successes / n
    denominator = 1.0 + z * z / n
    centre = (proportion + z * z / (2.0 * n)) / denominator
    margin = z * math.sqrt(proportion * (1.0 - proportion) / n + z * z / (4.0 * n * n))
    margin /= denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def retrieval_sha256(ranked_ids: Sequence[Sequence[str]]) -> str:
    """Hash the per-question ordered passage IDs for cross-machine equality."""
    payload = json.dumps([list(ids) for ids in ranked_ids], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def genome_cache_key(
    genome: Mapping[str, Any],
    *,
    index_key: str,
    prompt_sha256: str,
    split_sha256: str,
) -> str:
    """Cache key: genome + index + prompt + split."""
    payload = {
        "genome": dict(genome),
        "index": index_key,
        "prompt": prompt_sha256,
        "split": split_sha256,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def genome_id(genome: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(genome), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]

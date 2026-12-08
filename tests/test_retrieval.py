"""The fast BM25 path must rank exactly like ``rank_bm25``."""

from __future__ import annotations

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from ragopt.retrieval import BM25Retriever, PassageRecord, tokenize


def record(passage_id: str, text: str) -> PassageRecord:
    return PassageRecord(
        passage_id=passage_id,
        section_id="doc#s",
        corpus="test",
        doc_path="doc",
        title=passage_id,
        heading_path=(),
        ordinal=1,
        char_start=0,
        char_end=1,
        content_hash="0" * 12,
        text=text,
    )


PASSAGES = [
    record("p1", "alpha beta gamma"),
    record("p2", "alpha alpha beta"),
    record("p3", "delta epsilon"),
    record("p4", "beta gamma delta eta"),
    record("p5", "alpha"),
    record("p6", "eta theta iota"),
    record("p7", "gamma gamma gamma"),
    record("p8", "alpha delta epsilon zeta"),
    record("p9", "beta"),
    record("p10", "theta"),
]


@pytest.mark.parametrize(
    "query",
    [
        "alpha",
        "alpha beta",
        "alpha alpha",
        "beta gamma alpha",
        "delta epsilon theta",
        "unknown",
        "alpha unknown alpha",
    ],
)
def test_fast_bm25_ranks_exactly_like_rank_bm25(query: str) -> None:
    retriever = BM25Retriever(PASSAGES)
    reference = BM25Okapi([tokenize(passage.text) for passage in PASSAGES])
    scores = reference.get_scores(tokenize(query))
    expected = [
        PASSAGES[int(index)].passage_id
        for index in np.lexsort((np.arange(scores.size), -scores))[:5]
    ]

    assert retriever.top(query, 5) == expected


def test_fast_bm25_handles_empty_k_and_query() -> None:
    retriever = BM25Retriever(PASSAGES)

    assert retriever.top("alpha", 0) == []
    assert retriever.top("", 5) == []

"""One question, end to end: retrieve, render the fixed prompt, generate.

Both demo surfaces (``ragopt-ask`` and ``ragopt-demo``) call :func:`answer`, so
the CLI JSON and the Gradio panels always describe the same pipeline run.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from ragopt.llm import ChatClient, stream_chat
from ragopt.pipeline import PipelineConfig
from ragopt.prompt import PromptTemplate, RenderedPrompt, render_prompt
from ragopt.retrieval import HybridRetriever
from ragopt.tokenizer import TokenCounter

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True, slots=True)
class RetrievedPassage:
    rank: int
    passage_id: str
    title: str
    score: float
    dense_rank: int | None
    bm25_rank: int | None
    used: bool
    text: str


@dataclass(frozen=True, slots=True)
class Citation:
    n: int
    passage_id: str
    title: str


@dataclass(frozen=True, slots=True)
class Retrieval:
    passages: list[RetrievedPassage]
    rendered: RenderedPrompt
    retrieval_ms: float


@dataclass(slots=True)
class AnswerResult:
    question: str
    answer: str
    refused: bool
    uncited: bool
    citations: list[Citation]
    invalid_citations: list[int]
    passages: list[RetrievedPassage]
    timings: dict[str, float | None]
    model: str
    config: dict[str, Any]
    prompt_id: str
    prompt_sha256: str
    token_counts: dict[str, int]
    warnings: list[str] = field(default_factory=list)

    def to_json(self, *, include_text: bool = False) -> dict[str, Any]:
        payload = asdict(self)
        if not include_text:
            for passage in payload["passages"]:
                passage.pop("text")
        return payload


def retrieve(
    question: str,
    config: PipelineConfig,
    prompt_template: PromptTemplate,
    *,
    retriever: HybridRetriever,
    counter: TokenCounter,
) -> Retrieval:
    """Search and render, without calling the LLM."""
    started = time.perf_counter()
    hits = retriever.search(
        question,
        top_k=config.top_k,
        candidate_depth=config.candidate_depth,
        alpha=config.alpha,
        rrf_k=config.rrf_k,
    )
    retrieval_ms = (time.perf_counter() - started) * 1000
    rendered = render_prompt(prompt_template, question, [h.passage for h in hits], counter)
    used = set(rendered.used_passage_ids)
    passages = [
        RetrievedPassage(
            rank=h.rank,
            passage_id=h.passage.passage_id,
            title=h.passage.title,
            score=round(h.score, 6),
            dense_rank=h.dense_rank,
            bm25_rank=h.bm25_rank,
            used=h.passage.passage_id in used,
            text=h.passage.text,
        )
        for h in hits
    ]
    return Retrieval(passages=passages, rendered=rendered, retrieval_ms=retrieval_ms)


def parse_citations(text: str, used: list[RetrievedPassage]) -> tuple[list[Citation], list[int]]:
    """Map ``[n]`` markers to the n-th passage in the rendered context."""
    found: list[Citation] = []
    invalid: list[int] = []
    seen: set[int] = set()
    for match in CITATION.finditer(text):
        for number in (int(part) for part in match.group(1).split(",")):
            if number in seen:
                continue
            seen.add(number)
            if 1 <= number <= len(used):
                passage = used[number - 1]
                found.append(Citation(number, passage.passage_id, passage.title))
            else:
                invalid.append(number)
    return found, invalid


def answer(
    question: str,
    config: PipelineConfig,
    prompt_template: PromptTemplate,
    *,
    retriever: HybridRetriever,
    counter: TokenCounter,
    llm: ChatClient,
    model: str,
    on_token: Callable[[str], None] | None = None,
) -> AnswerResult:
    started = time.perf_counter()
    retrieval = retrieve(question, config, prompt_template, retriever=retriever, counter=counter)
    rendered = retrieval.rendered
    used = [p for p in retrieval.passages if p.used]
    timings: dict[str, float | None] = {"retrieval_ms": round(retrieval.retrieval_ms, 2)}
    warnings: list[str] = []

    if rendered.refusal is not None:
        # Empty retrieval (or nothing fits the budget) skips the LLM entirely.
        text = rendered.refusal
        warnings.append("no passage fit the context budget; the LLM was not called")
        timings.update(ttft_s=None, decode_tok_s=None, prefill_tok_s=None, load_s=None)
    else:
        options = {
            "num_ctx": config.num_ctx,
            "num_predict": config.num_predict,
            "temperature": config.temperature,
            "seed": config.seed,
        }
        generation = stream_chat(llm, model, rendered.messages, options, on_token)
        text = generation.text.strip()
        timings.update(
            ttft_s=_round(generation.ttft_s),
            decode_tok_s=_round(generation.decode_tok_s),
            prefill_tok_s=_round(generation.prefill_tok_s),
            load_s=_round(generation.load_s),
            generation_s=_round(generation.total_s),
        )
        timings["output_tokens"] = generation.output_tokens
        timings["prompt_tokens"] = generation.prompt_tokens

    refused = text == prompt_template.refusal
    citations, invalid = parse_citations(text, used)
    uncited = not refused and not citations
    if uncited:
        warnings.append("the answer cites no passage; treat it as unsupported")
    if invalid:
        warnings.append(f"the answer cites passages that were not in the context: {invalid}")
    timings["total_s"] = _round(time.perf_counter() - started)

    return AnswerResult(
        question=question,
        answer=text,
        refused=refused,
        uncited=uncited,
        citations=citations,
        invalid_citations=invalid,
        passages=retrieval.passages,
        timings=timings,
        model=model,
        config={"name": config.name, "tag": config.tag, "sha256": config.sha256, **config.genome()},
        prompt_id=rendered.prompt_id,
        prompt_sha256=rendered.prompt_sha256,
        token_counts=asdict(rendered.token_counts),
        warnings=warnings,
    )


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)

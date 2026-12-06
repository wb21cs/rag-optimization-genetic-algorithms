"""Render the fixed RAG prompt and enforce its token budget.

Passages are accepted in ranking order, best first. The renderer drops whole
passages from the end of that list until the rendered context fits the budget;
it never truncates a passage.
"""

from __future__ import annotations

import hashlib
import string
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ragopt.tokenizer import TokenCounter

PROMPT_PATH = Path("config/prompts/rag_v1.toml")


class PromptTemplateError(ValueError):
    """The prompt template is missing metadata or has invalid placeholders."""


class PromptBudgetError(ValueError):
    """A fixed part of the prompt does not fit its token budget."""


@dataclass(frozen=True, slots=True)
class Passage:
    """One retrieved passage, identified by its stable corpus ID."""

    passage_id: str
    title: str
    text: str


@dataclass(frozen=True, slots=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class TokenCounts:
    system: int
    context: int
    question: int
    user: int


@dataclass(frozen=True, slots=True)
class RenderedPrompt:
    """Everything the caller and the run record need from one prompt render."""

    messages: tuple[Message, ...]
    prompt_id: str
    prompt_version: int
    prompt_sha256: str
    tokenizer_model: str
    tokenizer_revision: str
    token_counts: TokenCounts
    used_passage_ids: tuple[str, ...]
    dropped_passage_ids: tuple[str, ...]
    refusal: str | None


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    prompt_id: str
    version: int
    max_context_tokens: int
    max_system_tokens: int
    max_question_tokens: int
    citation_style: str
    refusal: str
    system_template: str
    user_template: str
    sha256: str


def load_prompt_template(path: Path = PROMPT_PATH) -> PromptTemplate:
    raw = path.read_bytes()
    config = tomllib.loads(raw.decode("utf-8"))

    required = (
        "id",
        "version",
        "max_context_tokens",
        "max_system_tokens",
        "max_question_tokens",
        "citation_style",
        "refusal",
        "system",
        "user",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise PromptTemplateError(f"{path}: missing prompt keys: {', '.join(missing)}")

    system_template = str(config["system"])
    user_template = str(config["user"])
    for name, text in (("system", system_template), ("user", user_template)):
        if not string.Template(text).is_valid():
            raise PromptTemplateError(f"{path}: invalid placeholders in {name} template")

    if "$refusal" not in system_template:
        raise PromptTemplateError(f"{path}: system template must contain $refusal")
    if "$context" not in user_template or "$question" not in user_template:
        raise PromptTemplateError(f"{path}: user template must contain $context and $question")

    return PromptTemplate(
        prompt_id=str(config["id"]),
        version=int(config["version"]),
        max_context_tokens=int(config["max_context_tokens"]),
        max_system_tokens=int(config["max_system_tokens"]),
        max_question_tokens=int(config["max_question_tokens"]),
        citation_style=str(config["citation_style"]),
        refusal=str(config["refusal"]),
        system_template=system_template,
        user_template=user_template,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def render_prompt(
    template: PromptTemplate,
    question: str,
    passages: Sequence[Passage],
    counter: TokenCounter,
) -> RenderedPrompt:
    """Render the system and user messages, dropping whole passages to fit."""
    system = string.Template(template.system_template).substitute(refusal=template.refusal)
    system_tokens = counter.count(system)
    question_tokens = counter.count(question)

    kept = list(passages)
    dropped: list[Passage] = []
    if kept:
        if system_tokens > template.max_system_tokens:
            raise PromptBudgetError(
                f"system prompt is {system_tokens} tokens; budget is {template.max_system_tokens}"
            )
        if question_tokens > template.max_question_tokens:
            raise PromptBudgetError(
                f"question is {question_tokens} tokens; budget is {template.max_question_tokens}"
            )

        while kept:
            context = render_context(kept)
            context_tokens = counter.count(context)
            if context_tokens <= template.max_context_tokens:
                break
            dropped.append(kept.pop())
        dropped.reverse()

    # Empty retrieval, or every passage over budget, skips the LLM entirely.
    if not kept:
        return _rendered_prompt(
            template,
            counter,
            messages=(),
            token_counts=TokenCounts(
                system=system_tokens, context=0, question=question_tokens, user=0
            ),
            kept=(),
            dropped=dropped,
            refusal=template.refusal,
        )

    user = string.Template(template.user_template).substitute(context=context, question=question)
    return _rendered_prompt(
        template,
        counter,
        messages=(Message("system", system), Message("user", user)),
        token_counts=TokenCounts(
            system=system_tokens,
            context=context_tokens,
            question=question_tokens,
            user=counter.count(user),
        ),
        kept=kept,
        dropped=dropped,
        refusal=None,
    )


def render_context(passages: Sequence[Passage]) -> str:
    """Render ranked passages as ``[n] <title> — <passage_id>`` plus text.

    Evaluation code counts this exact string for ``retrieved_tokens`` so prompt
    budgets and retrieval metrics cannot drift apart.
    """
    blocks = [
        f"[{rank}] {passage.title} — {passage.passage_id}\n\n{passage.text}"
        for rank, passage in enumerate(passages, start=1)
    ]
    return "\n\n".join(blocks)


def _rendered_prompt(
    template: PromptTemplate,
    counter: TokenCounter,
    *,
    messages: tuple[Message, ...],
    token_counts: TokenCounts,
    kept: Sequence[Passage],
    dropped: Sequence[Passage],
    refusal: str | None,
) -> RenderedPrompt:
    return RenderedPrompt(
        messages=messages,
        prompt_id=template.prompt_id,
        prompt_version=template.version,
        prompt_sha256=template.sha256,
        tokenizer_model=counter.model_id,
        tokenizer_revision=counter.revision,
        token_counts=token_counts,
        used_passage_ids=tuple(passage.passage_id for passage in kept),
        dropped_passage_ids=tuple(passage.passage_id for passage in dropped),
        refusal=refusal,
    )

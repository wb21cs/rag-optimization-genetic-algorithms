"""Shared runtime for the demo surfaces: settings, preflight, warm-up, ask.

``ragopt-ask`` and ``ragopt-demo`` both build one :class:`DemoRuntime` and call
:meth:`DemoRuntime.ask`, which is a thin wrapper over
:func:`ragopt.answer.answer`.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ragopt.answer import AnswerResult, Retrieval, answer, retrieve
from ragopt.llm import ChatClient, LLMError, ModelPin, check_model, load_model_pin, make_client
from ragopt.pipeline import PipelineConfig, load_pipeline_config
from ragopt.prompt import PromptTemplate, load_prompt_template
from ragopt.retrieval import (
    EmbeddingConfig,
    Encoder,
    HybridRetriever,
    index_problems,
    load_embedding_config,
    load_encoder,
)
from ragopt.tokenizer import QwenTokenCounter, TokenCounter

DEMO_PATH = Path("config/demo/demo.toml")
DEMO_DOMAINS = ("python", "docker", "postgres", "git", "out-of-corpus")
WARM_UP_QUESTION = "What does the git status command show?"


class DemoConfigError(ValueError):
    """The demo wiring or the demo question set is malformed."""


@dataclass(frozen=True, slots=True)
class DemoSettings:
    baseline: Path
    tuned: Path
    questions: Path
    baseline_answers: Path
    model_role: str
    fallback_role: str


@dataclass(frozen=True, slots=True)
class DemoQuestion:
    id: str
    domain: str
    question: str


def load_demo_settings(path: Path = DEMO_PATH) -> DemoSettings:
    try:
        raw = tomllib.loads(path.read_bytes().decode("utf-8"))
        return DemoSettings(
            baseline=Path(raw["baseline"]),
            tuned=Path(raw["tuned"]),
            questions=Path(raw["questions"]),
            baseline_answers=Path(raw["baseline_answers"]),
            model_role=str(raw["model_role"]),
            fallback_role=str(raw["fallback_role"]),
        )
    except KeyError as error:
        raise DemoConfigError(f"{path}: missing key {error}") from error


def load_demo_questions(path: Path) -> list[DemoQuestion]:
    questions = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                questions.append(DemoQuestion(row["id"], row["domain"], row["question"]))
    domains = [q.domain for q in questions]
    if sorted(domains) != sorted(DEMO_DOMAINS):
        raise DemoConfigError(f"{path}: need one question per domain {DEMO_DOMAINS}, got {domains}")
    return questions


class DemoRuntime:
    def __init__(
        self,
        settings: DemoSettings,
        *,
        fallback: bool = False,
        client: ChatClient | None = None,
        counter: TokenCounter | None = None,
        encoder: Encoder | None = None,
        embedding: EmbeddingConfig | None = None,
    ) -> None:
        self.settings = settings
        self.baseline: PipelineConfig = load_pipeline_config(settings.baseline)
        self.tuned: PipelineConfig = load_pipeline_config(settings.tuned)
        self.template: PromptTemplate = load_prompt_template()
        self.questions = load_demo_questions(settings.questions)
        self.pin: ModelPin = load_model_pin(
            settings.fallback_role if fallback else settings.model_role
        )
        self.client = client or make_client()
        self.counter = counter or QwenTokenCounter.from_config()
        self.embedding = embedding or load_embedding_config()
        self._encoder = encoder
        self._retrievers: dict[Path, HybridRetriever] = {}

    def preflight(self) -> list[str]:
        """Return human-readable problems; an empty list means ready."""
        problems: list[str] = []
        try:
            check_model(self.client, self.pin)
        except LLMError as error:
            problems.append(str(error))
        for index_dir in sorted({self.baseline.index, self.tuned.index}):
            problems += index_problems(index_dir)
        return problems

    def retriever(self, config: PipelineConfig) -> HybridRetriever:
        if config.index not in self._retrievers:
            if self._encoder is None:
                self._encoder = load_encoder(self.embedding)
            self._retrievers[config.index] = HybridRetriever.open(
                config.index, self.embedding, self._encoder
            )
        return self._retrievers[config.index]

    def retrieve(self, question: str, config: PipelineConfig) -> Retrieval:
        return retrieve(
            question,
            config,
            self.template,
            retriever=self.retriever(config),
            counter=self.counter,
        )

    def ask(
        self,
        question: str,
        config: PipelineConfig | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> AnswerResult:
        config = config or self.tuned
        return answer(
            question,
            config,
            self.template,
            retriever=self.retriever(config),
            counter=self.counter,
            llm=self.client,
            model=self.pin.tag,
            on_token=on_token,
        )

    def warm_up(self) -> AnswerResult:
        """Load the encoder, both indexes, BM25, tokenizer and LLM with one hidden question."""
        for config in (self.baseline, self.tuned):
            self.retrieve(WARM_UP_QUESTION, config)
            _ = self.retriever(config).bm25
        return self.ask(WARM_UP_QUESTION)

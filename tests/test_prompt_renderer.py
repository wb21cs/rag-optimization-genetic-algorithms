"""Render the fixed RAG prompt and enforce its token budget."""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pytest

from ragopt.prompt import (
    Passage,
    PromptBudgetError,
    PromptTemplateError,
    load_prompt_template,
    render_context,
    render_prompt,
)
from ragopt.tokenizer import QwenTokenCounter, TokenizerConfigError

PROMPT_PATH = Path(__file__).resolve().parents[1] / "config" / "prompts" / "rag_v1.toml"
MODELS_PATH = Path(__file__).resolve().parents[1] / "config" / "models.toml"


class WordCounter:
    """Deterministic stand-in for the Qwen3 tokenizer: one token per word."""

    model_id = "test/word"
    revision = "0" * 40

    def count(self, text: str) -> int:
        return len(text.split())


def test_load_prompt_template_exposes_metadata_and_hash() -> None:
    template = load_prompt_template(PROMPT_PATH)

    assert template.prompt_id == "rag_v1"
    assert template.version == 1
    assert template.max_context_tokens == 2000
    assert template.max_system_tokens == 200
    assert template.max_question_tokens == 100
    assert template.citation_style == "numeric"
    assert template.refusal == "I don't know based on the provided documentation."
    assert template.sha256 == hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest()
    assert "$refusal" in template.system_template
    assert "$context" in template.user_template
    assert "$question" in template.user_template


def test_load_prompt_template_rejects_missing_placeholder(tmp_path: Path) -> None:
    path = tmp_path / "broken.toml"
    path.write_text(
        "\n".join(
            (
                'id = "broken"',
                "version = 1",
                "max_context_tokens = 10",
                "max_system_tokens = 200",
                "max_question_tokens = 100",
                'citation_style = "numeric"',
                'refusal = "no"',
                'system = "no placeholder here"',
                'user = "$context $question"',
            )
        )
    )

    with pytest.raises(PromptTemplateError, match="refusal"):
        load_prompt_template(path)


def test_committed_tokenizer_pin_is_full_qwen3_revision() -> None:
    counter = QwenTokenCounter.from_config(MODELS_PATH)

    assert counter.model_id == "Qwen/Qwen3-4B-Instruct-2507"
    assert len(counter.revision) == 40
    assert all(character in "0123456789abcdef" for character in counter.revision)


def test_qwen_counter_reads_pinned_model_config(tmp_path: Path) -> None:
    path = tmp_path / "models.toml"
    path.write_text('[models.tokenizer]\nmodel_id = "test/qwen"\nrevision = "abc123"\n')

    counter = QwenTokenCounter.from_config(path)

    assert counter.model_id == "test/qwen"
    assert counter.revision == "abc123"


def test_qwen_counter_rejects_missing_tokenizer_pin(tmp_path: Path) -> None:
    path = tmp_path / "models.toml"
    path.write_text("[models]\n")

    with pytest.raises(TokenizerConfigError, match="models.tokenizer"):
        QwenTokenCounter.from_config(path)


def test_qwen_counter_counts_without_special_tokens() -> None:
    class RecordingTokenizer:
        def __init__(self) -> None:
            self.calls: list[tuple[str, bool]] = []

        def encode(self, text: str, add_special_tokens: bool = True):
            self.calls.append((text, add_special_tokens))
            return type("Encoding", (), {"ids": text.split()})()

    tokenizer = RecordingTokenizer()
    counter = QwenTokenCounter("test/qwen", "0" * 40, tokenizer=tokenizer)

    assert counter.count("one two three") == 3
    assert tokenizer.calls == [("one two three", False)]


def test_render_keeps_ranking_order_and_numbers_passages() -> None:
    template = load_prompt_template(PROMPT_PATH)
    passages = [
        Passage(passage_id="python-list", title="Lists", text="Lists are ordered."),
        Passage(passage_id="python-dict", title="Dictionaries", text="Dicts map keys."),
    ]

    result = render_prompt(template, "What is a list?", passages, WordCounter())

    assert [message.role for message in result.messages] == ["system", "user"]
    assert template.refusal in result.messages[0].content
    assert (
        "[1] Lists — python-list\n\nLists are ordered.\n\n"
        "[2] Dictionaries — python-dict\n\nDicts map keys."
    ) in result.messages[1].content
    assert "What is a list?" in result.messages[1].content
    assert result.used_passage_ids == ("python-list", "python-dict")
    assert result.dropped_passage_ids == ()
    assert result.refusal is None


def test_render_drops_lowest_ranked_whole_passages() -> None:
    template = replace(load_prompt_template(PROMPT_PATH), max_context_tokens=5)
    passages = [
        Passage(passage_id="p1", title="One", text="A" * 20),
        Passage(passage_id="p2", title="Two", text="B" * 20),
        Passage(passage_id="p3", title="Three", text="C" * 20),
    ]

    result = render_prompt(template, "Question?", passages, WordCounter())

    assert result.used_passage_ids == ("p1",)
    assert result.dropped_passage_ids == ("p2", "p3")
    assert "A" * 20 in result.messages[1].content
    assert "B" * 20 not in result.messages[1].content
    assert result.token_counts.context <= template.max_context_tokens


def test_render_refuses_when_every_passage_exceeds_the_budget() -> None:
    template = replace(load_prompt_template(PROMPT_PATH), max_context_tokens=1)
    passages = [
        Passage(passage_id="p1", title="One", text="A" * 20),
        Passage(passage_id="p2", title="Two", text="B" * 20),
    ]

    result = render_prompt(template, "Question?", passages, WordCounter())

    assert result.refusal == template.refusal
    assert result.messages == ()
    assert result.used_passage_ids == ()
    assert result.dropped_passage_ids == ("p1", "p2")
    assert result.token_counts.context == 0


def test_render_refuses_empty_context_without_rendering_messages() -> None:
    template = load_prompt_template(PROMPT_PATH)

    result = render_prompt(template, "What is a list?", [], WordCounter())

    assert result.refusal == template.refusal
    assert result.messages == ()
    assert result.used_passage_ids == ()
    assert result.dropped_passage_ids == ()
    assert result.token_counts.context == 0


def test_render_refuses_empty_context_before_enforcing_question_budget() -> None:
    template = load_prompt_template(PROMPT_PATH)

    result = render_prompt(template, "word " * 150, [], WordCounter())

    assert result.refusal == template.refusal
    assert result.messages == ()


def test_render_raises_when_system_exceeds_budget() -> None:
    template = replace(load_prompt_template(PROMPT_PATH), max_system_tokens=10)

    with pytest.raises(PromptBudgetError, match="system"):
        render_prompt(
            template,
            "Question?",
            [Passage(passage_id="p1", title="One", text="Text")],
            WordCounter(),
        )


def test_render_raises_when_question_exceeds_budget() -> None:
    template = replace(load_prompt_template(PROMPT_PATH), max_question_tokens=1)

    with pytest.raises(PromptBudgetError, match="question"):
        render_prompt(
            template,
            "A question that cannot fit",
            [Passage(passage_id="p1", title="One", text="Text")],
            WordCounter(),
        )


def test_render_context_is_the_block_used_for_the_budget() -> None:
    passages = [
        Passage(passage_id="p1", title="One", text="First body."),
        Passage(passage_id="p2", title="Two", text="Second body."),
    ]

    block = render_context(passages)
    result = render_prompt(load_prompt_template(PROMPT_PATH), "Question?", passages, WordCounter())

    assert block in result.messages[1].content
    assert result.token_counts.context == WordCounter().count(block)


@pytest.mark.skipif(
    os.environ.get("RAGOPT_TEST_QWEN_TOKENIZER") != "1",
    reason="set RAGOPT_TEST_QWEN_TOKENIZER=1 to download the pinned Qwen3 tokenizer",
)
def test_committed_prompt_fits_real_qwen3_budget() -> None:
    template = load_prompt_template(PROMPT_PATH)

    result = render_prompt(
        template,
        "How do I list files in Python?",
        [Passage("py-os-listdir", "os.listdir", "Return a list of directory entries.")],
        QwenTokenCounter.from_config(MODELS_PATH),
    )

    assert result.token_counts.system <= template.max_system_tokens
    assert result.token_counts.context <= template.max_context_tokens
    assert result.token_counts.question <= template.max_question_tokens


def test_render_reports_prompt_and_tokenizer_provenance() -> None:
    template = load_prompt_template(PROMPT_PATH)
    counter = WordCounter()

    result = render_prompt(
        template,
        "Question?",
        [Passage(passage_id="p1", title="One", text="Text")],
        counter,
    )

    assert result.prompt_id == template.prompt_id
    assert result.prompt_version == template.version
    assert result.prompt_sha256 == template.sha256
    assert result.tokenizer_model == counter.model_id
    assert result.tokenizer_revision == counter.revision
    assert result.token_counts.system == len(result.messages[0].content.split())
    assert result.token_counts.question == 1
    assert result.token_counts.context == 5
    assert result.token_counts.user == len(result.messages[1].content.split())

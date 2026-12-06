"""Validate the committed RAG prompt template."""

from __future__ import annotations

import string
import tomllib
from pathlib import Path

PROMPT_PATH = Path(__file__).resolve().parents[1] / "config" / "prompts" / "rag_v1.toml"


def load_prompt() -> dict:
    with PROMPT_PATH.open("rb") as handle:
        return tomllib.load(handle)


def test_prompt_metadata() -> None:
    prompt = load_prompt()
    assert prompt["id"] == "rag_v1"
    assert prompt["version"] >= 1
    assert prompt["max_context_tokens"] == 2000
    assert prompt["citation_style"] == "numeric"
    assert prompt["refusal"].strip()


def test_prompt_placeholders_render() -> None:
    prompt = load_prompt()
    system = string.Template(prompt["system"])
    user = string.Template(prompt["user"])

    assert system.is_valid()
    assert user.is_valid()
    assert "$refusal" in prompt["system"]
    assert "$context" in prompt["user"]
    assert "$question" in prompt["user"]

    rendered_system = system.substitute(refusal=prompt["refusal"])
    rendered_user = user.substitute(context="[1] sample", question="What is a sample?")

    assert prompt["refusal"] in rendered_system
    assert "[1] sample" in rendered_user
    assert "What is a sample?" in rendered_user

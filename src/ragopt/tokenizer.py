"""Pinned token counters for prompt and retrieval budgets.

The Qwen3 tokenizer is pinned in ``config/models.toml`` so the prompt renderer
(#25) and evaluation metrics (#10) count tokens the same way.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Protocol

MODELS_PATH = Path("config/models.toml")


class TokenizerConfigError(ValueError):
    """The committed tokenizer pin is missing or malformed."""


class TokenCounter(Protocol):
    """Count tokens the same way for every rendered prompt."""

    model_id: str
    revision: str

    def count(self, text: str) -> int: ...


class QwenTokenCounter:
    """Token counter backed by the pinned Qwen3 tokenizer on the Hugging Face Hub."""

    def __init__(self, model_id: str, revision: str, tokenizer=None) -> None:
        self.model_id = model_id
        self.revision = revision
        self._tokenizer = tokenizer

    @classmethod
    def from_config(cls, path: Path = MODELS_PATH) -> QwenTokenCounter:
        try:
            config = tomllib.loads(path.read_bytes().decode("utf-8"))
            section = config["models"]["tokenizer"]
            return cls(str(section["model_id"]), str(section["revision"]))
        except (KeyError, TypeError, tomllib.TOMLDecodeError) as error:
            raise TokenizerConfigError(f"{path}: missing [models.tokenizer] pin") from error

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            self._tokenizer = Tokenizer.from_pretrained(self.model_id, revision=self.revision)
        return self._tokenizer

    def count(self, text: str) -> int:
        # The budget covers the rendered text, not chat-template control tokens.
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

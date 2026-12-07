"""Talk to the local Ollama server: model lock check and streamed chat."""

from __future__ import annotations

import os
import time
import tomllib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ragopt.prompt import Message

MODELS_PATH = Path("config/models.toml")
DEFAULT_URL = "http://localhost:11434"


class LLMError(RuntimeError):
    """Ollama is unreachable, or the installed model does not match the lock."""


@dataclass(frozen=True, slots=True)
class ModelPin:
    role: str
    tag: str
    digest: str


@dataclass(frozen=True, slots=True)
class Generation:
    text: str
    ttft_s: float | None
    total_s: float
    prompt_tokens: int
    output_tokens: int
    prefill_tok_s: float | None
    decode_tok_s: float | None
    load_s: float | None


class ChatClient(Protocol):
    def list(self) -> Any: ...

    def chat(self, **kwargs: Any) -> Iterator[Any]: ...


def ollama_url() -> str:
    return os.environ.get("RAGOPT_OLLAMA_URL", DEFAULT_URL)


def load_model_pin(role: str, path: Path = MODELS_PATH) -> ModelPin:
    models = tomllib.loads(path.read_bytes().decode("utf-8"))["models"]
    if role not in models or "tag" not in models[role]:
        raise LLMError(f"{path}: no Ollama model for role {role!r}")
    return ModelPin(role, str(models[role]["tag"]), str(models[role]["digest"]))


def check_model(client: ChatClient, pin: ModelPin) -> None:
    """Raise LLMError unless the server is reachable and holds the pinned digest."""
    try:
        installed = client.list().models
    except Exception as error:  # httpx/connection errors vary by platform
        raise LLMError(
            f"Ollama is not reachable at {ollama_url()}: start it with `ollama serve` ({error})"
        ) from error
    for model in installed:
        if model.model == pin.tag:
            if not model.digest.startswith(pin.digest):
                raise LLMError(
                    f"{pin.tag}: installed digest {model.digest[:12]} does not match the lock "
                    f"{pin.digest}; re-pull the model or update config/models.toml"
                )
            return
    raise LLMError(f"{pin.tag} is not installed: run `ollama pull {pin.tag}`")


def _get(chunk: Any, key: str, default: Any = None) -> Any:
    if isinstance(chunk, dict):
        return chunk.get(key, default)
    return getattr(chunk, key, default)


def _rate(tokens: int, duration_ns: int | None) -> float | None:
    return tokens / (duration_ns / 1e9) if tokens and duration_ns else None


def stream_chat(
    client: ChatClient,
    model: str,
    messages: Sequence[Message],
    options: dict[str, Any],
    on_token: Callable[[str], None] | None = None,
) -> Generation:
    """Stream one chat completion, calling ``on_token`` per text delta."""
    started = time.perf_counter()
    ttft: float | None = None
    parts: list[str] = []
    final: Any = None
    try:
        stream = client.chat(
            model=model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            options=options,
            stream=True,
            think=False,
        )
        for chunk in stream:
            delta = _get(_get(chunk, "message"), "content", "") or ""
            if delta:
                if ttft is None:
                    ttft = time.perf_counter() - started
                parts.append(delta)
                if on_token:
                    on_token(delta)
            if _get(chunk, "done"):
                final = chunk
    except LLMError:
        raise
    except Exception as error:
        raise LLMError(f"generation failed: {error}") from error

    prompt_tokens = int(_get(final, "prompt_eval_count", 0) or 0)
    output_tokens = int(_get(final, "eval_count", 0) or 0)
    load_ns = _get(final, "load_duration")
    return Generation(
        text="".join(parts),
        ttft_s=ttft,
        total_s=time.perf_counter() - started,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        prefill_tok_s=_rate(prompt_tokens, _get(final, "prompt_eval_duration")),
        decode_tok_s=_rate(output_tokens, _get(final, "eval_duration")),
        load_s=load_ns / 1e9 if load_ns else None,
    )


def make_client() -> ChatClient:
    import ollama

    return ollama.Client(host=ollama_url())

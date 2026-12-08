"""Read JSONL inputs and enforce the frozen-question hash discipline.

ADR 0001 freezes both evaluation files with a sibling `.sha256` sidecar. The
sidecar holds the SHA-256 of the committed bytes (full file) and of every split's
canonical JSONL serialisation. Evaluation refuses to score a file whose bytes or
split rows do not match.

This module also holds the small JSON/hash helpers shared with
``scripts/embedding_benchmark.py`` so the benchmark and the evaluation path
cannot drift apart.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class FrozenHashError(ValueError):
    """A frozen evaluation file does not match its committed hash sidecar."""


@dataclass(frozen=True, slots=True)
class FrozenSplit:
    """One verified split of a frozen question file."""

    path: Path
    split: str
    questions: tuple[dict[str, Any], ...]
    file_sha256: str
    split_sha256: str
    n_total: int


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_jsonl_bytes(items: Iterable[Mapping[str, Any]]) -> bytes:
    """ADR 0001 canonicalisation: sorted keys, compact separators, one LF per row."""
    return b"".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        + b"\n"
        for item in items
    )


def corpus_hash(passages: Iterable[Mapping[str, Any]]) -> str:
    """Hash the indexed text, independent of passage file ordering."""
    digest = hashlib.sha256()
    for passage in sorted(passages, key=lambda item: item["passage_id"]):
        digest.update(str(passage["passage_id"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(passage["text"]).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def split_questions(path: Path, split: str) -> list[dict[str, Any]]:
    return [item for item in read_jsonl(path) if item.get("split") == split]


def _sidecar_entries(path: Path) -> dict[str, str]:
    sidecar = path.with_suffix(".sha256")
    if not sidecar.exists():
        raise FrozenHashError(f"{path}: missing {sidecar.name}; cannot verify the frozen set")
    entries: dict[str, str] = {}
    for line in sidecar.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            entries[parts[1]] = parts[0]
    return entries


def _entry(entries: Mapping[str, str], *names: str) -> str | None:
    for name in names:
        if name in entries:
            return entries[name]
    return None


def expected_split_hash(path: Path, split: str) -> str | None:
    """Return the frozen split hash, or ``None`` when the sidecar has no entry."""
    if not path.with_suffix(".sha256").exists():
        return None
    entries = _sidecar_entries(path)
    return _entry(entries, f"{path.name}#split={split}", f"{path}#split={split}")


def verify_frozen_split(path: Path, split: str) -> FrozenSplit:
    """Read one split and refuse when the full-file or split hash differs."""
    entries = _sidecar_entries(path)
    expected_file = _entry(entries, path.name, str(path))
    if expected_file is None:
        raise FrozenHashError(f"{path}: no full-file hash in {path.with_suffix('.sha256').name}")

    rows = split_questions(path, split)
    expected_split = _entry(entries, f"{path.name}#split={split}", f"{path}#split={split}")
    if expected_split is None:
        raise FrozenHashError(f"{path}: no hash for split={split}")

    actual_file = file_sha256(path)
    if actual_file != expected_file:
        raise FrozenHashError(
            f"{path}: full-file hash mismatch: expected {expected_file}, computed {actual_file}"
        )

    actual_split = hashlib.sha256(canonical_jsonl_bytes(rows)).hexdigest()
    if actual_split != expected_split:
        raise FrozenHashError(
            f"{path}#split={split}: split hash mismatch: "
            f"expected {expected_split}, computed {actual_split}"
        )

    return FrozenSplit(
        path=path,
        split=split,
        questions=tuple(rows),
        file_sha256=actual_file,
        split_sha256=actual_split,
        n_total=len(read_jsonl(path)),
    )

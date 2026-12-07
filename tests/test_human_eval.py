import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


he = _load("human_eval", ROOT / "scripts" / "human_eval.py")


def fake_document(monkeypatch, tmp_path: Path, text: str) -> None:
    """Point the resolver at a temporary document for one section."""
    path = tmp_path / "doc.md"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(he, "normalized_path", lambda _sid: path)
    monkeypatch.setattr(he, "section_bounds", lambda _rows, _sid: (0, len(text)))


def test_allocate_uses_largest_remainder():
    split = he._allocate(10, {"easy": 1, "medium": 1, "hard": 1})
    assert sum(split.values()) == 10
    assert set(split.values()) <= {3, 4}
    assert sum(he._allocate(25, {"easy": 11, "medium": 20, "hard": 7}).values()) == 25


def test_assign_splits_hits_dev_target_and_is_stable():
    items = [
        {"id": f"hum-py-{i:08x}", "domain": "python", "difficulty": d}
        for i, d in enumerate(["easy"] * 11 + ["medium"] * 20 + ["hard"] * 7)
    ]
    he.assign_splits(items)
    assert len([item for item in items if item["split"] == "dev"]) == he.DEV_TARGETS["python"]
    assert len([item for item in items if item["split"] == "test"]) == 13
    first = [item["split"] for item in items]
    he.assign_splits(items)
    assert [item["split"] for item in items] == first


def test_resolve_quote_returns_unique_span(monkeypatch, tmp_path):
    text = "Alpha beta gamma delta epsilon zeta eta theta."
    fake_document(monkeypatch, tmp_path, text)
    span = he.resolve_quote([], "python/x#y", "gamma delta epsilon zeta eta theta")
    assert text[span[0] : span[1]] == "gamma delta epsilon zeta eta theta"


def test_resolve_quote_rejects_short_quote(monkeypatch, tmp_path):
    fake_document(monkeypatch, tmp_path, "Alpha beta gamma delta epsilon zeta.")
    with pytest.raises(ValueError, match="need at least 6"):
        he.resolve_quote([], "python/x#y", "alpha beta")


def test_resolve_quote_rejects_ambiguous_quote(monkeypatch, tmp_path):
    text = "Alpha beta gamma delta epsilon zeta. Alpha beta gamma delta epsilon zeta."
    fake_document(monkeypatch, tmp_path, text)
    with pytest.raises(ValueError, match="ambiguous"):
        he.resolve_quote([], "python/x#y", "alpha beta gamma delta epsilon zeta")


def test_resolve_quote_rejects_missing_quote(monkeypatch, tmp_path):
    fake_document(monkeypatch, tmp_path, "Alpha beta gamma delta epsilon zeta.")
    with pytest.raises(ValueError, match="not found"):
        he.resolve_quote([], "python/x#y", "one two three four five six")


def check(monkeypatch, tmp_path, question: str, text: str, difficulty: str = "easy"):
    fake_document(monkeypatch, tmp_path, text)
    rows = [{"section_id": "python/x#y", "heading_path": ["Page", "Section name"]}]
    item = {
        "question": question,
        "difficulty": difficulty,
        "split": "dev",
        "author": "S4afou",
        "domain": "python",
        "section_id": "python/x#y",
        "support_span": [0, 5],
    }
    return he.check_question(item, rows)


def test_check_question_accepts_a_clean_question(monkeypatch, tmp_path):
    assert (
        check(monkeypatch, tmp_path, "Why does the resolver need a longer quote?", "Alpha beta.")
        == []
    )


def test_check_question_flags_prompt_artifacts(monkeypatch, tmp_path):
    reasons = check(
        monkeypatch, tmp_path, "According to the passage, why is this true?", "Alpha beta."
    )
    assert "prompt_artifact" in reasons


def test_check_question_flags_short_and_unpunctuated(monkeypatch, tmp_path):
    reasons = check(monkeypatch, tmp_path, "Why so short", "Alpha beta.")
    assert "too_short" in reasons
    assert "not_a_question" in reasons


def test_check_question_flags_heading_reuse(monkeypatch, tmp_path):
    reasons = check(monkeypatch, tmp_path, "What does section name describe here?", "Alpha beta.")
    assert "heading_reuse" in reasons

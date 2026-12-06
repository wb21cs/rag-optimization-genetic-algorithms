import hashlib
import importlib.util
import io
import json
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


gen = _load("generate_questions", ROOT / "scripts" / "generate_questions.py")
audit = _load("audit_questions", ROOT / "scripts" / "audit_questions.py")


def passage_row(text: str, *, section: str = "python/x#y", start: int = 0, heading=None):
    return {
        "section_id": section,
        "passage_id": f"{section}/1@abc123456789",
        "corpus": section.split("/")[0],
        "doc_path": "x",
        "title": "Page",
        "heading_path": heading or ["Page", "Section name"],
        "ordinal": 1,
        "char_start": start,
        "char_end": start + len(text),
        "content_hash": "abc123456789",
        "text": text,
    }


def test_resolve_quote_exact_and_fuzzy():
    words = [f"w{i}" for i in range(24)]
    passage = " ".join(words) + "."
    exact = " ".join(words[4:20])
    assert gen.resolve_quote(passage, exact) is not None

    fuzzy = " ".join(words[4:23] + ["changed"])  # 19/20 tokens = 0.95
    assert gen.resolve_quote(passage, fuzzy) is not None

    changed_two = " ".join(words[4:22] + ["a", "b"])  # 18/20 = 0.90
    assert gen.resolve_quote(passage, changed_two) is None


def test_resolve_quote_rejects_short_quotes():
    passage = "alpha beta gamma delta epsilon zeta eta theta iota"
    assert gen.resolve_quote(passage, "alpha beta gamma delta epsilon zeta eta") is None
    assert gen.resolve_quote(passage, "alpha beta gamma delta epsilon zeta eta theta") is not None


def test_ngram_overlap_detects_copied_phrase():
    passage = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
    assert gen.has_ngram_overlap("What is alpha beta gamma delta epsilon zeta eta theta?", passage)
    assert not gen.has_ngram_overlap("How do I change the runtime settings?", passage)


def test_heading_reuse():
    row = passage_row("text", heading=["Page", "Using the issue tracker"])
    assert gen.reuses_heading("While using the issue tracker, what fails?", row)
    assert not gen.reuses_heading("How do I report a bug?", row)


def test_check_question_offsets_are_document_absolute():
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    row = passage_row(text, start=1000)
    question = "Which keyword comes right after zeta in the list?"
    reasons, span = gen.check_question(
        question, "gamma delta epsilon zeta eta theta iota kappa", row
    )
    assert reasons == []
    assert span is not None
    assert span[0] == 1000 + text.index("gamma")
    assert span[1] == 1000 + text.index("kappa") + len("kappa")


def test_check_question_rejects_degenerate_forms():
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    row = passage_row(text)
    reasons, _ = gen.check_question(
        "Too short?", "gamma delta epsilon zeta eta theta iota kappa", row
    )
    assert "too_short" in reasons

    reasons, _ = gen.check_question(
        "According to the text, what does gamma do?",
        "gamma delta epsilon zeta eta theta iota kappa",
        row,
    )
    assert "prompt_artifact" in reasons

    reasons, _ = gen.check_question(
        "What does gamma do", "gamma delta epsilon zeta eta theta iota kappa", row
    )
    assert "not_a_question" in reasons


def test_sample_passages_is_one_per_section_and_deterministic():
    rows = []
    for index in range(6):
        for ordinal in (1, 2):
            text = " ".join(f"s{index}w{ordinal}n{i}" for i in range(70))
            row = passage_row(
                text, section=f"python/doc{index}#sec{index}", start=index * 10, heading=[]
            )
            row["ordinal"] = ordinal
            rows.append(row)
    picked = gen.sample_passages(rows, 3, stage="test")
    assert len({row["section_id"] for row in picked}) == 3
    again = gen.sample_passages(rows, 3, stage="test")
    assert [row["passage_id"] for row in picked] == [row["passage_id"] for row in again]
    excluded = frozenset(row["section_id"] for row in picked)
    rest = gen.sample_passages(rows, 6, stage="test", exclude=excluded)
    assert not {row["section_id"] for row in rest} & excluded


def test_domain_attempts_follow_the_research_shares():
    counts = gen.domain_attempts(1000)
    assert counts == {"python": 350, "postgres": 320, "docker": 190, "git": 140}
    assert sum(counts.values()) == 1000


def test_cap_domains_trims_to_proportional_targets():
    items = []
    for domain in gen.DOMAIN_SHARE:
        for index in range(20):
            items.append({"id": f"gen-{domain}-{index}", "domain": domain, "question": "q"})
    kept, targets = gen.cap_domains(items, 40)
    assert sum(targets.values()) == 40
    assert len(kept) == 40
    counts = {domain: sum(1 for item in kept if item["domain"] == domain) for domain in targets}
    for domain, target in targets.items():
        assert counts[domain] <= max(target, 0)
    assert kept == sorted(kept, key=lambda item: (item["domain"], item["id"]))


def _write_ledger(work: Path, count: int = 40):
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    domains = list(gen.DOMAIN_SHARE)
    for index in range(count):
        domain = domains[index % len(domains)]
        rows.append(
            {
                "id": f"raw-{index}",
                "section_id": f"{domain}/doc{index}#sec",
                "passage_id": f"{domain}/doc{index}#sec/1@h",
                "domain": domain,
                "question": f"What does tool {index} do?",
                "quote": "quote",
                "support_span": [index, index + 10],
                "status": "accepted",
                "reasons": [],
                "model": gen.MODEL,
                "prompt_hash": "x",
                "created_at": "now",
            }
        )
    (work / "main-ledger.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_accepted_candidates_can_filter_to_the_frozen_plan(tmp_path, monkeypatch):
    work = tmp_path / "work"
    _write_ledger(work, count=4)
    monkeypatch.setattr(gen, "WORK", work)

    rows = gen.accepted_candidates({"python/doc0#sec"})
    assert [row["section_id"] for row in rows] == ["python/doc0#sec"]


def test_topup_rows_survive_the_main_plan_filter(tmp_path, monkeypatch):
    work = tmp_path / "work"
    _write_ledger(work, count=1)
    topup = {
        "section_id": "python/extra#sec",
        "domain": "python",
        "status": "accepted",
        "reasons": [],
    }
    (work / "topup-ledger.jsonl").write_text(json.dumps(topup) + "\n", encoding="utf-8")
    monkeypatch.setattr(gen, "WORK", work)

    rows = gen.accepted_candidates({"python/doc0#sec"})
    assert {row["section_id"] for row in rows} == {
        "python/doc0#sec",
        "python/extra#sec",
    }


def test_main_plan_is_frozen_and_reused(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    pilot = [{"section_id": f"pilot/{index}"} for index in range(gen.PILOT_SIZE)]
    (work / "pilot-ledger.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in pilot), encoding="utf-8"
    )
    monkeypatch.setattr(gen, "WORK", work)
    calls = []

    def fake_plan_sample(stage, total, exclude):
        calls.append((stage, total, exclude))
        return [{"section_id": "python/x#y", "corpus": "python"}]

    monkeypatch.setattr(gen, "plan_sample", fake_plan_sample)

    first = gen.main_plan()
    second = gen.main_plan()

    assert first == second
    assert len(calls) == 1
    assert (work / "main-plan.jsonl").exists()


def test_main_plan_requires_a_complete_pilot(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    (work / "pilot-ledger.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(gen, "WORK", work)

    with pytest.raises(SystemExit):
        gen.main_plan()


def test_finalize_refuses_a_missing_human_set(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "WORK", tmp_path / "work")

    with pytest.raises(SystemExit):
        gen.finalize(tmp_path / "questions.jsonl")


def test_finalize_writes_split_hashes_and_manifest(tmp_path, monkeypatch):
    work = tmp_path / "work"
    eval_dir = tmp_path / "eval"
    corpus_manifest = tmp_path / "corpus.json"
    corpus_manifest.write_text("{}", encoding="utf-8")
    _write_ledger(work)

    monkeypatch.setattr(gen, "WORK", work)
    monkeypatch.setattr(gen, "EVAL", eval_dir)
    monkeypatch.setattr(gen, "CORPUS_MANIFEST", corpus_manifest)
    monkeypatch.setattr(gen, "dedupe", lambda items: (items, {"method": "test"}))

    manifest = gen.finalize()
    generated = eval_dir / "generated.jsonl"
    rows = [json.loads(line) for line in generated.read_text().splitlines()]
    assert len(rows) == 34  # python/postgres capped at 10 by availability
    assert {row["split"] for row in rows} == {"dev", "test"}
    assert manifest["frozen"] is False
    assert manifest["final_count"] == len(rows)

    sums = (eval_dir / "generated.sha256").read_text().splitlines()
    assert len(sums) == 3
    assert sums[0].split()[0] == hashlib.sha256(generated.read_bytes()).hexdigest()
    assert manifest["hashes"]["generated.jsonl"] == sums[0].split()[0]

    dev = [row for row in rows if row["split"] == "dev"]
    test = [row for row in rows if row["split"] == "test"]
    assert abs(len(dev) / len(rows) - 0.75) < 0.06
    assert sum(1 for _ in dev) + sum(1 for _ in test) == len(rows)


def test_finalize_drops_human_sections_and_freezes(tmp_path, monkeypatch):
    work = tmp_path / "work"
    eval_dir = tmp_path / "eval"
    corpus_manifest = tmp_path / "corpus.json"
    corpus_manifest.write_text("{}", encoding="utf-8")
    _write_ledger(work)

    monkeypatch.setattr(gen, "WORK", work)
    monkeypatch.setattr(gen, "EVAL", eval_dir)
    monkeypatch.setattr(gen, "CORPUS_MANIFEST", corpus_manifest)
    monkeypatch.setattr(gen, "dedupe", lambda items: (items, {"method": "test"}))

    dropped = json.loads((work / "main-ledger.jsonl").read_text().splitlines()[0])["section_id"]
    human = tmp_path / "questions.jsonl"
    human.write_text(json.dumps({"section_id": dropped}) + "\n", encoding="utf-8")

    manifest = gen.finalize(human)
    rows = [json.loads(line) for line in (eval_dir / "generated.jsonl").read_text().splitlines()]
    assert manifest["frozen"] is True
    assert manifest["dropped_human_sections"] == 1
    assert all(row["section_id"] != dropped for row in rows)


def test_parse_json_strips_code_fences():
    assert gen.parse_json('```json\n{"question": "q", "quote": "x"}\n```')["question"] == "q"
    assert gen.parse_json('noise {"question": "q"} trailing')["question"] == "q"
    try:
        gen.parse_json("not json")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_groq_chat_parses_the_completion(monkeypatch):
    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self.payload

    body = json.dumps(
        {"choices": [{"message": {"content": '{"question": "q", "quote": "x"}'}}]}
    ).encode()

    def fake_urlopen(req, timeout):
        assert req.get_header("Authorization") == "Bearer key"
        return FakeResponse(body)

    monkeypatch.setattr(gen.request, "urlopen", fake_urlopen)
    assert gen.groq_chat("key", "prompt") == '{"question": "q", "quote": "x"}'


def http_error(status: int, payload: dict, headers: dict | None = None):
    return urllib.error.HTTPError(
        "https://api.groq.com/openai/v1/chat/completions",
        status,
        "rate limited",
        headers or {},
        io.BytesIO(json.dumps(payload).encode()),
    )


def test_groq_chat_fails_fast_on_the_daily_quota(monkeypatch):
    calls = []
    sleeps = []
    payload = {
        "error": {
            "message": (
                "Rate limit reached ... on tokens per day (TPD): Limit 200000, "
                "Used 199254. Please try again in 57.024s."
            ),
            "type": "tokens",
            "code": "rate_limit_exceeded",
        }
    }

    def fake_urlopen(req, timeout):
        calls.append(1)
        raise http_error(429, payload, {"retry-after": "57"})

    monkeypatch.setattr(gen.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(gen.time, "sleep", lambda seconds: sleeps.append(seconds))
    with pytest.raises(gen.DailyQuotaError, match="daily quota"):
        gen.groq_chat("key", "prompt")
    assert len(calls) == 1
    assert sleeps == []


def test_groq_chat_still_retries_a_minute_limit(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode()

    calls = []
    sleeps = []
    payload = {
        "error": {
            "message": "Rate limit reached ... on tokens per minute (TPM): Limit 8000",
            "type": "tokens",
            "code": "rate_limit_exceeded",
        }
    }

    def fake_urlopen(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise http_error(429, payload, {"retry-after": "1"})
        return FakeResponse()

    monkeypatch.setattr(gen.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(gen.time, "sleep", lambda seconds: sleeps.append(seconds))
    assert gen.groq_chat("key", "prompt") == "{}"
    assert len(calls) == 2
    assert len(sleeps) == 1
    assert 1 <= sleeps[0] <= 2.1


def test_groq_chat_sends_an_explicit_user_agent(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode()

    seen = {}

    def fake_urlopen(req, timeout):
        seen["ua"] = req.get_header("User-agent") or ""
        return FakeResponse()

    monkeypatch.setattr(gen.request, "urlopen", fake_urlopen)
    gen.groq_chat("key", "prompt")
    assert seen["ua"]
    assert "Python-urllib" not in seen["ua"]


def test_accepted_candidates_handles_empty_ledgers(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "WORK", tmp_path)
    assert gen.accepted_candidates() == []


def test_accepted_candidates_ids_are_per_section(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "WORK", tmp_path)
    rows = []
    for index, domain in enumerate(("python", "postgres")):
        rows.append(
            {
                "section_id": f"{domain}/doc{index}#sec",
                "passage_id": f"{domain}/doc{index}#sec/1@h",
                "domain": domain,
                "question": f"How does tool {index} behave on input?",
                "quote": "quote",
                "support_span": [0, 5],
                "status": "accepted",
                "reasons": [],
            }
        )
    (tmp_path / "main-ledger.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    out = gen.accepted_candidates()
    assert len({row["id"] for row in out}) == 2
    for row in out:
        assert row["id"].endswith(hashlib.sha256(row["section_id"].encode()).hexdigest()[:10])


def test_run_batch_writes_and_resumes_the_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "WORK", tmp_path)
    monkeypatch.setattr(gen, "api_key", lambda: "test-key")

    def fake_run(client_key, row):
        return {
            "section_id": row["section_id"],
            "domain": row["corpus"],
            "status": "accepted",
            "reasons": [],
        }

    monkeypatch.setattr(gen, "run_single", fake_run)
    rows = [passage_row("text " * 60, section=f"python/doc{index}#sec") for index in range(3)]
    assert gen.run_batch("main", rows, concurrency=2) is True
    ledger = (tmp_path / "main-ledger.jsonl").read_text().splitlines()
    assert len(ledger) == 3

    assert gen.run_batch("main", rows, concurrency=2) is True  # resume: no duplicates
    assert len((tmp_path / "main-ledger.jsonl").read_text().splitlines()) == 3


def test_run_batch_stops_on_the_daily_quota(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "WORK", tmp_path)
    monkeypatch.setattr(gen, "api_key", lambda: "test-key")
    calls = []

    def fake_run(client_key, row):
        calls.append(row["section_id"])
        raise gen.DailyQuotaError("daily quota exhausted")

    monkeypatch.setattr(gen, "run_single", fake_run)
    rows = [passage_row("text " * 60, section=f"python/doc{index}#sec") for index in range(20)]
    assert gen.run_batch("main", rows, concurrency=2) is False
    errors = [
        json.loads(line) for line in (tmp_path / "main-errors.jsonl").read_text().splitlines()
    ]
    assert len(errors) == 1
    assert calls


def test_main_returns_3_on_the_daily_quota(monkeypatch):
    monkeypatch.setattr(gen, "preflight", lambda: [])
    monkeypatch.setattr(gen, "plan_sample", lambda *args, **kwargs: [])
    monkeypatch.setattr(gen, "run_batch", lambda *args, **kwargs: False)
    assert gen.main(["pilot"]) == 3


def test_audit_sample_and_report(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    generated = tmp_path / "generated.jsonl"
    passages = tmp_path / "passages.jsonl"
    sheet = work / "review-sheet.jsonl"
    manifest = tmp_path / "manifest.json"

    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    rows = []
    passage_rows = []
    for index, domain in enumerate(("python", "postgres", "docker", "git")):
        section = f"{domain}/doc{index}#sec"
        rows.append(
            {
                "id": f"gen-{domain[:2]}-{index}",
                "question": f"How does tool {index} behave on input?",
                "section_id": section,
                "support_span": [10, 40],
                "domain": domain,
                "split": "dev",
            }
        )
        passage_rows.append(
            {
                "section_id": section,
                "char_start": 0,
                "char_end": len(text),
                "text": text,
            }
        )
    generated.write_text("".join(json.dumps(row) + "\n" for row in rows))
    passages.write_text("".join(json.dumps(row) + "\n" for row in passage_rows))
    manifest.write_text(json.dumps({"generated_at": "now"}))

    monkeypatch.setattr(audit, "GENERATED", generated)
    monkeypatch.setattr(audit, "PASSAGES", passages)
    monkeypatch.setattr(audit, "SHEET", sheet)
    monkeypatch.setattr(audit, "WORK", work)
    monkeypatch.setattr(audit, "MANIFEST", manifest)

    sample = audit.build_sample(size=3)
    assert len(sample) == 3
    assert len({row["domain"] for row in sample}) == 3

    ids = [row["id"] for row in sample]
    labels = {
        ids[0]: "answerable",
        ids[1]: "answerable",
        ids[2]: "leaky",
    }
    for reviewer, shift in (("alice", 0), ("bob", 0)):
        path = work / f"audit-{reviewer}.jsonl"
        path.write_text(
            "".join(
                json.dumps({"id": qid, "reviewer": reviewer, "label": label}) + "\n"
                for qid, label in labels.items()
            )
        )
        assert shift == 0

    result = audit.report(write_manifest=True)
    assert result["sample_size"] == 3
    assert result["raw_agreement"] == 1.0
    assert result["kappa"] == 1.0
    assert result["rates"]["answerable"] == 0.6667
    assert result["targets_met"] is False  # 66% answerable < 90%
    assert json.loads(manifest.read_text())["audit"]["sample_size"] == 3


def test_cohen_kappa():
    assert audit.cohen_kappa(["a", "a", "b", "b"], ["a", "a", "b", "b"]) == 1.0
    assert audit.cohen_kappa(["yes", "yes", "no", "no"], ["yes", "no", "no", "no"]) == 0.5

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ragopt.answer import answer, parse_citations, retrieve
from ragopt.cli import ask as ask_cli
from ragopt.cli.demo import format_baseline_answer, format_genome_diff, format_passages
from ragopt.demo import DemoRuntime, DemoSettings, load_demo_questions, load_demo_settings
from ragopt.llm import LLMError, ModelPin, check_model
from ragopt.pipeline import PipelineConfigError, genome_diff, load_pipeline_config
from ragopt.prompt import load_prompt_template
from ragopt.retrieval import EmbeddingConfig, HybridRetriever, index_problems

VOCAB = ("venv", "docker", "memory", "index", "commit")


class FakeEncoder:
    """One dimension per keyword, so retrieval order is predictable."""

    def encode(self, texts, **_kwargs):
        rows = []
        for text in texts:
            row = np.array([text.lower().count(w) for w in VOCAB], dtype=np.float32) + 0.01
            rows.append(row / np.linalg.norm(row))
        return np.stack(rows)


class WordCounter:
    model_id = "fake"
    revision = "0"

    def count(self, text: str) -> int:
        return len(text.split())


class FakeClient:
    def __init__(self, reply: str = "Use python -m venv [1].", digest: str = "abc123def456"):
        self.reply = reply
        self.digest = digest
        self.calls = 0

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model="demo:4b", digest=self.digest + "ff")])

    def chat(self, **_kwargs):
        self.calls += 1
        for word in self.reply.split(" "):
            yield {"message": {"content": word + " "}, "done": False}
        yield {
            "message": {"content": ""},
            "done": True,
            "prompt_eval_count": 100,
            "prompt_eval_duration": 500_000_000,
            "eval_count": 10,
            "eval_duration": 400_000_000,
            "load_duration": 1_000_000,
        }


PASSAGES = [
    {"passage_id": "python/venv#create/1@a", "title": "venv", "text": "Create a venv with venv."},
    {"passage_id": "docker/run#memory/1@b", "title": "Memory", "text": "docker memory limits"},
    {"passage_id": "pg/sql#index/1@c", "title": "CREATE INDEX", "text": "index concurrently"},
    {"passage_id": "git/reset#commit/1@d", "title": "git reset", "text": "undo a commit"},
]


def write_config(
    path: Path, *, index: Path, top_k: int = 2, alpha: float = 1.0, name: str = "base"
) -> Path:
    path.write_text(
        f'name = "{name}"\ntag = "{name}"\n'
        "[chunking]\nchunk_size = 512\noverlap = 0\n"
        f'[retrieval]\nindex = "{index.as_posix()}"\ntop_k = {top_k}\n'
        f"candidate_depth = 10\nalpha = {alpha}\nrrf_k = 60\n"
        "[generation]\nnum_ctx = 4096\nnum_predict = 256\ntemperature = 0.0\nseed = 42\n",
        encoding="utf-8",
    )
    return path


EMBEDDING = EmbeddingConfig(
    model_id="fake",
    revision="0",
    max_seq_length=512,
    normalize_embeddings=True,
    query_prefix="",
    omp_num_threads=1,
)


@pytest.fixture
def corpus(tmp_path: Path):
    index = tmp_path / "index"
    index.mkdir()
    (index / "passages.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in PASSAGES), encoding="utf-8"
    )
    np.save(index / "vectors.npy", FakeEncoder().encode([p["text"] for p in PASSAGES]))
    return index, EMBEDDING


@pytest.fixture
def runtime(tmp_path: Path, corpus) -> DemoRuntime:
    index, embedding = corpus
    settings = DemoSettings(
        baseline=write_config(tmp_path / "base.toml", index=index),
        tuned=write_config(tmp_path / "tuned.toml", top_k=3, alpha=0.5, index=index, name="t"),
        questions=Path("config/demo/questions.jsonl"),
        baseline_answers=tmp_path / "answers.json",
        model_role="demo",
        fallback_role="iteration",
    )
    rt = DemoRuntime(
        settings,
        client=FakeClient(),
        counter=WordCounter(),
        encoder=FakeEncoder(),
        embedding=embedding,
    )
    rt.pin = ModelPin("demo", "demo:4b", "abc123def456")
    return rt


def test_committed_demo_wiring_points_at_baseline_and_winner() -> None:
    settings = load_demo_settings()
    assert settings.baseline == Path("config/pipeline/baseline.toml")
    assert settings.tuned == Path("config/pipeline/winner.toml")
    for path in (settings.baseline, settings.tuned):
        config = load_pipeline_config(path)
        assert config.num_ctx == 4096
        assert config.index == Path("data/index/512")


def test_committed_demo_index_is_consistent_where_built() -> None:
    """The 512 index is git-ignored; check it only on machines that built it."""
    index = load_pipeline_config(load_demo_settings().tuned).index
    if index_problems(index):
        pytest.skip(f"{index} not built on this machine")
    rows = (index / "passages.jsonl").read_text(encoding="utf-8").splitlines()
    assert np.load(index / "vectors.npy").shape == (len(rows), 384)


@pytest.mark.parametrize(
    "path", ["config/demo/fixture-baseline.toml", "config/demo/fixture-tuned.toml"]
)
def test_fixture_demo_configs_and_index_are_consistent(path: str) -> None:
    config = load_pipeline_config(Path(path))
    assert config.num_ctx == 4096
    assert index_problems(config.index) == []
    rows = (config.index / "passages.jsonl").read_text(encoding="utf-8").splitlines()
    assert np.load(config.index / "vectors.npy").shape == (len(rows), 384)


def test_demo_questions_cover_each_domain_and_never_overlap_eval() -> None:
    questions = load_demo_questions(Path("config/demo/questions.jsonl"))
    assert [q.domain for q in questions] == [
        "python",
        "docker",
        "postgres",
        "git",
        "out-of-corpus",
    ]
    eval_texts = set()
    for path in (Path("eval/questions.jsonl"), Path("eval/generated.jsonl")):
        with path.open(encoding="utf-8") as handle:
            eval_texts |= {json.loads(line)["question"].lower() for line in handle if line.strip()}
    assert not {q.question.lower() for q in questions} & eval_texts


def test_pipeline_config_rejects_out_of_range_genes(tmp_path: Path) -> None:
    with pytest.raises(PipelineConfigError, match="outside 1..10"):
        load_pipeline_config(write_config(tmp_path / "c.toml", top_k=11, index=tmp_path))
    with pytest.raises(PipelineConfigError, match="alpha"):
        load_pipeline_config(write_config(tmp_path / "d.toml", alpha=1.5, index=tmp_path))


def test_pipeline_config_reads_the_sampler_pins(tmp_path: Path) -> None:
    path = write_config(tmp_path / "c.toml", index=tmp_path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            "top_k = 20\ntop_p = 0.5\nmin_p = 0.1\nrepeat_penalty = 1.2\nnum_parallel = 2\n"
        )

    config = load_pipeline_config(path)

    assert config.sampler_top_k == 20
    assert config.top_p == 0.5
    assert config.min_p == 0.1
    assert config.repeat_penalty == 1.2
    assert config.num_parallel == 2


def test_genome_diff_lists_changed_genes(tmp_path: Path) -> None:
    a = load_pipeline_config(write_config(tmp_path / "a.toml", top_k=4, index=tmp_path))
    b = load_pipeline_config(write_config(tmp_path / "b.toml", top_k=6, alpha=0.5, index=tmp_path))
    assert genome_diff(a, b) == [("top_k", 4, 6), ("alpha", 1.0, 0.5)]
    assert genome_diff(a, a) == []
    assert "No genome differences" in format_genome_diff(a, a)
    assert "| `top_k` | 4 | 6 |" in format_genome_diff(a, b)


def test_dense_only_ranks_matching_passage_first(corpus) -> None:
    index, embedding = corpus
    retriever = HybridRetriever.open(index, embedding, FakeEncoder())
    hits = retriever.search("limit docker memory", top_k=2, candidate_depth=4, alpha=1.0)
    assert hits[0].passage.passage_id == "docker/run#memory/1@b"
    assert [h.rank for h in hits] == [1, 2]
    assert all(h.bm25_rank is None for h in hits)


def test_bm25_only_and_fused_scores(corpus) -> None:
    index, embedding = corpus
    retriever = HybridRetriever.open(index, embedding, FakeEncoder())
    lexical = retriever.search("undo a commit", top_k=4, candidate_depth=4, alpha=0.0)
    assert lexical[0].passage.passage_id == "git/reset#commit/1@d"
    assert all(h.dense_rank is None for h in lexical)

    fused = retriever.search("undo a commit", top_k=4, candidate_depth=4, alpha=0.5)
    top = fused[0]
    assert top.passage.passage_id == "git/reset#commit/1@d"
    assert top.score == pytest.approx(0.5 / 61 + 0.5 / 61)


def test_missing_index_files_are_reported(tmp_path: Path) -> None:
    assert "missing passages.jsonl, vectors.npy" in index_problems(tmp_path)[0]


def test_answer_streams_and_maps_citations(runtime: DemoRuntime) -> None:
    tokens: list[str] = []
    result = runtime.ask("How do I create a venv?", on_token=tokens.append)
    assert "".join(tokens).strip() == result.answer
    assert [c.passage_id for c in result.citations] == ["python/venv#create/1@a"]
    assert not result.uncited and not result.refused
    assert result.timings["decode_tok_s"] == pytest.approx(25.0)
    assert result.prompt_id == "rag_v1"
    assert result.config["top_k"] == 3


def test_uncited_answer_is_flagged(runtime: DemoRuntime) -> None:
    runtime.client = FakeClient(reply="Just run it.")
    result = runtime.ask("How do I create a venv?")
    assert result.uncited
    assert any("cites no passage" in w for w in result.warnings)


def test_refusal_is_not_flagged_as_uncited(runtime: DemoRuntime) -> None:
    runtime.client = FakeClient(reply="I don't know based on the provided documentation.")
    result = runtime.ask("How do I center a div?")
    assert result.refused and not result.uncited


def test_empty_retrieval_skips_the_llm(runtime: DemoRuntime) -> None:
    client = FakeClient()
    empty = SimpleNamespace(search=lambda _q, **_kw: [])
    result = answer(
        "anything",
        runtime.tuned,
        load_prompt_template(),
        retriever=empty,
        counter=WordCounter(),
        llm=client,
        model="demo:4b",
    )
    assert client.calls == 0
    assert result.refused
    assert result.timings["ttft_s"] is None


def test_parse_citations_handles_lists_and_out_of_range(runtime: DemoRuntime) -> None:
    retrieval = retrieve(
        "venv docker",
        runtime.tuned,
        runtime.template,
        retriever=runtime.retriever(runtime.tuned),
        counter=WordCounter(),
    )
    citations, invalid = parse_citations("A [1, 2] and [9].", retrieval.passages)
    assert [c.n for c in citations] == [1, 2]
    assert invalid == [9]


def test_dropped_passage_is_marked(runtime: DemoRuntime) -> None:
    retrieval = retrieve(
        "venv",
        runtime.tuned,
        replace(runtime.template, max_context_tokens=12),
        retriever=runtime.retriever(runtime.tuned),
        counter=WordCounter(),
    )
    assert retrieval.passages[0].used
    assert not retrieval.passages[-1].used
    assert "dropped" in format_passages(retrieval.passages, runtime.tuned)


def test_check_model_reports_digest_mismatch_and_missing_server() -> None:
    pin = ModelPin("demo", "demo:4b", "000000000000")
    with pytest.raises(LLMError, match="does not match the lock"):
        check_model(FakeClient(), pin)

    class Down:
        def list(self):
            raise ConnectionError("refused")

    with pytest.raises(LLMError, match="not reachable"):
        check_model(Down(), pin)


def test_preflight_reports_missing_index(runtime: DemoRuntime, tmp_path: Path) -> None:
    assert runtime.preflight() == []
    runtime.tuned = replace(runtime.tuned, index=tmp_path / "empty")
    assert any("missing passages.jsonl" in p for p in runtime.preflight())


def test_ask_cli_prints_json(runtime: DemoRuntime, capsys) -> None:
    assert ask_cli.main(["How do I create a venv?", "--json"], runtime=runtime) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["citations"][0]["n"] == 1
    assert {"passage_id", "title", "score"} <= payload["passages"][0].keys()
    assert "text" not in payload["passages"][0]
    assert payload["prompt_sha256"] == runtime.template.sha256
    assert payload["timings"]["retrieval_ms"] >= 0


def test_baseline_answer_panel_labels_missing_and_stale(runtime: DemoRuntime) -> None:
    assert "No precomputed" in format_baseline_answer(None, runtime.baseline)
    record = {
        "generated_at": "2026-12-08 09:00 UTC",
        "model": "demo:4b",
        "answer": "x",
        "config": {"sha256": "old"},
    }
    assert "stale" in format_baseline_answer(record, runtime.baseline)

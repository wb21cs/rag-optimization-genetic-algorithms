"""Genome-domain enforcement, GA operators and the end-to-end GA run record."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ragopt.dataset import canonical_jsonl_bytes
from ragopt.ga import (
    DEFAULT_SEED,
    DEPTH_VALUES,
    TOP_K_VALUES,
    Genome,
    initial_population,
    next_population,
)
from ragopt.ga_runner import (
    GAError,
    SearchBudget,
    assert_test_unscored,
    run_ga,
    search,
    write_winner_config,
)
from ragopt.index import build_index
from ragopt.pipeline import load_pipeline_config
from ragopt.prompt import PromptTemplate
from ragopt.retrieval import EmbeddingConfig

VOCAB = ("alpha", "beta", "gamma", "delta")
EMBEDDING = EmbeddingConfig(
    model_id="fake/embedding",
    revision="0" * 40,
    max_seq_length=512,
    normalize_embeddings=True,
    query_prefix="",
    omp_num_threads=1,
    batch_size=2,
)


class WordCounter:
    model_id = "test/word"
    revision = "0" * 40

    def count(self, text: str) -> int:
        return len(text.split())


class KeywordEncoder:
    def get_sentence_embedding_dimension(self) -> int:
        return len(VOCAB)

    def encode(self, texts, **_kwargs):
        rows = []
        for text in texts:
            lower = text.lower()
            row = np.asarray([lower.count(word) for word in VOCAB], dtype=np.float32) + 0.01
            rows.append(row / np.linalg.norm(row))
        return np.stack(rows)


TEMPLATE = PromptTemplate(
    prompt_id="test",
    version=1,
    max_context_tokens=2000,
    max_system_tokens=200,
    max_question_tokens=100,
    citation_style="numeric",
    refusal="I don't know.",
    system_template="Refuse: $refusal",
    user_template="$context\n$question",
    sha256="a" * 64,
)


def passage(passage_id: str, section: str, start: int, end: int, text: str) -> dict:
    return {
        "passage_id": passage_id,
        "section_id": section,
        "corpus": "test",
        "doc_path": "doc",
        "title": f"Title {passage_id}",
        "heading_path": [],
        "ordinal": 1,
        "char_start": start,
        "char_end": end,
        "content_hash": "0" * 12,
        "text": text,
    }


PASSAGES = [
    passage("p1", "doc#a", 0, 50, "alpha alpha beta"),
    passage("p2", "doc#a", 50, 100, "alpha beta beta"),
    passage("p3", "doc#b", 100, 150, "gamma gamma delta"),
    passage("p4", "doc#b", 150, 200, "gamma delta delta"),
]

GENERATED_DEV = [
    {
        "id": "gen-1",
        "domain": "test",
        "question": "alpha?",
        "section_id": "doc#a",
        "split": "dev",
        "support_span": [0, 5],
    },
    {
        "id": "gen-2",
        "domain": "test",
        "question": "gamma?",
        "section_id": "doc#b",
        "split": "dev",
        "support_span": [100, 105],
    },
    {
        "id": "gen-3",
        "domain": "test",
        "question": "missing?",
        "section_id": "doc#missing",
        "split": "dev",
        "support_span": [0, 5],
    },
]
GENERATED_TEST = [
    {
        "id": "gen-t1",
        "domain": "test",
        "question": "beta?",
        "section_id": "doc#a",
        "split": "test",
        "support_span": [50, 60],
    },
    {
        "id": "gen-t2",
        "domain": "test",
        "question": "delta?",
        "section_id": "doc#b",
        "split": "test",
        "support_span": [150, 160],
    },
]

HUMAN_DEV = [
    {
        "id": "hum-1",
        "domain": "test",
        "question": "beta?",
        "section_id": "doc#a",
        "split": "dev",
        "support_span": [50, 60],
    },
    {
        "id": "hum-2",
        "domain": "test",
        "question": "delta?",
        "section_id": "doc#b",
        "split": "dev",
        "support_span": [150, 160],
    },
]
HUMAN_TEST = [
    {
        "id": "hum-t1",
        "domain": "test",
        "question": "alpha?",
        "section_id": "doc#a",
        "split": "test",
        "support_span": [0, 5],
    },
    {
        "id": "hum-t2",
        "domain": "test",
        "question": "gamma?",
        "section_id": "doc#b",
        "split": "test",
        "support_span": [100, 105],
    },
]


def write_frozen(path: Path, rows: list[dict]) -> None:
    data = canonical_jsonl_bytes(rows)
    path.write_bytes(data)
    lines = [f"{hashlib.sha256(data).hexdigest()}  {path.name}"]
    for split in ("dev", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        if split_rows:
            split_hash = hashlib.sha256(canonical_jsonl_bytes(split_rows)).hexdigest()
            lines.append(f"{split_hash}  {path.name}#split={split}")
    path.with_suffix(".sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_config(path: Path, index: Path) -> Path:
    path.write_text(
        'name = "baseline"\ntag = "baseline"\n'
        "[chunking]\nchunk_size = 512\noverlap = 0\n"
        f'[retrieval]\nindex = "{index.as_posix()}"\n'
        "top_k = 10\ncandidate_depth = 10\nalpha = 1.0\nrrf_k = 60\n"
        "[generation]\nnum_ctx = 4096\nnum_predict = 256\n"
        "temperature = 0.0\nseed = 42\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def workspace(tmp_path: Path):
    corpus = tmp_path / "passages.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in PASSAGES), encoding="utf-8")
    index = tmp_path / "index"
    build_index(
        passages_path=corpus,
        index_dir=index,
        embedding=EMBEDDING,
        encoder=KeywordEncoder(),
        threads=1,
    )
    generated = tmp_path / "generated.jsonl"
    human = tmp_path / "questions.jsonl"
    write_frozen(generated, GENERATED_DEV + GENERATED_TEST)
    write_frozen(human, HUMAN_DEV + HUMAN_TEST)
    config = write_config(tmp_path / "baseline.toml", index)
    runtime = {
        "git_sha": "test",
        "dirty": False,
        "python": "3.13.0",
        "uv_lock_sha256": None,
        "packages": {},
        "ollama_version": None,
        "hardware": {"machine": "test"},
    }
    return {
        "config": config,
        "generated": generated,
        "human": human,
        "runtime": runtime,
        "tmp_path": tmp_path,
    }


def run(
    workspace,
    when: datetime,
    *,
    out_name: str,
    winner_name: str = "winner.toml",
    ledger: Path | None = None,
    skip_test: bool = True,
):
    return run_ga(
        config_path=workspace["config"],
        generated_path=workspace["generated"],
        human_path=workspace["human"],
        out_dir=workspace["tmp_path"] / out_name,
        winner_path=workspace["tmp_path"] / winner_name,
        ledger_path=ledger,
        budget=SearchBudget("test", population=6, generations=3),
        seed=DEFAULT_SEED,
        skip_test=skip_test,
        encoder=KeywordEncoder(),
        counter=WordCounter(),
        template=TEMPLATE,
        embedding=EMBEDDING,
        batch_size=2,
        threads=1,
        now=when,
        runtime=workspace["runtime"],
    )


@pytest.mark.parametrize(
    ("top_k", "depth", "alpha"),
    [
        (4, 10, 0.5),
        (11, 10, 0.5),
        (5.0, 10, 0.5),
        (7, 30, 0.5),
        (7, 5, 0.5),
        (7, 10.0, 0.5),
        (7, 10, -0.01),
        (7, 10, 1.01),
        (7, 10, float("nan")),
    ],
)
def test_genome_rejects_out_of_domain_values(top_k, depth, alpha) -> None:
    with pytest.raises(ValueError):
        Genome(top_k=top_k, candidate_depth=depth, alpha=alpha)


def test_genome_rounds_alpha_to_four_places_and_has_a_stable_id() -> None:
    genome = Genome(top_k=7, candidate_depth=20, alpha=0.123456)

    assert genome.alpha == 0.1235
    assert genome.canonical() == {"top_k": 7, "candidate_depth": 20, "alpha": 0.1235}
    assert len(genome.genome_id()) == 12


def test_baseline_and_operators_stay_in_the_adr_domains() -> None:
    rng = random.Random(1)
    baseline = Genome.baseline()
    assert baseline.canonical() == {"top_k": 10, "candidate_depth": 100, "alpha": 1.0}

    population = [baseline]
    for _ in range(100):
        child = Genome.random(rng)
        mutated = child
        if len(population) > 1:
            mutated = next_population(
                population,
                {genome.genome_id(): rng.random() for genome in population},
                6,
                rng,
            )[0]
        assert child.top_k in TOP_K_VALUES
        assert child.candidate_depth in DEPTH_VALUES
        assert 0.0 <= child.alpha <= 1.0
        assert mutated.top_k in TOP_K_VALUES
        assert mutated.candidate_depth in DEPTH_VALUES
        assert 0.0 <= mutated.alpha <= 1.0
        population.append(child)


def test_initial_population_seeds_the_baseline_and_dedups() -> None:
    population = initial_population(Genome.baseline(), 30, random.Random(DEFAULT_SEED))

    assert len(population) == 30
    assert population[0] == Genome.baseline()
    assert len({genome.genome_id() for genome in population}) == 30


def test_next_population_keeps_elites_and_dedups() -> None:
    rng = random.Random(DEFAULT_SEED)
    population = initial_population(Genome.baseline(), 8, rng)
    fitness = {genome.genome_id(): float(index) for index, genome in enumerate(population)}
    next_generation = next_population(population, fitness, 8, rng, elitism=2)

    assert len(next_generation) == 8
    assert len({genome.genome_id() for genome in next_generation}) == 8
    assert set(genome.genome_id() for genome in next_generation[:2]) == {
        genome.genome_id()
        for genome in sorted(
            population, key=lambda genome: (-fitness[genome.genome_id()], genome.genome_id())
        )[:2]
    }


def _fake_evaluate(genome: Genome):
    fitness = genome.top_k / 10.0 + genome.candidate_depth / 100.0 + genome.alpha
    return SimpleNamespace(
        summary={"fitness": fitness},
        retrieval_sha256=f"{genome.genome_id()}:{fitness:.6f}",
    )


def test_search_is_reproducible_and_evaluates_each_genome_once() -> None:
    budget = SearchBudget("test", population=6, generations=3)
    first = search(
        baseline=Genome.baseline(),
        budget=budget,
        seed=DEFAULT_SEED,
        evaluate=_fake_evaluate,
    )
    second = search(
        baseline=Genome.baseline(),
        budget=budget,
        seed=DEFAULT_SEED,
        evaluate=_fake_evaluate,
    )

    assert [genome.genome_id() for genome in first.final_population] == [
        genome.genome_id() for genome in second.final_population
    ]
    assert list(first.results) == list(second.results)
    assert [
        {key: value for key, value in asdict(stats).items() if key != "wall_seconds"}
        for stats in first.curve
    ] == [
        {key: value for key, value in asdict(stats).items() if key != "wall_seconds"}
        for stats in second.curve
    ]
    assert len(first.results) == len(set(first.results))
    assert len(first.results) <= budget.max_evaluations


def test_winner_config_is_a_loadable_pipeline_config(workspace) -> None:
    baseline = load_pipeline_config(workspace["config"])
    path = workspace["tmp_path"] / "winner.toml"
    genome = Genome(top_k=7, candidate_depth=20, alpha=0.1234)

    write_winner_config(path, genome=genome, baseline=baseline, run_id="test-run")
    loaded = load_pipeline_config(path)

    assert loaded.name == "winner"
    assert loaded.tag == "winner"
    assert loaded.genome() == genome.canonical()
    assert loaded.chunk_size == 512
    assert loaded.index == baseline.index
    assert loaded.num_ctx == 4096
    assert loaded.sampler_top_k == 40


def test_test_ledger_refuses_a_second_look(tmp_path: Path) -> None:
    ledger = tmp_path / "test-runs.jsonl"
    ledger.write_text(
        json.dumps(
            {
                "human_test_sha256": "human",
                "generated_test_sha256": "generated",
                "winner_id": "winner",
                "run_id": "run",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(GAError, match="refusing a second look"):
        assert_test_unscored(ledger, "human", "generated")
    assert_test_unscored(ledger, "other-human", "generated")


def test_run_ga_writes_artifacts_and_is_reproducible(workspace) -> None:
    when = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
    first = run(workspace, when, out_name="runs-1", winner_name="winner-1.toml")
    second = run(
        workspace,
        when.replace(microsecond=1),
        out_name="runs-2",
        winner_name="winner-2.toml",
    )

    for name in (
        "manifest.json",
        "genomes.jsonl",
        "learning-curve.json",
        "learning-curve.svg",
    ):
        assert (first.run_dir / name).exists()
    manifest = json.loads((first.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_kind"] == "ga"
    assert manifest["search"]["budget"] == "test"
    assert manifest["search"]["genome_domains"]["top_k"] == list(TOP_K_VALUES)
    assert manifest["search"]["genome_domains"]["candidate_depth"] == list(DEPTH_VALUES)
    assert manifest["k_genomes_evaluated"] <= manifest["max_evaluations"]
    assert manifest["winner"] is not None
    assert manifest["test"]["scored"] is False
    assert manifest["winner_config"]
    winner_config = load_pipeline_config(Path(manifest["winner_config"]))
    assert winner_config.genome() == manifest["winner"]["genome"]

    first_rows = [
        json.loads(line)
        for line in (first.run_dir / "genomes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    second_rows = [
        json.loads(line)
        for line in (second.run_dir / "genomes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["genome_id"] for row in first_rows] == [row["genome_id"] for row in second_rows]
    assert [(row["genome_id"], row["retrieval_sha256"]["generated_dev"]) for row in first_rows] == [
        (row["genome_id"], row["retrieval_sha256"]["generated_dev"]) for row in second_rows
    ]
    first_curve = json.loads((first.run_dir / "learning-curve.json").read_text())
    second_curve = json.loads((second.run_dir / "learning-curve.json").read_text())
    curve_fields = (
        "generation",
        "best_fitness",
        "mean_fitness",
        "best_genome_id",
        "n_evaluated",
        "n_new",
    )
    assert [{key: row[key] for key in curve_fields} for row in first_curve] == [
        {key: row[key] for key in curve_fields} for row in second_curve
    ]


def test_run_ga_scores_the_winner_once_and_refuses_a_second_look(workspace) -> None:
    when = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
    ledger = workspace["tmp_path"] / "test-runs.jsonl"
    first = run(
        workspace,
        when,
        out_name="runs-test",
        winner_name="winner-test.toml",
        ledger=ledger,
        skip_test=False,
    )
    manifest = json.loads((first.run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["test"]["scored"] is True
    assert manifest["test"]["ledger"] == str(ledger)
    assert manifest["winner"]["human_test"] is not None
    assert manifest["winner"]["generated_test"] is not None
    assert manifest["questions"]["human_test"]["split_sha256"]
    assert manifest["winner"]["retrieval_sha256"]["human_test"]

    lines = ledger.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["protocol_version"] == 1
    assert entry["winner_id"] == manifest["winner"]["genome_id"]
    assert entry["run_id"] == manifest["run_id"]
    assert entry["human_test_sha256"] == manifest["questions"]["human_test"]["split_sha256"]
    assert entry["generated_test_sha256"] == manifest["questions"]["generated_test"]["split_sha256"]

    with pytest.raises(GAError, match="refusing a second look"):
        run(
            workspace,
            when.replace(microsecond=1),
            out_name="runs-test-2",
            winner_name="winner-test-2.toml",
            ledger=ledger,
            skip_test=False,
        )
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 1

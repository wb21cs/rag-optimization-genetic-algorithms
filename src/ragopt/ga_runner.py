"""Run the ADR 0002 genetic search and write the ADR 0001 run record.

Genomes are constructed only through :class:`ragopt.ga.Genome`, which enforces
the ADR 0002 domains. This module adds the search loop, the finalist gate, the
one-shot test ledger and the run artifacts.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from ragopt.dataset import file_sha256, verify_frozen_split, write_json
from ragopt.evaluation import (
    BASELINE_CONFIG,
    EVAL_CONFIG,
    GENERATED_PATH,
    HUMAN_PATH,
    RUNS_DIR,
    GenomeResult,
    PreparedSplit,
    evaluate_genome,
    index_section,
    load_eval_config,
    model_pins,
    prepare_split,
    runtime_info,
    with_intervals,
)
from ragopt.ga import (
    ALPHA_DECIMALS,
    ALPHA_MAX,
    ALPHA_MIN,
    ALPHA_SIGMA,
    CROSSOVER_RATE,
    DEFAULT_SEED,
    DEPTH_VALUES,
    ELITISM,
    MUTATION_RATE,
    TOP_K_VALUES,
    TOURNAMENT_K,
    Genome,
    initial_population,
    next_population,
)
from ragopt.index import LoadedIndex, load_index
from ragopt.pipeline import PipelineConfig, load_pipeline_config
from ragopt.prompt import PromptTemplate, load_prompt_template
from ragopt.retrieval import (
    BM25Retriever,
    DenseRetriever,
    EmbeddingConfig,
    Encoder,
    PassageRecord,
    load_embedding_config,
    load_encoder,
)
from ragopt.scoring import GoldIndex
from ragopt.tokenizer import QwenTokenCounter, TokenCounter

WINNER_CONFIG = Path("config/pipeline/winner.toml")


def _log(message: str) -> None:
    """Print one UTC-stamped progress line so long runs never look stalled."""
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"{stamp} {message}", flush=True)


class GAError(ValueError):
    """The GA inputs, constraints or test ledger are not usable."""


@dataclass(frozen=True, slots=True)
class SearchBudget:
    """One pre-registered ADR 0002 budget."""

    name: str
    population: int
    generations: int

    def __post_init__(self) -> None:
        if self.population < 1:
            raise ValueError(f"population must be at least 1, got {self.population}")
        if self.generations < 1:
            raise ValueError(f"generations must be at least 1, got {self.generations}")

    @property
    def max_evaluations(self) -> int:
        return self.population * self.generations


DEFAULT_BUDGET = SearchBudget("default", population=30, generations=15)
EXTENDED_BUDGET = SearchBudget("extended", population=40, generations=20)
SMOKE_BUDGET = SearchBudget("smoke", population=6, generations=2)
BUDGETS = {budget.name: budget for budget in (DEFAULT_BUDGET, EXTENDED_BUDGET)}


@dataclass(frozen=True, slots=True)
class GenerationStats:
    generation: int
    best_fitness: float
    mean_fitness: float
    best_genome_id: str
    n_evaluated: int
    n_new: int
    wall_seconds: float


@dataclass(frozen=True, slots=True)
class SearchResult:
    genomes: dict[str, Genome]
    results: dict[str, GenomeResult]
    first_generation: dict[str, int]
    curve: tuple[GenerationStats, ...]
    final_population: tuple[Genome, ...]


@dataclass(frozen=True, slots=True)
class Finalist:
    genome: Genome
    generated: GenomeResult
    human: GenomeResult
    generation: int


@dataclass(frozen=True, slots=True)
class GARun:
    run_dir: Path
    run_id: str
    winner_id: str | None
    constraint_failure: bool


def search(
    *,
    baseline: Genome,
    budget: SearchBudget,
    seed: int,
    evaluate: Callable[[Genome], GenomeResult],
    elitism: int = ELITISM,
    tournament_k: int = TOURNAMENT_K,
    crossover_rate: float = CROSSOVER_RATE,
    mutation_rate: float = MUTATION_RATE,
    progress: Callable[[str], None] | None = None,
) -> SearchResult:
    """Run the genetic search over an injected genome evaluator.

    The evaluator is injected so the loop can be tested without an index or an
    embedding model. The real runner passes a closure over ``evaluate_genome``.
    """
    if elitism < 0 or elitism >= budget.population:
        raise GAError(
            f"elitism must be in [0, population), got {elitism} for population {budget.population}"
        )
    if tournament_k < 1:
        raise GAError(f"tournament k must be at least 1, got {tournament_k}")
    for name, rate in (("crossover", crossover_rate), ("mutation", mutation_rate)):
        if not 0.0 <= rate <= 1.0:
            raise GAError(f"{name} rate must be in [0, 1], got {rate}")

    rng = random.Random(seed)
    population = initial_population(baseline, budget.population, rng)
    genomes = {genome.genome_id(): genome for genome in population}
    results: dict[str, GenomeResult] = {}
    first_generation: dict[str, int] = {}
    curve: list[GenerationStats] = []

    for generation in range(budget.generations):
        started = time.perf_counter()
        new_count = 0
        pending = [genome for genome in population if genome.genome_id() not in results]
        if progress is not None:
            progress(
                f"generation {generation + 1}/{budget.generations}: "
                f"evaluating {len(pending)} new genomes"
            )
        for genome in pending:
            genome_id = genome.genome_id()
            results[genome_id] = evaluate(genome)
            first_generation[genome_id] = generation
            new_count += 1
            if progress is not None and (new_count % 10 == 0 or new_count == len(pending)):
                progress(
                    f"generation {generation + 1}/{budget.generations}: "
                    f"{new_count}/{len(pending)} new genomes evaluated"
                )

        ordered = sorted(
            population,
            key=lambda genome: (
                -float(results[genome.genome_id()].summary["fitness"]),
                genome.genome_id(),
            ),
        )
        best = ordered[0]
        mean_fitness = sum(
            float(results[genome.genome_id()].summary["fitness"]) for genome in population
        ) / len(population)
        stats = GenerationStats(
            generation=generation,
            best_fitness=float(results[best.genome_id()].summary["fitness"]),
            mean_fitness=round(mean_fitness, 6),
            best_genome_id=best.genome_id(),
            n_evaluated=len(results),
            n_new=new_count,
            wall_seconds=round(time.perf_counter() - started, 3),
        )
        curve.append(stats)
        if progress is not None:
            progress(
                f"generation {generation + 1}/{budget.generations}: "
                f"best={stats.best_fitness:.6f} mean={stats.mean_fitness:.6f} "
                f"evaluated={stats.n_evaluated} new={stats.n_new} "
                f"wall={stats.wall_seconds:.1f}s"
            )

        if generation == budget.generations - 1:
            break
        population = next_population(
            population,
            {genome_id: float(result.summary["fitness"]) for genome_id, result in results.items()},
            budget.population,
            rng,
            elitism=elitism,
            tournament_k=tournament_k,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
        )
        genomes.update({genome.genome_id(): genome for genome in population})

    return SearchResult(
        genomes=genomes,
        results=results,
        first_generation=first_generation,
        curve=tuple(curve),
        final_population=tuple(population),
    )


def assert_test_unscored(
    ledger_path: Path, human_test_sha256: str, generated_test_sha256: str
) -> None:
    """Refuse to look at test twice, before any test question is scored."""
    if not ledger_path.exists():
        return
    for line_number, line in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as error:
            raise GAError(f"{ledger_path}: invalid JSON on line {line_number}") from error
        if (
            entry.get("human_test_sha256") == human_test_sha256
            and entry.get("generated_test_sha256") == generated_test_sha256
        ):
            raise GAError(
                "test splits already scored for these hashes; refusing a second look "
                f"(winner {entry.get('winner_id')}, run {entry.get('run_id')})"
            )


def write_winner_config(
    path: Path,
    *,
    genome: Genome,
    baseline: PipelineConfig,
    run_id: str,
) -> None:
    """Write a complete, loadable pipeline config for the demo."""
    text = f"""# Generated by ragopt-ga from run {run_id}; genome {genome.genome_id()}.
name = "winner"
tag = "winner"

[chunking]
chunk_size = {baseline.chunk_size}
overlap = {baseline.overlap}

[retrieval]
index = "{baseline.index.as_posix()}"
top_k = {genome.top_k}
candidate_depth = {genome.candidate_depth}
alpha = {genome.alpha:.{ALPHA_DECIMALS}f}
rrf_k = {baseline.rrf_k}

[generation]
num_ctx = {baseline.num_ctx}
num_predict = {baseline.num_predict}
temperature = {baseline.temperature!r}
seed = {baseline.seed}
top_k = {baseline.sampler_top_k}
top_p = {baseline.top_p!r}
min_p = {baseline.min_p!r}
repeat_penalty = {baseline.repeat_penalty!r}
num_parallel = {baseline.num_parallel}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run_ga(
    *,
    config_path: Path = BASELINE_CONFIG,
    generated_path: Path = GENERATED_PATH,
    human_path: Path = HUMAN_PATH,
    out_dir: Path = RUNS_DIR / "ga",
    winner_path: Path = WINNER_CONFIG,
    ledger_path: Path | None = None,
    budget: SearchBudget = DEFAULT_BUDGET,
    seed: int = DEFAULT_SEED,
    limit: int = 0,
    smoke: bool = False,
    skip_test: bool = False,
    encoder: Encoder | None = None,
    counter: TokenCounter | None = None,
    template: PromptTemplate | None = None,
    embedding: EmbeddingConfig | None = None,
    batch_size: int | None = None,
    threads: int | None = None,
    now: datetime | None = None,
    runtime: dict[str, Any] | None = None,
) -> GARun:
    """Run the GA and write the run record, winner config and test ledger."""
    if limit < 0:
        raise GAError(f"limit must be non-negative, got {limit}")
    smoke = smoke or limit > 0
    started_at = now or datetime.now(UTC)

    config = load_pipeline_config(config_path)
    embedding = embedding or load_embedding_config()
    template = template or load_prompt_template()
    counter = counter or QwenTokenCounter.from_config()
    batch_size = embedding.batch_size if batch_size is None else batch_size
    threads = embedding.omp_num_threads if threads is None else threads
    run_runtime = runtime_info(threads, runtime)
    eval_config = load_eval_config()
    fitness_config = eval_config["fitness"]
    ndcg_k = int(fitness_config["ndcg_k"])
    lambda_ = float(fitness_config["lambda"])
    guard_config = eval_config["guards"]
    recall_k = int(guard_config["recall_k"])
    tolerance = float(guard_config["baseline_tolerance_pp"]) / 100.0
    finalist_count = int(eval_config["finalists"]["count"])
    bootstrap_config = eval_config["bootstrap"]
    guard_key = f"recall@{recall_k}"

    _log(f"loading index {config.index}")
    index: LoadedIndex = load_index(config.index)
    _log(
        f"index ready: {len(index.passages)} passages, "
        f"key={index.index_key[:12]}, vectors={index.vectors.shape}"
    )
    passages_by_id: dict[str, PassageRecord] = {
        passage.passage_id: passage for passage in index.passages
    }
    gold_index = GoldIndex(index.passages)
    dense = DenseRetriever(index.passages, index.vectors)
    _log("building BM25 index")
    bm25 = BM25Retriever(index.passages)
    _log("BM25 index ready")
    encoder = encoder or load_encoder(embedding)

    def prepare(name: str, path: Path, split: str, limit_questions: int) -> PreparedSplit:
        return prepare_split(
            name=name,
            path=path,
            split=split,
            gold_index=gold_index,
            dense=dense,
            bm25=bm25,
            encoder=encoder,
            query_prefix=embedding.query_prefix,
            normalize_embeddings=embedding.normalize_embeddings,
            batch_size=batch_size,
            limit=limit_questions,
            progress=_log,
        )

    generated_dev = prepare("generated_dev", generated_path, "dev", limit)
    human_dev = prepare("human_dev", human_path, "dev", limit)

    # Check the one-shot test ledger before doing search work, but do not
    # encode the test questions until a winner exists.
    if not smoke and not skip_test:
        generated_test_frozen = verify_frozen_split(generated_path, "test")
        human_test_frozen = verify_frozen_split(human_path, "test")
        ledger_path = ledger_path or Path(eval_config["test"]["ledger"])
        assert_test_unscored(
            ledger_path,
            human_test_frozen.split_sha256,
            generated_test_frozen.split_sha256,
        )

    cache: dict[str, GenomeResult] = {}

    def evaluate_on(split: PreparedSplit) -> Callable[[Genome], GenomeResult]:
        def evaluate(genome: Genome) -> GenomeResult:
            return evaluate_genome(
                genome.canonical(),
                split,
                passages_by_id=passages_by_id,
                template=template,
                counter=counter,
                index_key=index.index_key,
                rrf_k=config.rrf_k,
                ndcg_k=ndcg_k,
                lambda_=lambda_,
                cache=cache,
            )

        return evaluate

    baseline = Genome.baseline()
    _log("scoring baseline on generated dev and human dev")
    baseline_generated = evaluate_on(generated_dev)(baseline)
    baseline_human = evaluate_on(human_dev)(baseline)
    baseline_recall = float(baseline_generated.summary[guard_key])
    threshold = baseline_recall - tolerance
    _log(
        f"baseline: generated fitness={baseline_generated.summary['fitness']:.6f} "
        f"{guard_key}={baseline_recall:.6f}; human fitness={baseline_human.summary['fitness']:.6f}"
    )

    _log(
        f"search start: {budget.name} {budget.population}x{budget.generations} "
        f"(max {budget.max_evaluations} evaluations), seed={seed}"
    )
    result = search(
        baseline=baseline,
        budget=budget,
        seed=seed,
        evaluate=evaluate_on(generated_dev),
        progress=_log,
    )
    _log(f"search finished: {len(result.results)} genomes evaluated")

    passers = [
        genome_id
        for genome_id, genome_result in result.results.items()
        if float(genome_result.summary[guard_key]) >= threshold
    ]
    passers.sort(
        key=lambda genome_id: (
            -float(result.results[genome_id].summary["fitness"]),
            genome_id,
        )
    )
    _log(
        f"guard: {len(passers)}/{len(result.results)} genomes pass "
        f"{guard_key} >= {threshold:.6f}; re-scoring {min(len(passers), finalist_count)} finalists "
        "on human dev"
    )
    finalists: list[Finalist] = []
    for genome_id in passers[:finalist_count]:
        genome = result.genomes[genome_id]
        finalists.append(
            Finalist(
                genome=genome,
                generated=result.results[genome_id],
                human=evaluate_on(human_dev)(genome),
                generation=result.first_generation[genome_id],
            )
        )

    ordered_finalists = sorted(
        finalists,
        key=lambda finalist: (
            -float(finalist.human.summary["fitness"]),
            -float(finalist.generated.summary["fitness"]),
            finalist.genome.genome_id(),
        ),
    )
    winner = ordered_finalists[0] if ordered_finalists else None
    if winner is None:
        _log("constraint failure: no finalist passed the guard")
    else:
        _log(f"winner selected: {winner.genome.genome_id()}")

    test_splits: dict[str, PreparedSplit] = {}
    winner_human_test: GenomeResult | None = None
    winner_generated_test: GenomeResult | None = None
    if winner is not None and not smoke and not skip_test:
        _log("preparing and scoring the one-shot test splits")
        generated_test = prepare("generated_test", generated_path, "test", 0)
        human_test = prepare("human_test", human_path, "test", 0)
        test_splits = {"generated_test": generated_test, "human_test": human_test}
        winner_generated_test = evaluate_on(generated_test)(winner.genome)
        winner_human_test = evaluate_on(human_test)(winner.genome)
        _log("test scoring complete")

    def summary(genome_result: GenomeResult) -> dict[str, Any]:
        return with_intervals(
            genome_result,
            resamples=int(bootstrap_config["resamples"]),
            seed=int(bootstrap_config["seed"]),
            confidence=float(bootstrap_config["confidence"]),
        )

    def guard_row(genome_result: GenomeResult) -> dict[str, Any]:
        return {
            "metric": guard_key,
            "value": genome_result.summary[guard_key],
            "threshold": round(threshold, 6),
            "pass": float(genome_result.summary[guard_key]) >= threshold,
        }

    baseline_generated_summary = summary(baseline_generated)
    baseline_human_summary = summary(baseline_human)
    finalist_summaries = {
        finalist.genome.genome_id(): {
            "generated_dev": summary(finalist.generated),
            "human_dev": summary(finalist.human),
        }
        for finalist in finalists
    }
    winner_generated_summary = summary(winner.generated) if winner else None
    winner_human_summary = summary(winner.human) if winner else None
    winner_human_test_summary = summary(winner_human_test) if winner_human_test else None
    winner_generated_test_summary = (
        summary(winner_generated_test) if winner_generated_test else None
    )

    prepared_splits = {
        "generated_dev": generated_dev,
        "human_dev": human_dev,
        **test_splits,
    }
    baseline_retrieval = {
        "generated_dev": baseline_generated.retrieval_sha256,
        "human_dev": baseline_human.retrieval_sha256,
    }
    winner_retrieval = None
    if winner is not None:
        winner_retrieval = {
            "generated_dev": winner.generated.retrieval_sha256,
            "human_dev": winner.human.retrieval_sha256,
        }
        if winner_generated_test is not None and winner_human_test is not None:
            winner_retrieval["generated_test"] = winner_generated_test.retrieval_sha256
            winner_retrieval["human_test"] = winner_human_test.retrieval_sha256

    created_at = started_at
    finished_at = datetime.now(UTC) if now is None else now
    run_id = created_at.astimezone(UTC).strftime("%Y-%m-%dT%H-%M-%S-%fZ")
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    test_scored = winner_human_test is not None and winner_generated_test is not None
    winner_id = winner.genome.genome_id() if winner else None
    winner_config_path = winner_path if winner is not None and not smoke else None

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "created_at": created_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "wall_seconds": round((finished_at - created_at).total_seconds(), 3),
        "run_kind": "ga",
        "smoke": smoke,
        "protocol_version": int(eval_config["protocol_version"]),
        "eval_config_sha256": file_sha256(EVAL_CONFIG),
        "fitness": {"ndcg_k": ndcg_k, "lambda": lambda_},
        **run_runtime,
        "model_pins": model_pins(),
        "sampler": {
            "used_in_fitness": False,
            "temperature": config.temperature,
            "seed": config.seed,
            "num_ctx": config.num_ctx,
            "num_predict": config.num_predict,
            "top_k": config.sampler_top_k,
            "top_p": config.top_p,
            "min_p": config.min_p,
            "repeat_penalty": config.repeat_penalty,
            "num_parallel": config.num_parallel,
        },
        "embedding": dict(index.manifest.get("embedding", {})),
        "index": index_section(index, config),
        "corpus": dict(index.manifest.get("corpus", {})),
        "questions": {
            name: {
                "path": str(split.path),
                "split": split.split,
                "n": split.n,
                "n_total": split.n_total,
                "n_unscorable": split.n_unscorable,
                "file_sha256": split.file_sha256,
                "split_sha256": split.split_sha256,
            }
            for name, split in prepared_splits.items()
        },
        "prompt": {
            "prompt_id": template.prompt_id,
            "version": template.version,
            "prompt_sha256": template.sha256,
            "max_context_tokens": template.max_context_tokens,
        },
        "tokenizer": {
            "model_id": counter.model_id,
            "revision": counter.revision,
        },
        "metrics": {
            "baseline_generated_dev": baseline_generated_summary,
            "baseline_human_dev": baseline_human_summary,
        },
        "n": {name: split.n for name, split in prepared_splits.items()},
        "k_genomes_evaluated": len(result.results),
        "max_evaluations": budget.max_evaluations,
        "bootstrap": {
            "method": bootstrap_config["method"],
            "confidence": bootstrap_config["confidence"],
            "resamples": bootstrap_config["resamples"],
            "seed": bootstrap_config["seed"],
        },
        "guards": {
            "generated_dev": {
                "status": "applied",
                "metric": guard_key,
                "baseline": baseline_recall,
                "tolerance_pp": float(guard_config["baseline_tolerance_pp"]),
                "threshold": round(threshold, 6),
                "finalists": len(finalists),
                "constraint_failure": winner is None,
            }
        },
        "retrieval_sha256": {
            "baseline": baseline_retrieval,
            "winner": winner_retrieval,
        },
        "search": {
            "budget": budget.name,
            "population": budget.population,
            "generations": budget.generations,
            "max_evaluations": budget.max_evaluations,
            "seed": seed,
            "operators": {
                "tournament_k": TOURNAMENT_K,
                "crossover_rate": CROSSOVER_RATE,
                "mutation_rate": MUTATION_RATE,
                "alpha_sigma": ALPHA_SIGMA,
                "elitism": ELITISM,
            },
            "genome_domains": {
                "top_k": list(TOP_K_VALUES),
                "candidate_depth": list(DEPTH_VALUES),
                "alpha": [ALPHA_MIN, ALPHA_MAX],
                "alpha_decimals": ALPHA_DECIMALS,
            },
            "fixed": {
                "chunk_size": config.chunk_size,
                "overlap": config.overlap,
                "rrf_k": config.rrf_k,
                "index": str(config.index),
                "prompt_id": template.prompt_id,
                "sampler": str(config_path),
            },
        },
        "baseline": {
            "genome": baseline.canonical(),
            "config": str(config_path),
            "config_sha256": config.sha256,
            "generated_dev": baseline_generated_summary,
            "human_dev": baseline_human_summary,
            "guard": guard_row(baseline_generated),
            "retrieval_sha256": baseline_retrieval,
        },
        "finalists": [
            {
                "rank": rank,
                "genome_id": finalist.genome.genome_id(),
                "generation": finalist.generation,
                "genome": finalist.genome.canonical(),
                "generated_dev": finalist_summaries[finalist.genome.genome_id()]["generated_dev"],
                "human_dev": finalist_summaries[finalist.genome.genome_id()]["human_dev"],
                "guard": guard_row(finalist.generated),
                "retrieval_sha256": {
                    "generated_dev": finalist.generated.retrieval_sha256,
                    "human_dev": finalist.human.retrieval_sha256,
                },
            }
            for rank, finalist in enumerate(finalists, 1)
        ],
        "winner": None
        if winner is None
        else {
            "genome_id": winner_id,
            "generation": winner.generation,
            "genome": winner.genome.canonical(),
            "generated_dev": winner_generated_summary,
            "human_dev": winner_human_summary,
            "human_test": winner_human_test_summary,
            "generated_test": winner_generated_test_summary,
            "guard": guard_row(winner.generated),
            "selection": "highest human-dev fitness; ties on generated-dev fitness then genome_id",
            "retrieval_sha256": winner_retrieval,
        },
        "constraint_failure": winner is None,
        "test": {
            "scored": test_scored,
            "ledger": str(ledger_path) if ledger_path is not None else None,
            "reason": None
            if test_scored
            else (
                "smoke run; test splits are not scored"
                if smoke
                else "test scoring skipped"
                if skip_test
                else "no winner"
            ),
        },
        "genomes_file": "genomes.jsonl",
        "learning_curve_file": "learning-curve.json",
        "learning_curve_plot": "learning-curve.svg",
        "winner_config": str(winner_config_path) if winner_config_path is not None else None,
    }

    genome_rows: list[dict[str, Any]] = []
    finalist_by_id = {finalist.genome.genome_id(): finalist for finalist in finalists}
    for genome_id, genome_result in result.results.items():
        genome = result.genomes[genome_id]
        row: dict[str, Any] = {
            "genome_id": genome_id,
            "generation": result.first_generation[genome_id],
            "config": {
                "genome": genome.canonical(),
                "chunking": {"chunk_size": config.chunk_size, "overlap": config.overlap},
                "retrieval": {
                    "index": str(config.index),
                    "top_k": genome.top_k,
                    "candidate_depth": genome.candidate_depth,
                    "alpha": genome.alpha,
                    "rrf_k": config.rrf_k,
                },
                "pipeline_config": {"path": str(config_path), "sha256": config.sha256},
            },
            "generated_dev": dict(genome_result.summary),
            "guard": {"generated_dev": guard_row(genome_result)},
            "retrieval_sha256": {"generated_dev": genome_result.retrieval_sha256},
            "timing": {"generated_dev": _timing(genome_result, generated_dev)},
            "tokens_per_second": None,
            "answer_output_sha256": None,
        }
        finalist = finalist_by_id.get(genome_id)
        if finalist is not None:
            row["human_dev"] = dict(finalist.human.summary)
            row["retrieval_sha256"]["human_dev"] = finalist.human.retrieval_sha256
            row["timing"]["human_dev"] = _timing(finalist.human, human_dev)
        if (
            winner_id == genome_id
            and winner_human_test is not None
            and winner_generated_test is not None
        ):
            row["human_test"] = dict(winner_human_test.summary)
            row["generated_test"] = dict(winner_generated_test.summary)
            row["retrieval_sha256"]["human_test"] = winner_human_test.retrieval_sha256
            row["retrieval_sha256"]["generated_test"] = winner_generated_test.retrieval_sha256
            row["timing"]["human_test"] = _timing(winner_human_test, test_splits["human_test"])
            row["timing"]["generated_test"] = _timing(
                winner_generated_test, test_splits["generated_test"]
            )
        genome_rows.append(row)

    genome_rows.sort(key=lambda row: (row["generation"], row["genome_id"]))
    learning_curve = [asdict(stats) for stats in result.curve]

    if winner_config_path is not None and winner is not None:
        write_winner_config(
            winner_config_path,
            genome=winner.genome,
            baseline=config,
            run_id=run_id,
        )

    _log(f"writing artifacts to {run_dir}")
    write_json(run_dir / "manifest.json", manifest)
    _write_jsonl(run_dir / "genomes.jsonl", genome_rows)
    write_json(run_dir / "learning-curve.json", learning_curve)
    (run_dir / "learning-curve.svg").write_text(
        _learning_curve_svg(learning_curve), encoding="utf-8"
    )

    if test_scored:
        assert ledger_path is not None
        _append_test_ledger(
            ledger_path,
            protocol_version=int(eval_config["protocol_version"]),
            human_test_sha256=test_splits["human_test"].split_sha256,
            generated_test_sha256=test_splits["generated_test"].split_sha256,
            winner_id=winner_id,
            git_sha=str(run_runtime["git_sha"]),
            timestamp=finished_at.isoformat(),
            run_id=run_id,
        )

    _log(
        f"run {run_id}: baseline generated={baseline_generated_summary['fitness']:.6f} "
        f"human={baseline_human_summary['fitness']:.6f}"
    )
    if winner is None:
        _log(
            f"constraint failure: no genome passed {guard_key} >= "
            f"{baseline_recall:.6f} - {tolerance * 100:.1f} pp"
        )
    else:
        _log(
            f"run {run_id}: winner={winner_id} "
            f"generated={winner_generated_summary['fitness']:.6f} "
            f"human={winner_human_summary['fitness']:.6f}"
        )
        if test_scored:
            _log("test splits scored once; see the manifest and the test ledger")
    _log(f"artifacts: {run_dir}")

    return GARun(
        run_dir=run_dir,
        run_id=run_id,
        winner_id=winner_id,
        constraint_failure=winner is None,
    )


def _timing(result: GenomeResult, split: PreparedSplit) -> dict[str, float]:
    return {
        "retrieval_ms": round(result.elapsed_ms, 3),
        "retrieval_ms_per_question": round(result.elapsed_ms / max(split.n, 1), 3),
    }


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _append_test_ledger(
    path: Path,
    *,
    protocol_version: int,
    human_test_sha256: str,
    generated_test_sha256: str,
    winner_id: str | None,
    git_sha: str,
    timestamp: str,
    run_id: str,
) -> None:
    entry = {
        "protocol_version": protocol_version,
        "human_test_sha256": human_test_sha256,
        "generated_test_sha256": generated_test_sha256,
        "winner_id": winner_id,
        "git_sha": git_sha,
        "timestamp": timestamp,
        "run_id": run_id,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def _learning_curve_svg(curve: Sequence[Mapping[str, Any]]) -> str:
    width, height = 720, 420
    left, right, top, bottom = 70, 30, 50, 60
    plot_width = width - left - right
    plot_height = height - top - bottom
    values = [float(value) for row in curve for value in (row["best_fitness"], row["mean_fitness"])]
    if not values:
        values = [0.0, 1.0]
    low, high = min(values), max(values)
    if math.isclose(low, high):
        low -= 0.01
        high += 0.01
    span = high - low
    count = max(len(curve), 2)

    def x(index: int) -> float:
        return left + plot_width * index / (count - 1)

    def y(value: float) -> float:
        return top + plot_height * (1.0 - (value - low) / span)

    def points(key: str) -> str:
        return " ".join(
            f"{x(index):.2f},{y(float(row[key])):.2f}" for index, row in enumerate(curve)
        )

    tick_step = max(1, len(curve) // 8)
    x_ticks = "".join(
        f'<text x="{x(index):.2f}" y="{height - bottom + 22}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="11">{row["generation"]}</text>'
        for index, row in enumerate(curve)
        if index % tick_step == 0 or index == len(curve) - 1
    )
    y_ticks = "".join(
        f'<text x="{left - 10}" y="{y(value) + 4:.2f}" text-anchor="end" '
        f'font-family="sans-serif" font-size="11">{value:.4f}</text>'
        f'<line x1="{left}" y1="{y(value):.2f}" x2="{width - right}" y2="{y(value):.2f}" '
        f'stroke="#e5e7eb" stroke-width="1"/>'
        for value in (low + span * index / 4 for index in range(5))
    )
    best = points("best_fitness")
    mean = points("mean_fitness")
    title = escape("GA learning curve")
    legend_x = width - right - 170
    legend_text_x = width - right - 132
    svg = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
        f'  <text x="{width / 2:.1f}" y="26" text-anchor="middle" '
        f'font-family="sans-serif" font-size="17" fill="#111827">{title}</text>',
        f'  <line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" '
        'stroke="#374151" stroke-width="1.5"/>',
        f'  <line x1="{left}" y1="{height - bottom}" x2="{width - right}" '
        f'y2="{height - bottom}" stroke="#374151" stroke-width="1.5"/>',
        f"  {y_ticks}",
        f"  {x_ticks}",
        f'  <polyline points="{best}" fill="none" stroke="#2563eb" stroke-width="2.5"/>',
        f'  <polyline points="{mean}" fill="none" stroke="#f59e0b" stroke-width="2.5"/>',
        f'  <line x1="{legend_x}" y1="{top + 8}" x2="{legend_x + 30}" y2="{top + 8}" '
        'stroke="#2563eb" stroke-width="2.5"/>',
        f'  <text x="{legend_text_x}" y="{top + 12}" font-family="sans-serif" '
        'font-size="12" fill="#111827">best fitness</text>',
        f'  <line x1="{legend_x}" y1="{top + 28}" x2="{legend_x + 30}" y2="{top + 28}" '
        'stroke="#f59e0b" stroke-width="2.5"/>',
        f'  <text x="{legend_text_x}" y="{top + 32}" font-family="sans-serif" '
        'font-size="12" fill="#111827">mean fitness</text>',
        f'  <text x="{width / 2:.1f}" y="{height - 12}" text-anchor="middle" '
        'font-family="sans-serif" font-size="12" fill="#374151">generation</text>',
        f'  <text x="18" y="{height / 2:.1f}" transform="rotate(-90 18 {height / 2:.1f})" '
        'text-anchor="middle" font-family="sans-serif" font-size="12" '
        'fill="#374151">fitness</text>',
        "</svg>",
    ]
    return "\n".join(svg) + "\n"

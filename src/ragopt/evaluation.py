"""Prepare frozen splits, score genomes and write ADR 0001 run records.

The GA runner (#43) uses :func:`prepare_split` once per split and
:func:`evaluate_genome` for every genome, so it shares this scorer in-process.
``ragopt-eval`` uses the same functions for the baseline.
"""

from __future__ import annotations

import json
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ragopt.dataset import (
    file_sha256,
    verify_frozen_split,
    write_json,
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
    fuse,
    load_embedding_config,
    load_encoder,
)
from ragopt.runrecord import (
    git_state,
    hardware,
    ollama_version,
    package_versions,
    python_version,
    uv_lock_sha256,
)
from ragopt.scoring import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    GoldIndex,
    QuestionMetrics,
    genome_cache_key,
    genome_id,
    retrieval_sha256,
    score_questions,
    summarise,
)
from ragopt.tokenizer import QwenTokenCounter, TokenCounter

BASELINE_CONFIG = Path("config/pipeline/baseline.toml")
EVAL_CONFIG = Path("config/eval.toml")
MODELS_CONFIG = Path("config/models.toml")
GENERATED_PATH = Path("eval/generated.jsonl")
HUMAN_PATH = Path("eval/questions.jsonl")
RUNS_DIR = Path("runs")
PRECOMPUTED_DEPTH = 100


class EvaluationError(ValueError):
    """The evaluation inputs or the pipeline config are not usable."""


@dataclass(frozen=True, slots=True)
class PreparedSplit:
    """One verified split with its precomputed dense and BM25 candidates."""

    name: str
    path: Path
    split: str
    questions: tuple[dict[str, Any], ...]
    gold: tuple[frozenset[str], ...]
    dense: tuple[tuple[str, ...], ...]
    bm25: tuple[tuple[str, ...], ...]
    file_sha256: str
    split_sha256: str
    n_total: int
    n_unscorable: int

    @property
    def n(self) -> int:
        return len(self.questions)


@dataclass(frozen=True, slots=True)
class GenomeResult:
    genome_id: str
    genome: dict[str, Any]
    metrics: tuple[QuestionMetrics, ...]
    summary: dict[str, Any]
    ranked_ids: tuple[tuple[str, ...], ...]
    retrieval_sha256: str
    elapsed_ms: float
    cache_key: str


def load_eval_config(path: Path = EVAL_CONFIG) -> dict[str, Any]:
    return tomllib.loads(path.read_bytes().decode("utf-8"))


def model_pins(path: Path = MODELS_CONFIG) -> dict[str, Any]:
    models = tomllib.loads(path.read_bytes().decode("utf-8"))["models"]
    return {
        "iteration": models["iteration"],
        "demo": models["demo"],
    }


def prepare_split(
    *,
    name: str,
    path: Path,
    split: str,
    gold_index: GoldIndex,
    dense: DenseRetriever,
    bm25: BM25Retriever,
    encoder: Encoder,
    query_prefix: str = "",
    normalize_embeddings: bool = True,
    batch_size: int = 32,
    limit: int = 0,
    progress: Callable[[str], None] | None = None,
) -> PreparedSplit:
    """Verify one frozen split and precompute dense/BM25 top-100 lists."""
    started = time.perf_counter()
    frozen = verify_frozen_split(path, split)

    rows = list(frozen.questions)
    if limit:
        rows = rows[:limit]
    if not rows:
        raise EvaluationError(f"{path}#split={split}: no questions")

    # ADR 0001: every question counts once. A question whose gold section is
    # absent still scores zero instead of silently shrinking the split.
    questions = tuple(rows)
    gold = tuple(frozenset(gold_index.ids_for(question)) for question in questions)
    n_unscorable = sum(1 for ids in gold if not ids)
    if progress:
        progress(
            f"{name}: verified {frozen.n_total} questions; "
            f"scoring {len(questions)} ({n_unscorable} without gold)"
        )

    if progress:
        progress(f"{name}: encoding {len(questions)} queries")
    query_vectors = encoder.encode(
        [query_prefix + question["question"] for question in questions],
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    dense_lists = dense.search(np.asarray(query_vectors, dtype=np.float32), PRECOMPUTED_DEPTH)
    if progress:
        progress(f"{name}: dense top-{PRECOMPUTED_DEPTH} ready")

    if progress:
        progress(f"{name}: BM25 top-{PRECOMPUTED_DEPTH} for {len(questions)} queries")
    bm25_lists = [
        tuple(bm25.top(question["question"], PRECOMPUTED_DEPTH)) for question in questions
    ]

    split_result = PreparedSplit(
        name=name,
        path=path,
        split=split,
        questions=questions,
        gold=gold,
        dense=tuple(tuple(ids) for ids in dense_lists),
        bm25=tuple(bm25_lists),
        file_sha256=frozen.file_sha256,
        split_sha256=frozen.split_sha256,
        n_total=frozen.n_total,
        n_unscorable=n_unscorable,
    )
    if progress:
        progress(f"{name}: prepared in {time.perf_counter() - started:.1f}s")
    return split_result


def evaluate_genome(
    genome: Mapping[str, Any],
    split: PreparedSplit,
    *,
    passages_by_id: Mapping[str, PassageRecord],
    template: PromptTemplate,
    counter: TokenCounter,
    index_key: str,
    rrf_k: int = 60,
    ndcg_k: int = 10,
    lambda_: float = 0.01,
    cache: dict[str, GenomeResult] | None = None,
) -> GenomeResult:
    """Fuse precomputed candidates, render the prompt and score one genome."""
    key = genome_cache_key(
        genome,
        index_key=index_key,
        prompt_sha256=template.sha256,
        split_sha256=split.split_sha256,
    )
    if cache is not None and key in cache:
        return cache[key]

    alpha = float(genome["alpha"])
    depth = int(genome["candidate_depth"])
    top_k = int(genome["top_k"])
    started = time.perf_counter()
    ranked_ids: list[tuple[str, ...]] = []
    for row in range(split.n):
        ranked = fuse(
            split.dense[row],
            split.bm25[row],
            alpha=alpha,
            depth=depth,
            top_k=top_k,
            rrf_k=rrf_k,
        )
        ranked_ids.append(tuple(ranked))

    metrics = score_questions(
        questions=[str(question["question"]) for question in split.questions],
        ranked_ids=ranked_ids,
        gold_ids=[set(ids) for ids in split.gold],
        passages_by_id=passages_by_id,
        template=template,
        counter=counter,
        ndcg_k=ndcg_k,
    )

    result = GenomeResult(
        genome_id=genome_id(genome),
        genome=dict(genome),
        metrics=metrics,
        summary=summarise(metrics, lambda_=lambda_),
        ranked_ids=tuple(ranked_ids),
        retrieval_sha256=retrieval_sha256(ranked_ids),
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        cache_key=key,
    )
    if cache is not None:
        cache[key] = result
    return result


def with_intervals(
    result: GenomeResult,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = BOOTSTRAP_CONFIDENCE,
) -> dict[str, Any]:
    summary = dict(result.summary)
    summary["intervals"] = summarise(
        result.metrics,
        bootstrap=True,
        resamples=resamples,
        seed=seed,
        confidence=confidence,
    )
    return summary


def _run_id(now: datetime) -> str:
    return now.astimezone(UTC).strftime("%Y-%m-%dT%H-%M-%S-%fZ")


def runtime_info(threads: int, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    git_sha, dirty = git_state()
    info = {
        "git_sha": git_sha,
        "dirty": dirty,
        "python": python_version(),
        "uv_lock_sha256": uv_lock_sha256(),
        "packages": package_versions(),
        "ollama_version": None if overrides is not None else ollama_version(),
        "hardware": hardware(threads),
    }
    if overrides is not None:
        info.update(overrides)
    return info


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def index_section(index: LoadedIndex, config: PipelineConfig) -> dict[str, Any]:
    manifest = index.manifest
    section = dict(manifest.get("index", {}))
    section.update(
        {
            "path": str(config.index),
            "index_key": index.index_key,
            "manifest_sha256": file_sha256(config.index / "manifest.json"),
        }
    )
    return section


def run_eval(
    *,
    config_path: Path = BASELINE_CONFIG,
    split: str = "dev",
    generated_path: Path = GENERATED_PATH,
    human_path: Path = HUMAN_PATH,
    out_dir: Path = RUNS_DIR,
    encoder: Encoder | None = None,
    counter: TokenCounter | None = None,
    template: PromptTemplate | None = None,
    embedding: EmbeddingConfig | None = None,
    batch_size: int | None = None,
    threads: int | None = None,
    limit: int = 0,
    now: datetime | None = None,
    runtime: dict[str, Any] | None = None,
) -> Path:
    """Score one pipeline config on both frozen files for one split."""
    if split != "dev":
        raise EvaluationError(
            f"split={split}: only dev is scored until the winner test ledger lands "
            "(ADR 0001 test discipline)"
        )

    config = load_pipeline_config(config_path)
    embedding = embedding or load_embedding_config()
    template = template or load_prompt_template()
    counter = counter or QwenTokenCounter.from_config()
    batch_size = embedding.batch_size if batch_size is None else batch_size
    threads = embedding.omp_num_threads if threads is None else threads
    eval_config = load_eval_config()
    fitness_config = eval_config["fitness"]
    ndcg_k = int(fitness_config["ndcg_k"])
    lambda_ = float(fitness_config["lambda"])

    index = load_index(config.index)
    passages_by_id = {passage.passage_id: passage for passage in index.passages}
    gold_index = GoldIndex(index.passages)
    dense = DenseRetriever(index.passages, index.vectors)
    bm25 = BM25Retriever(index.passages)
    encoder = encoder or load_encoder(embedding)

    generated_name = "generated_dev" if split == "dev" else "generated_test"
    human_name = "human_dev" if split == "dev" else "human_test"
    prepared = {
        generated_name: prepare_split(
            name=generated_name,
            path=generated_path,
            split=split,
            gold_index=gold_index,
            dense=dense,
            bm25=bm25,
            encoder=encoder,
            query_prefix=embedding.query_prefix,
            normalize_embeddings=embedding.normalize_embeddings,
            batch_size=batch_size,
            limit=limit,
        ),
        human_name: prepare_split(
            name=human_name,
            path=human_path,
            split=split,
            gold_index=gold_index,
            dense=dense,
            bm25=bm25,
            encoder=encoder,
            query_prefix=embedding.query_prefix,
            normalize_embeddings=embedding.normalize_embeddings,
            batch_size=batch_size,
            limit=limit,
        ),
    }

    bootstrap_config = eval_config["bootstrap"]
    cache: dict[str, GenomeResult] = {}
    genome = config.genome()
    results: dict[str, GenomeResult] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for name, prepared_split in prepared.items():
        result = evaluate_genome(
            genome,
            prepared_split,
            passages_by_id=passages_by_id,
            template=template,
            counter=counter,
            index_key=index.index_key,
            rrf_k=config.rrf_k,
            ndcg_k=ndcg_k,
            lambda_=lambda_,
            cache=cache,
        )
        results[name] = result
        summaries[name] = with_intervals(
            result,
            resamples=int(bootstrap_config["resamples"]),
            seed=int(bootstrap_config["seed"]),
            confidence=float(bootstrap_config["confidence"]),
        )

    # The finalist gate compares a genome with this baseline. run_eval scores one
    # config, so it cannot invent the other side; the GA runner (#43) applies it.
    guards: dict[str, dict[str, Any]] = {
        "generated_dev": {
            "status": "not_applicable" if config.tag == "baseline" else "not_evaluated",
            "reason": (
                "baseline run; finalist gate is relative to this baseline"
                if config.tag == "baseline"
                else "finalist gate is applied by the GA runner (#43)"
            ),
        }
    }

    created_at = now or datetime.now(UTC)
    run_id = _run_id(created_at)
    run_dir = out_dir / run_id
    runtime = runtime_info(threads, runtime)

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "created_at": created_at.isoformat(),
        "run_kind": "baseline" if config.tag == "baseline" else "eval",
        "protocol_version": int(eval_config["protocol_version"]),
        "eval_config_sha256": file_sha256(EVAL_CONFIG),
        "fitness": {"ndcg_k": ndcg_k, "lambda": lambda_},
        **(runtime),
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
                "path": str(prepared_split.path),
                "split": prepared_split.split,
                "n": prepared_split.n,
                "n_total": prepared_split.n_total,
                "n_unscorable": prepared_split.n_unscorable,
                "file_sha256": prepared_split.file_sha256,
                "split_sha256": prepared_split.split_sha256,
            }
            for name, prepared_split in prepared.items()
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
        "metrics": summaries,
        "n": {name: prepared_split.n for name, prepared_split in prepared.items()},
        "k_genomes_evaluated": 1,
        "bootstrap": {
            "method": bootstrap_config["method"],
            "confidence": bootstrap_config["confidence"],
            "resamples": bootstrap_config["resamples"],
            "seed": bootstrap_config["seed"],
        },
        "guards": guards,
        "retrieval_sha256": {name: result.retrieval_sha256 for name, result in results.items()},
        "baseline": {
            "genome": genome,
            "config": str(config_path),
            "config_sha256": config.sha256,
        },
        "genomes_file": "genomes.jsonl",
    }

    genome_row: dict[str, Any] = {
        "genome_id": genome_id(genome),
        "generation": 0,
        "config": {
            "genome": genome,
            "chunking": {"chunk_size": config.chunk_size, "overlap": config.overlap},
            "retrieval": {
                "index": str(config.index),
                "top_k": config.top_k,
                "candidate_depth": config.candidate_depth,
                "alpha": config.alpha,
                "rrf_k": config.rrf_k,
            },
            "pipeline_config": {"path": str(config_path), "sha256": config.sha256},
        },
        "guard": guards,
        "retrieval_sha256": {name: result.retrieval_sha256 for name, result in results.items()},
        "timing": {
            name: {
                "retrieval_ms": round(result.elapsed_ms, 3),
                "retrieval_ms_per_question": round(
                    result.elapsed_ms / len(prepared[name].questions), 3
                ),
            }
            for name, result in results.items()
        },
        "tokens_per_second": None,
        "answer_output_sha256": None,
    }
    for name, summary in summaries.items():
        genome_row[name] = summary

    write_json(run_dir / "manifest.json", manifest)
    _write_jsonl(run_dir / "genomes.jsonl", [genome_row])
    print(f"wrote {run_dir}", flush=True)
    for name, summary in summaries.items():
        print(
            f"{name}: n={summary['n']} nDCG@10={summary['ndcg@10']:.6f} "
            f"recall@5={summary['recall@5']:.6f} "
            f"tokens={summary['retrieved_tokens']:.1f} fitness={summary['fitness']:.6f}",
            flush=True,
        )
    return run_dir

#!/usr/bin/env python3
"""Benchmark embedding candidates over the pinned corpus (issue #8).

Measures, per model: passage embedding throughput, index build time, index
size, query latency, and (when a labelled question file is supplied) recall@10,
nDCG@10 and MRR@10.  The run record is written next to the artifacts so the
numbers can be reproduced on another laptop.

Usage:
    python scripts/embedding_benchmark.py --passages corpus/out/passages.jsonl \
        --model bge-small-en-v1.5 --model all-MiniLM-L6-v2 \
        --batch-size 32 --out runs/embedding-bench/2026-12-06

Re-running the same command with the same ``--stamp`` resumes an interrupted
build from ``vectors.partial.npy`` instead of re-embedding the corpus.

The corpus, questions and runs directories are git-ignored.  This script does
not need a GPU: the committed decision is CPU-only embeddings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import time
from collections import defaultdict
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import faiss
import numpy as np

# Full 40-hex Hugging Face revisions are the only stable pin (HF docs).
CANDIDATES: dict[str, dict[str, Any]] = {
    "bge-small-en-v1.5": {
        "model_id": "BAAI/bge-small-en-v1.5",
        "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "max_seq_length": 512,
        "query_prefix": "Represent this sentence for searching relevant passages: ",
    },
    "all-MiniLM-L6-v2": {
        "model_id": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "max_seq_length": 256,
        "query_prefix": "",
    },
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def corpus_hash(passages: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for passage in sorted(passages, key=lambda item: item["passage_id"]):
        digest.update(passage["passage_id"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(passage["text"].encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def versions() -> dict[str, str]:
    packages = ("sentence-transformers", "torch", "transformers", "faiss-cpu", "numpy")
    found = {}
    for package in packages:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            found[package] = "missing"
    return found


def hardware(threads: int) -> dict[str, Any]:
    try:
        import torch

        cuda = torch.cuda.is_available()
        gpu = torch.cuda.get_device_name(0) if cuda else None
        torch_threads = torch.get_num_threads()
        torch_interop_threads = torch.get_num_interop_threads()
    except Exception:  # pragma: no cover - hardware probe only
        cuda, gpu, torch_threads, torch_interop_threads = False, None, None, None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "faiss_threads": threads,
        "torch_threads": torch_threads,
        "torch_interop_threads": torch_interop_threads,
        "cuda_available": cuda,
        "gpu": gpu,
    }


def canonical_jsonl_bytes(items: list[dict[str, Any]]) -> bytes:
    """The freeze canonicalisation from scripts/human_eval.py, so hashes match."""
    return b"".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        for item in items
    )


def split_questions(path: Path, split: str) -> list[dict[str, Any]]:
    return [item for item in read_jsonl(path) if item.get("split") == split]


def expected_split_hash(path: Path, split: str) -> str | None:
    """Read ``<hash>  <file>#split=<split>`` from the sibling .sha256 freeze file."""
    sidecar = path.with_suffix(".sha256")
    if not sidecar.exists():
        return None
    suffix = f"{path.name}#split={split}"
    for line in sidecar.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == suffix:
            return parts[0]
    return None


def token_lengths(
    model: Any, texts: list[str], batch_size: int = 256
) -> tuple[dict[str, Any], np.ndarray]:
    tokenizer = model.tokenizer
    lengths: list[int] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_length=True,
        )
        lengths.extend(int(value) for value in encoded["length"])
    ordered = np.sort(np.asarray(lengths, dtype=np.int64))

    def percentile(q: float) -> int:
        return int(ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))])

    limit = int(model.max_seq_length)
    stats = {
        "n": len(lengths),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": int(ordered[-1]),
        "over_max_seq_length": int((ordered > limit).sum()),
        "fraction_over_max_seq_length": round(float((ordered > limit).mean()), 6),
    }
    return stats, np.asarray(lengths, dtype=np.float32)


def index_size_bytes(path: Path) -> int:
    return path.stat().st_size


def query_latency_ms(model: Any, index: Any, queries: list[str], k: int = 10) -> dict[str, Any]:
    vectors = model.encode(
        queries,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    latencies: list[float] = []
    for vector in vectors:
        query = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        started = time.perf_counter()
        index.search(query, k)
        latencies.append((time.perf_counter() - started) * 1000.0)
    ordered = sorted(latencies)

    def percentile(q: float) -> float:
        return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]

    return {
        "n": len(latencies),
        "p50_ms": round(percentile(0.50), 3),
        "p95_ms": round(percentile(0.95), 3),
        "mean_ms": round(statistics.mean(latencies), 3),
    }


def heading_queries(passages: list[dict[str, Any]], limit: int) -> list[str]:
    """One query per section, using its heading path (gold = that section)."""
    seen: set[str] = set()
    queries: list[str] = []
    for passage in passages:
        headings = passage.get("heading_path") or []
        if not headings:
            continue
        text = " > ".join(str(heading) for heading in headings)
        if text in seen:
            continue
        seen.add(text)
        queries.append(text)
        if len(queries) >= limit:
            break
    return queries


def relevance_map(
    passages: list[dict[str, Any]], questions: list[dict[str, Any]]
) -> list[set[int]]:
    """Return, per question, the passage row indices that overlap its gold span."""
    by_section: dict[str, list[int]] = defaultdict(list)
    by_passage_id: dict[str, int] = {}
    for row, passage in enumerate(passages):
        by_section[passage["section_id"]].append(row)
        by_passage_id[passage["passage_id"]] = row

    gold: list[set[int]] = []
    for question in questions:
        if question.get("gold_passage_ids"):
            gold.append({by_passage_id[pid] for pid in question["gold_passage_ids"]})
            continue
        rows: set[int] = set()
        for row in by_section.get(question["section_id"], []):
            passage = passages[row]
            if "support_span" not in question:
                rows.add(row)
                continue
            start, end = (
                question["support_span"]
                if isinstance(question["support_span"], (list, tuple))
                else (question["support_span"]["start"], question["support_span"]["end"])
            )
            if passage["char_start"] < end and passage["char_end"] > start:
                rows.add(row)
        gold.append(rows)
    return gold


def question_scores(
    ranked_rows: list[int],
    gold_rows: set[int],
    token_counts: np.ndarray,
    char_counts: np.ndarray,
    k: int = 10,
) -> dict[str, float]:
    """Metrics for one question, given its ranked passage rows."""
    hits = [row in gold_rows for row in ranked_rows]
    hits_5 = sum(1 for row in ranked_rows[:5] if row in gold_rows)

    dcg = sum(1.0 / math.log2(rank + 2) for rank, hit in enumerate(hits) if hit)
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(len(gold_rows), k)))
    first = next((rank + 1 for rank, hit in enumerate(hits) if hit), None)

    found = 0
    average_precision = 0.0
    for rank, row in enumerate(ranked_rows, start=1):
        if row in gold_rows:
            found += 1
            average_precision += found / rank

    return {
        "recall@5": hits_5 / len(gold_rows),
        "recall@10": sum(hits) / len(gold_rows),
        "ndcg@10": dcg / ideal if ideal else 0.0,
        "mrr@10": 1.0 / first if first else 0.0,
        "map@10": average_precision / min(len(gold_rows), k),
        "retrieved_tokens": float(sum(float(token_counts[row]) for row in ranked_rows)),
        "retrieved_chars": float(sum(float(char_counts[row]) for row in ranked_rows)),
    }


def summarise(scores: list[dict[str, float]]) -> dict[str, Any]:
    def mean(key: str) -> float:
        return round(statistics.mean(score[key] for score in scores), 6) if scores else 0.0

    def p95(key: str) -> float:
        if not scores:
            return 0.0
        ordered = sorted(score[key] for score in scores)
        return round(ordered[round(0.95 * (len(ordered) - 1))], 1)

    return {
        "recall@5": mean("recall@5"),
        "recall@10": mean("recall@10"),
        "ndcg@10": mean("ndcg@10"),
        "mrr@10": mean("mrr@10"),
        "map@10": mean("map@10"),
        "retrieved_tokens_mean": mean("retrieved_tokens"),
        "retrieved_tokens_p95": p95("retrieved_tokens"),
        "retrieved_chars_mean": mean("retrieved_chars"),
    }


def retrieval_metrics(
    index: Any,
    model: Any,
    passages: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    token_counts: np.ndarray,
    k: int = 10,
) -> dict[str, Any]:
    gold = relevance_map(passages, questions)
    char_counts = np.asarray([len(passage["text"]) for passage in passages], dtype=np.float32)
    query_vectors = model.encode(
        [question["question"] for question in questions],
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    _, ranked = index.search(np.asarray(query_vectors, dtype=np.float32), k)

    # A question whose gold section is absent from this corpus build cannot be
    # retrieved by any model; scoring it would only measure the missing build.
    pooled: list[dict[str, float]] = []
    per_domain: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row, gold_rows in enumerate(gold):
        if not gold_rows:
            continue
        scores = question_scores(
            [int(candidate) for candidate in ranked[row]], gold_rows, token_counts, char_counts, k
        )
        pooled.append(scores)
        per_domain[str(questions[row].get("domain", "unknown"))].append(scores)

    return {
        "k": k,
        "n_questions": len(questions),
        "n_scored": len(pooled),
        "n_dropped_no_gold": len(questions) - len(pooled),
        **summarise(pooled),
        "by_domain": {
            domain: {"n": len(scores), **summarise(scores)}
            for domain, scores in sorted(per_domain.items())
        },
    }


def encode_passages(
    model: Any, texts: list[str], out_dir: Path, batch_size: int, chunk: int = 1000
) -> tuple[np.ndarray, int]:
    """Encode in checkpointed chunks so an interrupted build resumes, not restarts."""
    checkpoint = out_dir / "vectors.partial.npy"
    vectors: np.ndarray | None = None
    start = 0
    if checkpoint.exists():
        cached = np.load(checkpoint)
        if cached.shape[0] <= len(texts):
            start = int(cached.shape[0])
            vectors = np.empty((len(texts), cached.shape[1]), dtype=np.float32)
            vectors[:start] = cached
            print(f"resuming {start}/{len(texts)} cached passage vectors", flush=True)
    if vectors is None:
        vectors = np.empty((len(texts), int(model.get_sentence_embedding_dimension())), np.float32)

    for chunk_start in range(start, len(texts), chunk):
        chunk_end = min(chunk_start + chunk, len(texts))
        vectors[chunk_start:chunk_end] = model.encode(
            texts[chunk_start:chunk_end],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        np.save(checkpoint, vectors[:chunk_end])
    return vectors[: len(texts)], start


def run_model(
    *,
    name: str,
    config: dict[str, Any],
    passages: list[dict[str, Any]],
    batch_size: int,
    threads: int,
    out_dir: Path,
    query_limit: int,
    question_sets: list[dict[str, Any]],
) -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    started = time.perf_counter()
    model = SentenceTransformer(config["model_id"], revision=config["revision"], device="cpu")
    model.max_seq_length = config["max_seq_length"]
    load_seconds = time.perf_counter() - started

    texts = [passage["text"] for passage in passages]
    lengths, token_counts = token_lengths(model, texts)
    print(
        f"{name}: {len(texts)} passages, tokens p50={lengths['p50']} p95={lengths['p95']} "
        f"max={lengths['max']}, over {model.max_seq_length}: {lengths['over_max_seq_length']}",
        flush=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    embed_started = time.perf_counter()
    vectors, resumed_from = encode_passages(model, texts, out_dir, batch_size)
    embed_seconds = time.perf_counter() - embed_started
    vectors = np.asarray(vectors, dtype=np.float32)
    dim = int(vectors.shape[1])

    faiss.omp_set_num_threads(threads)
    index = faiss.IndexFlatIP(dim)
    build_started = time.perf_counter()
    index.add(vectors)
    build_seconds = time.perf_counter() - build_started

    index_path = out_dir / "index.faiss"
    faiss.write_index(index, str(index_path))
    np.save(out_dir / "vectors.npy", vectors)

    queries = heading_queries(passages, query_limit)
    prefixed = [config["query_prefix"] + query for query in queries]
    latency = query_latency_ms(model, index, prefixed)

    metrics: dict[str, Any] = {}
    for question_set in question_sets:
        prepared = [
            {
                **question,
                "question": config["query_prefix"] + question["question"],
            }
            for question in question_set["questions"]
        ]
        metrics[question_set["id"]] = retrieval_metrics(
            index, model, passages, prepared, token_counts
        )

    record = {
        "model": name,
        "model_id": config["model_id"],
        "revision": config["revision"],
        "max_seq_length": int(model.max_seq_length),
        "query_prefix": config["query_prefix"],
        "batch_size": batch_size,
        "normalize_embeddings": True,
        "device": "cpu",
        "dim": dim,
        "n_passages": len(passages),
        "corpus_sha256": corpus_hash(passages),
        "tokens": lengths,
        "load_seconds": round(load_seconds, 2),
        "embed_seconds": round(embed_seconds, 2),
        "resumed_from_vectors": resumed_from,
        "passages_per_second": round((len(passages) - resumed_from) / embed_seconds, 2),
        "index_build_seconds": round(build_seconds, 3),
        "index_type": "IndexFlatIP",
        "index_size_bytes": index_size_bytes(index_path),
        "index_size_mb": round(index_size_bytes(index_path) / (1024 * 1024), 2),
        "query_latency": latency,
        "retrieval": metrics or None,
    }
    write_json(out_dir / "run.json", record)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--passages", type=Path, required=True)
    parser.add_argument(
        "--model",
        action="append",
        choices=sorted(CANDIDATES),
        help="candidate to benchmark; repeatable (default: both)",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--stamp",
        help="run directory name under --out (default: current UTC time); pass the same "
        "value again to resume an interrupted build from its vector checkpoint",
    )
    parser.add_argument("--sample", type=int, default=0, help="use only the first N passages")
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="take every Nth passage before sampling (default: 1, all passages)",
    )
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument(
        "--questions",
        type=Path,
        action="append",
        help="labelled questions JSONL; repeatable, one metrics block per file",
    )
    parser.add_argument(
        "--split",
        default="dev",
        help="question split scored by the retrieval metrics (default: dev)",
    )
    args = parser.parse_args(argv)

    passages = read_jsonl(args.passages)
    if args.stride > 1:
        passages = passages[:: args.stride]
    if args.sample:
        passages = passages[: args.sample]

    question_sets: list[dict[str, Any]] = []
    for path in args.questions or []:
        items = split_questions(path, args.split)
        split_hash = hashlib.sha256(canonical_jsonl_bytes(items)).hexdigest()
        expected = expected_split_hash(path, args.split)
        if expected is not None and expected != split_hash:
            raise SystemExit(
                f"{path.name}#split={args.split} does not match its frozen hash: "
                f"expected {expected}, computed {split_hash}"
            )
        if expected is not None:
            print(
                f"{path.name}#split={args.split}: frozen hash verified ({split_hash})", flush=True
            )
        question_sets.append(
            {
                "id": f"{path.stem}#split={args.split}",
                "questions": items,
                "record": {
                    "path": str(path),
                    "split": args.split,
                    "n": len(items),
                    "file_sha256": file_sha256(path),
                    "split_sha256": split_hash,
                    "frozen_match": None if expected is None else True,
                },
            }
        )

    names = args.model or list(CANDIDATES)
    stamp = args.stamp or datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    root = args.out / stamp
    manifest = {
        "created_at": stamp,
        "passages": str(args.passages),
        "passages_sha256": file_sha256(args.passages),
        "question_sets": [question_set["record"] for question_set in question_sets],
        "batch_size": args.batch_size,
        "threads": args.threads,
        "sample": args.sample,
        "stride": args.stride,
        "versions": versions(),
        "hardware": hardware(args.threads),
        "results": [],
    }

    for name in names:
        record = run_model(
            name=name,
            config=CANDIDATES[name],
            passages=passages,
            batch_size=args.batch_size,
            threads=args.threads,
            out_dir=root / name,
            query_limit=args.queries,
            question_sets=question_sets,
        )
        manifest["results"].append(
            {
                key: record[key]
                for key in (
                    "model",
                    "model_id",
                    "revision",
                    "max_seq_length",
                    "passages_per_second",
                    "embed_seconds",
                    "index_build_seconds",
                    "index_size_mb",
                    "query_latency",
                    "tokens",
                    "retrieval",
                )
            }
        )
        print(
            f"{name}: {record['passages_per_second']} passages/s, "
            f"index {record['index_size_mb']} MB in {record['index_build_seconds']} s, "
            f"query p95 {record['query_latency']['p95_ms']} ms",
            flush=True,
        )
        for set_id, metrics in (record["retrieval"] or {}).items():
            print(
                f"{name} [{set_id}]: n={metrics['n_scored']}/{metrics['n_questions']} "
                f"nDCG@10={metrics['ndcg@10']} recall@10={metrics['recall@10']} "
                f"MRR@10={metrics['mrr@10']} tokens={metrics['retrieved_tokens_mean']}",
                flush=True,
            )

    write_json(root / "manifest.json", manifest)
    print(f"wrote {root / 'manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

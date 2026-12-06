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


def token_lengths(model: Any, texts: list[str], batch_size: int = 256) -> dict[str, Any]:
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
    return {
        "n": len(lengths),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": int(ordered[-1]),
        "over_max_seq_length": int((ordered > limit).sum()),
        "fraction_over_max_seq_length": round(float((ordered > limit).mean()), 6),
    }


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


def retrieval_metrics(
    index: Any,
    model: Any,
    passages: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    k: int = 10,
) -> dict[str, Any]:
    gold = relevance_map(passages, questions)
    query_vectors = model.encode(
        [question["question"] for question in questions],
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    _, ranked = index.search(np.asarray(query_vectors, dtype=np.float32), k)

    recall, ndcg, mrr = [], [], []
    for row, gold_rows in enumerate(gold):
        hits = [int(candidate) in gold_rows for candidate in ranked[row]]
        relevant_found = sum(hits)
        recall.append(relevant_found / len(gold_rows) if gold_rows else 0.0)

        dcg = sum(1.0 / math.log2(rank + 2) for rank, hit in enumerate(hits) if hit)
        ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(len(gold_rows), k)))
        ndcg.append(dcg / ideal if ideal else 0.0)

        first = next((rank + 1 for rank, hit in enumerate(hits) if hit), None)
        mrr.append(1.0 / first if first else 0.0)

    def mean(values: list[float]) -> float:
        return round(statistics.mean(values), 6) if values else 0.0

    return {
        "n": len(questions),
        "k": k,
        "recall@10": mean(recall),
        "ndcg@10": mean(ndcg),
        "mrr@10": mean(mrr),
    }


def run_model(
    *,
    name: str,
    config: dict[str, Any],
    passages: list[dict[str, Any]],
    batch_size: int,
    threads: int,
    out_dir: Path,
    query_limit: int,
    questions: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    started = time.perf_counter()
    model = SentenceTransformer(config["model_id"], revision=config["revision"], device="cpu")
    model.max_seq_length = config["max_seq_length"]
    load_seconds = time.perf_counter() - started

    texts = [passage["text"] for passage in passages]
    lengths = token_lengths(model, texts)
    print(
        f"{name}: {len(texts)} passages, tokens p50={lengths['p50']} p95={lengths['p95']} "
        f"max={lengths['max']}, over {model.max_seq_length}: {lengths['over_max_seq_length']}",
        flush=True,
    )

    embed_started = time.perf_counter()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    embed_seconds = time.perf_counter() - embed_started
    vectors = np.asarray(vectors, dtype=np.float32)
    dim = int(vectors.shape[1])

    faiss.omp_set_num_threads(threads)
    index = faiss.IndexFlatIP(dim)
    build_started = time.perf_counter()
    index.add(vectors)
    build_seconds = time.perf_counter() - build_started

    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.faiss"
    faiss.write_index(index, str(index_path))
    np.save(out_dir / "vectors.npy", vectors)

    queries = heading_queries(passages, query_limit)
    prefixed = [config["query_prefix"] + query for query in queries]
    latency = query_latency_ms(model, index, prefixed)

    metrics = None
    if questions:
        prepared = [
            {
                **question,
                "question": config["query_prefix"] + question["question"],
            }
            for question in questions
        ]
        metrics = retrieval_metrics(index, model, passages, prepared)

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
        "passages_per_second": round(len(passages) / embed_seconds, 2),
        "index_build_seconds": round(build_seconds, 3),
        "index_type": "IndexFlatIP",
        "index_size_bytes": index_size_bytes(index_path),
        "index_size_mb": round(index_size_bytes(index_path) / (1024 * 1024), 2),
        "query_latency": latency,
        "retrieval": metrics,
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
    parser.add_argument("--sample", type=int, default=0, help="use only the first N passages")
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="take every Nth passage before sampling (default: 1, all passages)",
    )
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--questions", type=Path, help="labelled questions JSONL (optional)")
    args = parser.parse_args(argv)

    passages = read_jsonl(args.passages)
    if args.stride > 1:
        passages = passages[:: args.stride]
    if args.sample:
        passages = passages[: args.sample]
    questions = read_jsonl(args.questions) if args.questions else None

    names = args.model or list(CANDIDATES)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    root = args.out / stamp
    manifest = {
        "created_at": stamp,
        "passages": str(args.passages),
        "passages_sha256": file_sha256(args.passages),
        "questions": str(args.questions) if args.questions else None,
        "questions_sha256": file_sha256(args.questions) if args.questions else None,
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
            questions=questions,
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

    write_json(root / "manifest.json", manifest)
    print(f"wrote {root / 'manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

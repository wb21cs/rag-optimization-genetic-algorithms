# Embedding model and vector index: pin and measurements

The retrieval half of the pipeline: which embedding model turns passages and
queries into vectors, how the index is built, and what that costs on the
weakest laptop. Companion to `docs/setup/hardware.md`, which covers generation,
and `docs/research/eval-metrics-and-reproducibility.md`, which defines the
retrieval metrics. Decision recorded by issue #8.

## The pin

| Thing | Value |
|---|---|
| Model | `BAAI/bge-small-en-v1.5` |
| Revision | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (full 40-hex HF commit) |
| Dimension | 384, CLS pooling, L2-normalised (`normalize_embeddings=True`) |
| `max_seq_length` | 512 (the model maximum) |
| Query prefix | `Represent this sentence for searching relevant passages: ` (queries only) |
| Device | CPU, float32 |
| Batch size | 32 |
| `OMP_NUM_THREADS` | 4 on Laptop B (physical cores); per machine, recorded in the run record |
| Index | FAISS `IndexFlatIP`, `d=384`, `metric=inner_product`, no training, no seed |
| Vector cache | `data/index/`, keyed by corpus hash + model + revision + `max_seq_length` + normalisation |

Committed defaults live in `config/models.toml`; a machine may override
`batch_size` or `omp_num_threads` in `config/local.toml` without changing the
identity of the vectors. The revision, `max_seq_length` and normalisation are
not machine-local: changing one changes the index.

## Why this model

Two candidates were named in the issue: `BAAI/bge-small-en-v1.5` and
`sentence-transformers/all-MiniLM-L6-v2`. Both are 384-dimensional, small
enough for CPU, and widely used. The deciding difference on this corpus is the
input window.

Chunks were cut at **512 tokens at 4 characters/token**, but technical prose
and code tokenise denser than 4 characters/token. Over the **24,816 passages**
built on this machine (Python, Docker and Git; see the corpus note below), the
BGE tokenizer sees:

| Statistic | Value |
|---|---|
| Mean tokens per passage | 236.1 |
| p50 | 174 |
| p95 | 569 |
| p99 | 676 |
| Maximum | 1,182 |
| Passages longer than 512 tokens | 2,720 (11.0%) |
| Passages longer than 256 tokens | 9,688 (39.0%) |

`bge-small-en-v1.5` truncates at 512; `all-MiniLM-L6-v2` truncates at **256**,
so MiniLM cannot see the tail of 39% of the corpus. BGE also has the
better published retrieval score: its model card reports **51.68** average
nDCG@10 over MTEB's 15 retrieval datasets
([model card](https://huggingface.co/BAAI/bge-small-en-v1.5)). MiniLM's card
publishes no retrieval number; Sentence-Transformers describes it as "5 times
faster and still offers good quality"
([SBERT docs](https://sbert.net/docs/sentence_transformer/pretrained_models.html)).

The 256-token ceiling is a corpus-level handicap, not a tuning detail: the
model literally cannot embed the second half of 39% of passages. BGE wins on
quality per unit of context; the throughput difference is a one-off cost, paid
once per corpus and cached.

MiniLM remains the fallback if a laptop cannot tolerate the BGE build time.

## CPU-only

Embeddings run on CPU, not on the 3 GB GTX 1060:

- the card is reserved for Ollama generation, where it is already the tightest
  constraint in the fleet;
- PyTorch does not guarantee bitwise-identical vectors across CPU and GPU, so
  mixing devices would make "the retrieval metrics must be identical across
  machines" untestable;
- the cost is one build per corpus, cached as `.npy`, not per query.

The embedding build is the slow part; query encoding is milliseconds.

## Index and cache

`IndexFlatIP` over L2-normalised vectors gives exact cosine search. At
24,816 × 384 float32 the vectors are ~36 MiB (the committed four-corpus target
of 31,939 passages is ~47 MiB), so an exact index is small and fast; there is
no k-means, no `nlist`/`nprobe`, and therefore none of FAISS's training
nondeterminism. A query is a single matrix-vector product.

The vector cache key is
`sha256(corpus texts) + model + revision + max_seq_length + normalisation + dtype`.
A key mismatch rebuilds; a match reuses `embeddings-<key>.npy` and rebuilds the
FAISS index from it (seconds). The index itself is not the cache: it is
derived. The benchmark writes `vectors.npy` and `index.faiss` per run; the
`make index` implementation will use this key under `data/index/`.

Whether the final pipeline keeps one combined index over all four corpora or
one index per domain is a separate decision, still in the map's fog. The
benchmark below uses one combined index because queries may target any domain.

## Measurements

### Environment

- Laptop B: Intel i7-6700HQ (4 cores / 8 threads), 16 GB RAM, Windows 10,
  CPU-only PyTorch, `OMP_NUM_THREADS=4`.
- Package versions: `torch 2.15.0+cpu`, `sentence-transformers 6.3.0`,
  `transformers 5.26.0`, `faiss-cpu 1.16.0`, `numpy 2.5.5`.
- Corpus: the Windows build of the pinned sources, **24,816 passages / 1,795
  documents** (Python 8,546, Docker 13,133, Git 3,137). PostgreSQL (7,122
  passages in the committed manifest) was not built on this machine: the
  DocBook `xsltproc` chunking step is pathological here (one chunk after
  several minutes, CPU-bound). That is a build-host limitation, not a corpus
  decision; the Linux build from #15 remains the four-corpus reference. Docker
  again produced 13,133 rather than 13,134 passages (same Hugo version, LF
  checkout), a one-passage platform difference.
- Index: one combined index over the three built corpora, `IndexFlatIP`,
  `d=384`, float32, L2-normalised.
- Run record: `runs/embedding-bench/sample5k/2026-12-06T22-17-06Z/manifest.json`
  (git-ignored); passages file SHA-256
  `c87e2ac45ac18b2c83cd006f2ccd97cf22dad64d9a5b7ee0df54f25cb59860ac`.

### Throughput and index

| Model | `max_seq` | Batch | Threads | Passages/s | Embed 24.8k (extrap.) | Index build | Index size (24.8k) | Query p50 | Query p95 |
|---|---|---|---|---|---|---|---|---|---|
| `bge-small-en-v1.5` | 512 | 32 | 4 | 6.70 | 61.7 min | 0.01 s | 36.4 MiB | 5.69 ms | 8.92 ms |
| `all-MiniLM-L6-v2` | 256 | 32 | 4 | 21.86 | 18.9 min | 0.01 s | 36.4 MiB | 5.69 ms | 8.92 ms |

Throughput is measured on a 4,964-passage stratified sample (every fifth
passage) of the 24,816 built passages; embed time and index size are
extrapolated to 24,816. Query latency is measured on a full-size synthetic
`IndexFlatIP` (24,816 × 384 float32, 200 queries); search time depends on the
index size and dimension, not on the vector values, and excludes query
encoding (milliseconds). At the committed 31,939-passage target, multiply embed
time and index size by 1.29 (both are linear in the passage count).

### Batch and thread sweep

Stratified sample of 497 passages (`--stride 50 --sample 500`), BGE only,
machine otherwise idle. One run per cell; differences of this size are within
run-to-run noise.

| Batch | `OMP_NUM_THREADS` | Passages/s |
|---|---|---|
| 32 | 4 | 7.11 |
| 64 | 4 | 6.85 |
| 128 | 4 | 6.42 |
| 64 | 8 | 6.76 |

Batch 32 and four threads are the committed defaults: the largest batch does
not help, and the eighth thread is hyperthreading, not a second physical core.

## Reproduce

```sh
# corpus first: see corpus/README.md
# drop --stride/--sample to embed the full corpus
OMP_NUM_THREADS=4 HF_HOME=.tools/hf-cache \
  .venv/bin/python scripts/embedding_benchmark.py \
    --passages corpus/out/passages.jsonl \
    --model bge-small-en-v1.5 --model all-MiniLM-L6-v2 \
    --stride 5 --sample 5000 \
    --batch-size 32 --out runs/embedding-bench/2026-12-06
```

The script writes one `run.json` per model and a `manifest.json` with the
corpus hash, question hash (when supplied), package versions and hardware.

## What is not settled here

- **Recall@10, nDCG@10, MRR@10 on the frozen dev/test sets.** The issue asks
  for them, but the labelled sets do not exist yet (#9 human set, #17
  generated set). A follow-up ticket runs the same script with `--questions`
  once both are frozen, and re-checks the query prefix. Until then the choice
  rests on the input window, published retrieval quality and measured cost.
- **Per-laptop throughput rows.** Laptop B is the slowest CPU and the measured
  floor; A and C rows are recorded when those machines build the same cache.
- **The chunker's token target.** About 11% of passages exceed 512 BGE tokens
  (22% on Python alone), so the 4-characters/token approximation under-counts
  code and technical prose. A tokenizer-aware target would change passage IDs
  and belongs to the chunk-size decision, not this pin.

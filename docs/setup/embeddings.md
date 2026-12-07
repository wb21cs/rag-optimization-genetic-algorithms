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
  checkout), a one-passage platform difference. The dev-set run below uses a
  later build of the same corpus that adds a partial PostgreSQL tree (26,923
  passages).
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

### Retrieval on the frozen dev sets

Run on 2026-12-07 against the built corpus and both frozen dev splits
(ticket #27). This is the measurement #8 could not make: the choice was pinned
on the input window and published quality, and now it is checked on labelled
questions.

**Inputs, all hashed and recorded in the run record:**

| Thing | Value |
|---|---|
| Corpus | `corpus/out/passages.jsonl`, 26,923 passages, SHA-256 `e53dd0f6a2084594f8674ba7ae9b608c01ebf3dbef24e415d886efc3cd5ba722` |
| Corpus composition | Docker 13,133 · Python 8,546 · Git 3,137 · PostgreSQL 2,107 (partial Windows build, see the note below) |
| Generated dev | `eval/generated.jsonl#split=dev`, 663 questions, SHA-256 `a8280d96dcb957cd8ba1a2819c157860592aab0a19b17c76d863d6a05a4fdfdf` |
| Human dev | `eval/questions.jsonl#split=dev`, 100 questions, SHA-256 `8b90615353a6ead2b76aab77eaadd06f8dde17fa2942c64799dc2d6a735de70d` |
| Index | one combined `IndexFlatIP`, `d=384`, 39.4 MiB, built per model |
| Run record | `runs/embedding-bench/frozen-dev/2026-12-07/manifest.json` (git-ignored) |

The script verifies each split's hash against its committed `.sha256` before
scoring and refuses to run on a mismatch; both matched.

**Results.** Every scorable question has exactly one gold passage (the support
span overlaps one chunk), so recall@10 is "gold in the top 10" and MAP@10 is
identically MRR@10; nDCG@10 is the fitness metric. Retrieved tokens are counted
with each model's own tokenizer, so compare the tokenizer-free character column
across models.

Generated dev, the GA screening set — **n = 533 of 663** scored:

| Model | `max_seq` | recall@5 | recall@10 | nDCG@10 | MRR@10 | retrieved chars | retrieved tokens |
|---|---|---|---|---|---|---|---|
| `bge-small-en-v1.5` | 512 | **0.811** | **0.878** | **0.738** | **0.693** | 11,437 | 2,992 |
| `all-MiniLM-L6-v2` | 256 | 0.767 | 0.827 | 0.666 | 0.614 | 10,456 | 2,715 |

Human dev, the finalist re-score set — **n = 100**:

| Model | `max_seq` | recall@5 | recall@10 | nDCG@10 | MRR@10 | retrieved chars | retrieved tokens |
|---|---|---|---|---|---|---|---|
| `bge-small-en-v1.5` | 512 | **0.810** | **0.850** | **0.700** | **0.651** | 10,974 | 2,872 |
| `all-MiniLM-L6-v2` | 256 | 0.690 | 0.770 | 0.593 | 0.536 | 10,180 | 2,612 |

nDCG@10 by domain (same runs):

| Split | Domain | n | `bge-small-en-v1.5` | `all-MiniLM-L6-v2` |
|---|---|---|---|---|
| generated | Docker | 124 | **0.703** | 0.617 |
| generated | Git | 89 | **0.760** | 0.712 |
| generated | PostgreSQL | 84 | **0.782** | 0.744 |
| generated | Python | 236 | **0.732** | 0.646 |
| human | Docker | 25 | **0.708** | 0.579 |
| human | Git | 25 | **0.671** | 0.636 |
| human | PostgreSQL | 25 | **0.773** | 0.600 |
| human | Python | 25 | **0.648** | 0.557 |

**The pin is confirmed; #8 is not reopened.** BGE leads on nDCG@10, MRR@10 and
recall@5 in all eight domain-by-split cells, and on nDCG@10 by +7.2 pp on the
generated dev set and +10.7 pp on the human dev set. MiniLM edges recall@10 on
two cells only (Git +1.1 pp and PostgreSQL +1.2 pp, generated split) while
ranking worse; the human set shows no such exception. The window is the
mechanism: at 512 tokens BGE truncates 11.0% of passages, at 256 tokens MiniLM
truncates 40.9%.

The cost side does not change the answer. BGE retrieves ~9% more characters
(11,437 vs 10,456 on generated dev), which under the frozen penalty of
`0.01 × retrieved_tokens/1000` is worth about 0.003 nDCG — two orders of
magnitude below the 0.07–0.11 nDCG gap it buys. Query latency is identical
within noise (p50 5.38 ms, p95 5.91 ms for both) because the search is
index-bound, not model-bound; the model only changes the one-off build.

Two facts the GA inherits from this table:

- At `k = 10` the mean retrieved context is 2,612–2,992 tokens, above the
  2,000-token guard in the eval spec. The guard must be applied to the rendered
  context at the genome's own `k`, which the map already expects to sit at 3–8
  chunks; it is not a reason to reject the embedding.
- BGE's build is the slow part: 26,923 passages at ~6.8 passages/s, about 66
  minutes on Laptop B, versus 18.9 minutes for MiniLM (23.8 passages/s). It is
  paid once per corpus and cached, so it does not enter the fitness landscape.

**PostgreSQL is partial on this host.** The Windows build has 2,107 of the
7,122 PostgreSQL passages in the committed manifest (the DocBook chunking step
is pathological here). Consequently 130 of the 663 generated-dev questions have
no gold passage in the index — 128 whose section is absent and 2 whose support
span falls between chunks — and are excluded from scoring, leaving n = 533.
All 100 human-dev questions resolve. This does not bias the model comparison,
which is computed over the same index for both candidates, but the absolute
numbers are for a 26,923-passage corpus, not the 31,939-passage four-corpus
reference. A Linux re-run reproduces them on the full corpus.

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

The dev-set run (full corpus, both frozen splits, one embed per model):

```sh
OMP_NUM_THREADS=4 HF_HOME=.tools/hf-cache \
  .venv/bin/python scripts/embedding_benchmark.py \
    --passages corpus/out/passages.jsonl \
    --questions eval/generated.jsonl --questions eval/questions.jsonl \
    --batch-size 32 --threads 4 \
    --out runs/embedding-bench/frozen-dev --stamp 2026-12-07
```

`--questions` is repeatable and `--split` picks the split scored (default
`dev`); each split's hash is checked against its `.sha256` sidecar before
scoring. Passage vectors are checkpointed every 1,000 passages, so re-running
the same command with the same `--stamp` resumes an interrupted build instead of
re-embedding the corpus.

The script writes one `run.json` per model and a `manifest.json` with the
corpus hash, question hashes (whole file and split), package versions and
hardware.

## What is not settled here

- **Per-laptop throughput rows.** Laptop B is the slowest CPU and the measured
  floor; A and C rows are recorded when those machines build the same cache.
- **The chunker's token target.** About 11% of passages exceed 512 BGE tokens
  (22% on Python alone), so the 4-characters/token approximation under-counts
  code and technical prose. A tokenizer-aware target would change passage IDs
  and belongs to the chunk-size decision, not this pin.
- **The absolute dev-set numbers on the full four-corpus build.** They were
  measured on a 26,923-passage Windows build with a partial PostgreSQL corpus
  (see above). The model comparison holds, but the Linux build should reproduce
  the table at 31,939 passages before any of these values is quoted in the
  report.

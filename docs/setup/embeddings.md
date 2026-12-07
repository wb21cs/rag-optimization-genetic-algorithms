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
| `OMP_NUM_THREADS` | 4 (Laptop B's physical cores; used on both laptops for comparability), recorded in the run record |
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
and code tokenise denser than 4 characters/token. Over the **31,939 passages**
of the committed four-corpus build, the BGE tokenizer sees:

| Statistic | Value |
|---|---|
| Mean tokens per passage | 239.8 |
| p50 | 183 |
| p95 | 567 |
| p99 | 685 |
| Maximum | 1,182 |
| Passages longer than 512 tokens | 3,326 (10.4%) |
| Passages longer than 256 tokens | 13,018 (40.8%) |

`bge-small-en-v1.5` truncates at 512; `all-MiniLM-L6-v2` truncates at **256**,
so MiniLM cannot see the tail of 41% of the corpus. BGE also has the
better published retrieval score: its model card reports **51.68** average
nDCG@10 over MTEB's 15 retrieval datasets
([model card](https://huggingface.co/BAAI/bge-small-en-v1.5)). MiniLM's card
publishes no retrieval number; Sentence-Transformers describes it as "5 times
faster and still offers good quality"
([SBERT docs](https://sbert.net/docs/sentence_transformer/pretrained_models.html)).

The 256-token ceiling is a corpus-level handicap, not a tuning detail: the
model literally cannot embed the second half of 41% of passages. BGE wins on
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
31,939 × 384 float32 the vectors are 46.79 MiB (measured), so an exact index is
small and fast; there is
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

- Throughput rows: Laptop B, Intel i7-6700HQ (4 cores / 8 threads), 16 GB RAM,
  Windows 10, CPU-only PyTorch, `OMP_NUM_THREADS=4`.
- Dev-set retrieval rows: Laptop A, AMD Ryzen 7 4800H (8 cores / 16 threads),
  16 GB RAM, Linux, `OMP_NUM_THREADS=4`, CPU device forced (`torch` reports the
  RTX 3050 Ti as available, but the benchmark does not use it).
- Package versions: `torch 2.15.0`, `sentence-transformers 6.3.0`,
  `transformers 5.26.0`, `faiss-cpu 1.16.0`, `numpy 2.5.5`.
- Corpus: the full Linux build of the four pinned sources, **31,939 passages /
  2,927 documents** (Python 8,546, Docker 13,134, PostgreSQL 7,122, Git 3,137).
  This is the committed reference. The earlier Windows build had 24,816
  passages / 1,795 documents because the PostgreSQL DocBook build did not
  complete there; its sample throughput numbers are kept below.
- Index: one combined index over all four corpora, `IndexFlatIP`, `d=384`,
  float32, L2-normalised.
- Run records:
  `runs/embedding-bench/sample5k/2026-12-06T22-17-06Z/manifest.json` for the
  sample throughput and
  `runs/embedding-bench/frozen-dev-linux/2026-12-07/manifest.json` for the dev
  sets (git-ignored); the latter's passages file SHA-256 is
  `4a44b7bc38973a19bd1c1e4113e1e06f81d3c93e46f20f376f635ab549379cb7`, and the
  script's canonical corpus hash is
  `626cc4fa85c10424960bfdc62080a4cc42c30a22f8f0738838002dc06afefaf1`.

### Throughput and index

| Model | `max_seq` | Batch | Threads | Passages/s | Embed 24.8k (extrap.) | Index build | Index size (24.8k) | Query p50 | Query p95 |
|---|---|---|---|---|---|---|---|---|---|
| `bge-small-en-v1.5` | 512 | 32 | 4 | 6.70 | 61.7 min | 0.01 s | 36.4 MiB | 5.69 ms | 8.92 ms |
| `all-MiniLM-L6-v2` | 256 | 32 | 4 | 21.86 | 18.9 min | 0.01 s | 36.4 MiB | 5.69 ms | 8.92 ms |

Throughput is measured on a 4,964-passage stratified sample (every fifth
passage) of the 24,816 Windows-built passages; embed time and index size are
extrapolated to 24,816. Query latency is measured on a full-size synthetic
`IndexFlatIP` (24,816 × 384 float32, 200 queries); search time depends on the
index size and dimension, not on the vector values, and excludes query
encoding (milliseconds). The full-corpus Linux run below measured BGE directly
on all 31,939 passages: **11.91 passages/s (44.7 min)** and a **46.79 MiB**
index, on Laptop A. Both scale linearly with the passage count.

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

Run on 2026-12-07 against the full four-corpus Linux build and both frozen dev
splits (ticket #37). #27 could only make this measurement on the Windows build
with a partial PostgreSQL tree; this run reproduces the generated-dev table at
the committed 31,939 passages and closes the absolute-value caveat.

**Inputs, all hashed and recorded in the run record:**

| Thing | Value |
|---|---|
| Corpus | `corpus/out/passages.jsonl`, 31,939 passages, file SHA-256 `4a44b7bc38973a19bd1c1e4113e1e06f81d3c93e46f20f376f635ab549379cb7`, canonical corpus SHA-256 `626cc4fa85c10424960bfdc62080a4cc42c30a22f8f0738838002dc06afefaf1` |
| Corpus composition | Python 8,546 · Docker 13,134 · PostgreSQL 7,122 · Git 3,137 |
| Generated dev | `eval/generated.jsonl#split=dev`, 663 questions, SHA-256 `a8280d96dcb957cd8ba1a2819c157860592aab0a19b17c76d863d6a05a4fdfdf` |
| Human dev | `eval/questions.jsonl#split=dev`, 100 questions, SHA-256 `8b90615353a6ead2b76aab77eaadd06f8dde17fa2942c64799dc2d6a735de70d` — 99 scored, see the note below |
| Index | one combined `IndexFlatIP`, `d=384`, 46.79 MiB, built per model |
| Machine | Laptop A, Ryzen 7 4800H, 16 GB, Linux, CPU float32 |
| Run record | `runs/embedding-bench/frozen-dev-linux/2026-12-07/manifest.json` (git-ignored) |

The script verifies each split's hash against its committed `.sha256` before
scoring and refuses to run on a mismatch; both matched.

**Results.** Every scorable question has exactly one gold passage (the support
span overlaps one chunk), so recall@10 is "gold in the top 10" and MAP@10 is
identically MRR@10; nDCG@10 is the fitness metric. Retrieved tokens are counted
with each model's own tokenizer, so compare the tokenizer-free character column
across models.

Generated dev, the GA screening set — **n = 663 of 663** scored:

| Model | `max_seq` | recall@5 | recall@10 | nDCG@10 | MRR@10 | retrieved chars | retrieved tokens |
|---|---|---|---|---|---|---|---|
| `bge-small-en-v1.5` | 512 | **0.815** | **0.881** | **0.745** | **0.702** | 11,268 | 2,909 |
| `all-MiniLM-L6-v2` | 256 | 0.759 | 0.833 | 0.667 | 0.614 | 10,133 | 2,599 |

Human dev, the finalist re-score set — **n = 99 of 100** scored:

| Model | `max_seq` | recall@5 | recall@10 | nDCG@10 | MRR@10 | retrieved chars | retrieved tokens |
|---|---|---|---|---|---|---|---|
| `bge-small-en-v1.5` | 512 | **0.788** | **0.828** | **0.688** | **0.642** | 10,994 | 2,852 |
| `all-MiniLM-L6-v2` | 256 | 0.657 | 0.748 | 0.572 | 0.516 | 9,941 | 2,544 |

nDCG@10 by domain (same runs):

| Split | Domain | n | `bge-small-en-v1.5` | `all-MiniLM-L6-v2` |
|---|---|---|---|---|
| generated | Docker | 124 | **0.703** | 0.617 |
| generated | Git | 89 | **0.756** | 0.711 |
| generated | PostgreSQL | 214 | **0.782** | 0.703 |
| generated | Python | 236 | **0.730** | 0.644 |
| human | Docker | 25 | **0.708** | 0.579 |
| human | Git | 25 | **0.671** | 0.616 |
| human | PostgreSQL | 24 | **0.737** | 0.549 |
| human | Python | 25 | **0.636** | 0.542 |

**The pin is confirmed; #8 is not reopened.** BGE leads on nDCG@10, MRR@10 and
recall@5 in all eight domain-by-split cells, and on nDCG@10 by +7.8 pp on the
663-question generated dev set and +11.6 pp on the 99 scorable human-dev
questions. MiniLM edges recall@10 on one cell only (generated Git, +1.1 pp)
while ranking worse; the human set shows no such exception. The window is the
mechanism: at 512 tokens BGE truncates 10.4% of passages, at 256 tokens MiniLM
truncates 40.8%.

The cost side does not change the answer. BGE retrieves 11.2% more characters
(11,268 vs 10,133 on generated dev), which under the frozen penalty of
`0.01 × retrieved_tokens/1000` is worth about 0.003 nDCG — two orders of
magnitude below the 0.078 nDCG gap it buys. Query latency is single-digit
milliseconds for both (BGE p50 2.41 / p95 2.52 ms; MiniLM 2.66 / 3.24 ms)
because the search is index-bound, not model-bound; the model only changes the
one-off build.

Two facts the GA inherits from this table:

- At `k = 10` the mean retrieved context is 2,544–2,909 tokens, above the
  2,000-token guard in the eval spec. The guard must be applied to the rendered
  context at the genome's own `k`, which the map already expects to sit at 3–8
  chunks; it is not a reason to reject the embedding.
- BGE's build is the slow part: 31,939 passages at 11.91 passages/s, about 45
  minutes on Laptop A, versus roughly a third of that for MiniLM. It is paid
  once per corpus and cached, so it does not enter the fitness landscape.

**The generated table reproduces; one human question is dropped.** On the Linux
reference build `human_eval.py validate` reports
`hum-pg-00000013: span_outside_section`: the question asks about the
`idx_tup_read` / `idx_tup_fetch` note (`postgres/monitoring-stats#note-5`, at
`[82746, 83144]`), but its frozen support span `[59019, 59175]` falls inside
the neighbouring `pg_stat_ssl` section. The span was valid on the host where
the human set was authored, so this is corpus-build drift, not a bad question.
The script drops and counts the question; both models score on the same index,
so the comparison holds, but the human table's absolute values are for 99
questions and are not directly comparable with the Windows 100-question table.
Tracked in #38.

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
    --out runs/embedding-bench/frozen-dev-linux --stamp 2026-12-07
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
  floor; Laptop A's full-corpus BGE row is above (11.91 passages/s); the M2 row
  is still pending.
- **The chunker's token target.** About 10% of passages exceed 512 BGE tokens
  (22% on Python alone), so the 4-characters/token approximation under-counts
  code and technical prose. A tokenizer-aware target would change passage IDs
  and belongs to the chunk-size decision, not this pin.
- **The human dev set's one stale span.** `hum-pg-00000013` no longer resolves
  against the Linux reference, leaving the human table at n = 99. Tracked in
  #38; until it is repaired and the set re-frozen, quote the human table at
  n = 99 or not at all.

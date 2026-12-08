# 0002: GA schema for the first run

- Status: accepted
- Date: 2026-12-07

## Context

[#41](https://github.com/wb21cs/rag-optimization-genetic-algorithms/issues/41)
resolved the GA schema that [ADR 0001](0001-evaluation-protocol.md) left open:
what the first official run varies, how chunking and the index are fixed, how
scores are cached, the search budget, and the baseline. ADR 0001 remains the
evaluation protocol; this ADR does not change its fitness, guards or splits. It
adds the GA schema to the run manifest as additional fields; ADR 0001's
required fields and rules are unchanged.

The inputs are the 512/0 build of the four technical corpora (31,939 passages
across 2,927 documents) and the frozen splits: 663 generated-dev and 222
generated-test questions, 100 human-dev and 50 human-test questions.
`corpus/out/` is built locally and never committed.

The constraints are:

- every genome must be scorable on one laptop without re-embedding the corpus
  per genome;
- each chunk size needs its own embedding pass, so chunking cannot be varied
  cheaply inside the search;
- the first official run must produce a real, reproducible result before the
  morning deadline; the report is a separate deliverable
  ([#45](https://github.com/wb21cs/rag-optimization-genetic-algorithms/issues/45)).

The alternatives were a grid over the same retrieval genes, which would not
exercise the GA, and a larger genome with chunking and reranking, which needs
more embedding passes and operators than the deadline allows.

## Decision

### Genome (retrieval only)

| Gene | Domain | Meaning |
|---|---|---|
| `top_k` | integers 5..10 | passages requested for the prompt |
| `candidate_depth` | {10, 20, 50, 100} | candidates per retriever before fusion |
| `alpha` | [0, 1], 4 decimal places | fusion weight (dense weight in RRF); 1 = dense only, 0 = lexical only |

Fixed for this run: chunking 512/0, RRF constant 60, prompt `rag_v1`, the Qwen
tokenizer pin, and the sampler settings in `config/pipeline/baseline.toml`.
`top_k` is a request: the renderer may drop whole passages to satisfy the
2000-token context cap, and ADR 0001 scores what survives.

The GA runner must enforce these domains. The general pipeline loader also
serves demo configs, so it does not impose the GA bounds on every TOML file.

No reranker, query expansion, MMR or weight training enters the genome. Those
are future work and are reported as limitations, not results. The genome is
deliberately small: the first run is a real end-to-end result, not a
hyperparameter sweep.

### Chunk execution and index

The first run fixes chunk size 512 and overlap 0. One combined `IndexFlatIP`
over all four corpora is built from `corpus/out/passages.jsonl` into
`data/index/512/`: L2-normalised BGE-small-en-v1.5 at the pinned revision,
dimension 384, float32. One combined index is used because a question may
target any corpus; no per-domain routing is introduced. Every genome uses this
index; there is no index-selection gene.

Chunk size and overlap are not genes in this run. Each alternative size needs a
separate embedding pass and a separate index, so extending the genome is
deferred to a later ADR. The first run prioritises a reproducible end-to-end
result over a chunk grid.

Dense top-100 and BM25 top-100 are precomputed once per split. A genome
evaluation only fuses the precomputed lists and renders the prompt; it never
re-embeds the corpus. Candidate depth is at most 100, so the precomputed lists
cover every genome.

### Index and cache keys

The index key is the SHA-256 of the canonical JSON of the corpus hash, the
chunk configuration, the embedding pin (model, revision, `max_seq_length`,
normalisation, dtype), and the index type/metric. The index manifest's
`index_key` is the cache key: a match reuses `data/index/512/`; a mismatch
rebuilds it.

The genome cache key is the SHA-256 of the canonical JSON of the genome, the
index key, the prompt hash and the split hash. A cache hit returns the stored
metrics and `retrieval_sha256`; a miss evaluates the genome. The genome ID is
the first 12 hex characters of the SHA-256 of the canonical genome JSON.

The cache is an optimisation, not a result. Every reported genome must be
reproducible from the run record and the pinned inputs, and a cache hit must
reproduce the same metrics and `retrieval_sha256` as a fresh evaluation.

### Search

| Budget | Population | Generations | Maximum evaluations | When |
|---|---|---|---|---|
| Default | 30 | 15 | 450 | always available |
| Extended | 40 | 20 | 800 | only if the 512 index and the ADR 0001 scorer are green before the official run starts |

The budget is pre-registered and chosen before the official run starts. A
longer run is never chosen after seeing which budget looked better. Generation
0 is the initial population; 15 (or 20) generations total, so the maxima count
genome evaluations.

Operators:

- selection: tournament `k = 3`, highest fitness wins, tie-break on genome ID;
- crossover: uniform at rate 0.8; otherwise clone a parent;
- mutation: 0.1 per gene; a mutated `top_k` steps by ±1 within 5..10,
  `candidate_depth` is resampled from its set, and `alpha` is jittered by a
  Gaussian with σ = 0.15, clipped to [0, 1] and rounded to 4 decimal places;
- elitism: the two fittest genomes carry over unchanged;
- search seed: `20261207`;
- duplicates: reject and redraw by genome hash, so a genome is evaluated at most
  once per run;
- the baseline genome is seeded into generation 0.

Tournament selection, uniform crossover and a low per-gene mutation rate keep
selection pressure moderate on a three-gene genome; elitism preserves the best
two and dedup avoids wasting evaluations. These are cheap, standard choices for
a small discrete/continuous space.

### Baseline

`config/pipeline/baseline.toml` (tag `baseline`) fixes chunk 512/0,
`top_k = 10`, `candidate_depth = 100` and `alpha = 1.0` (dense only). It is
scored once per dev split under ADR 0001 — post-render, with Qwen context
tokens. The canonical score is the clean run whose `config_sha256` matches the
committed file, and the baseline is never replaced after seeing a result. The
finalist gate uses the generated-dev `recall@5`; the report
([#45](https://github.com/wb21cs/rag-optimization-genetic-algorithms/issues/45))
reports the baseline next to the winner. The earlier pre-render / BGE-token
table (#37) is not the guard baseline.

### Split discipline

ADR 0001 owns the splits. For the GA:

- fitness is the generated-dev mean only;
- human dev is used only to re-score the top 10 finalists;
- test splits are never scored during the search; the winner is scored once on
  human test and generated test, and the event enters `eval/test-runs.jsonl`;
- no test score is printed or used for selection.

### Deferred

- Chunk size and overlap as genes: each needs its own embedding pass and index
  key; a later ADR can add an index-selection gene.
- Reranking, query expansion and MMR: future work, reported as limitations.

## Consequences

- The search space is small enough to converge within the budget. More genomes
  add selection bias faster than they add search.
- The baseline and schema are frozen for the official run. Changing a gene,
  bound, operator, budget or the baseline requires a new ADR that supersedes
  this one.
- The official run must be clean (`dirty: false`) and record the schema in its
  manifest; only then is it reportable.
- The genome cache makes repeated evaluations cheap but cannot change results:
  its key is pinned to the genome, index, prompt and split. The protocol
  constants stay frozen by ADR 0001; changing them requires a new ADR and a new
  run, not a cache hit.
- The report ([#45](https://github.com/wb21cs/rag-optimization-genetic-algorithms/issues/45))
  draws the baseline, learning curve, finalists and winner from the run record
  and ledger; it does not re-score test.

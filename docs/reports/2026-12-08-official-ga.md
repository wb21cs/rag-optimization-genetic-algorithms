# Official GA run: 2026-12-08

First official ADR 0002 run for issue #43. It produced the committed
[`config/pipeline/winner.toml`](../../config/pipeline/winner.toml) and the first
entry in [`eval/test-runs.jsonl`](../../eval/test-runs.jsonl).

## Run identity

| Field | Value |
|---|---|
| Run ID | `2026-12-08T04-30-46-958461Z` |
| Code commit | `4ba8bfd` (`perf(ga): batch prompt scoring and fast BM25`) |
| Artifacts commit | `046b9bf` |
| Command | `make ga ARGS="--budget extended"` |
| Budget | 40 population x 20 generations, seed `20261207` |
| Unique genomes | 341 (deduplicated) |
| Wall time | 1065.8 s (~17.8 min) |
| Tree | clean (`dirty=false`) |

## Baseline

The run exactly reproduces the pre-registered guard baseline.

| Split | nDCG@10 | recall@5 | Context tokens | Fitness |
|---|---:|---:|---:|---:|
| generated dev | 0.731011 | 0.812971 | 1763.29 | 0.713378 |
| human dev | 0.677398 | 0.780000 | 1734.93 | 0.660049 |

Guard: `recall@5 >= 0.802971`. All 341 evaluated genomes passed.

## Winner

Genome `27fdcd990542` (generation 1): `top_k=8`, `candidate_depth=100`,
`alpha=0.4012`.

| Split | nDCG@10 | recall@5 | Context tokens | Fitness |
|---|---:|---:|---:|---:|
| generated dev | 0.789122 | 0.882353 | 1765.261 | 0.771469 |
| human dev | 0.784473 | 0.860000 | 1776.030 | 0.766713 |
| generated test | 0.800399 | 0.905405 | 1765.797 | 0.782741 |
| human test | 0.776186 | 0.860000 | 1774.780 | 0.758438 |

The test splits were scored once, after selection. The ledger entry records the
same run ID, genome ID, split hashes and code commit.

## Artifacts

Local (gitignored) run directory:

```text
runs/ga/2026-12-08T04-30-46-958461Z/
├── manifest.json
├── genomes.jsonl
├── learning-curve.json
└── learning-curve.svg
```

Committed artifacts:

- `config/pipeline/winner.toml`
- `eval/test-runs.jsonl`

## Reproducibility

A second 40x20 run with the same seed and inputs (`--skip-test`) reproduced the
same genome order, per-genome `retrieval_sha256`, fitness and token counts for
all 341 genomes, and an identical learning curve. Second run:
`/tmp/opencode/repro/2026-12-08T04-50-54-235347Z` at clean commit `046b9bf`.

Dev-only reproduction command (does not touch the one-shot test ledger):

```bash
make ga ARGS="--budget extended --skip-test --out /tmp/ga-repro"
```

## Performance

The first single-threaded version was projected at ~2 hours. Two exact
optimizations brought the official run down to ~18 minutes:

- Batched context token counting with `encode_batch`: 12.1 s -> 2.1 s per genome
  (5.8x), byte-for-byte equal to the old per-question render path.
- Inverted-posting BM25: ~37x faster split precompute, exact against
  `rank_bm25.BM25Okapi.get_scores`, including duplicate query terms and ties.

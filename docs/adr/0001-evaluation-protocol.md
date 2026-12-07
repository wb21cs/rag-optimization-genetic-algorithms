# 0001: Evaluation protocol

- Status: accepted
- Date: 2026-12-07

## Context

The GA must be judged on numbers nobody can quietly change mid-experiment.
[#5](https://github.com/wb21cs/rag-optimization-genetic-algorithms/issues/5)
fixed the two-tier design — generated screening, human selection, one-shot test —
and
[#10](https://github.com/wb21cs/rag-optimization-genetic-algorithms/issues/10)
was opened to freeze the rest: the fitness scalar, the guards, split and hash
discipline, the run record, and the reporting rules. The evidence base is
`docs/research/eval-metrics-and-reproducibility.md`.

The inputs now exist. `eval/questions.jsonl` holds 150 human questions (100 dev
/ 50 test). `eval/generated.jsonl` holds 885 generated questions (663 dev / 222
test). Both files are frozen and hashed. `config/models.toml` pins the models,
`config/prompts/rag_v1.toml` pins the prompt and the 2000-token context budget,
and #25 landed the Qwen3 token counter the metrics use.

Evaluation is retrieval-level by construction: the GA varies pipeline config
only, no weights are trained, and no LLM judge enters fitness.

## Decision

### Stages

| Stage | Split | n | Used for |
|---|---|---|---|
| Screening | generated dev | 663 | GA fitness only |
| Selection | human dev | 100 | top 10 finalists re-scored; winner chosen |
| Headline test | human test | 50 | winner, scored once |
| Gap diagnostic | generated test | 222 | same winner, scored once |

The GA sees the generated dev split only. Human dev is invisible inside the GA
loop and used only to re-score finalists. Test splits are never scored during
the GA.

Every question counts once. There is no weighting by domain, difficulty, or
number of gold passages, and scores from different splits are never mixed into
one fitness.

### Gold labels and the scoring set

- Gold label = section ID + support span. A retrieved passage is relevant when
  it belongs to the gold section and its character range overlaps the support
  span. Each question has one gold span.
- The scoring set is the passages that survive prompt rendering:
  `used_passage_ids`, in rank order. A passage dropped to satisfy the
  2000-token context budget is not retrieved for scoring.
- Binary gains. Per question, `nDCG@10 = 1 / log2(rank + 1)` for the first
  overlapping passage, and `0` when no overlapping passage survives in the top
  10. `IDCG@10 = 1`.
- `recall@5(q) = 1` iff an overlapping passage survives in the top 5.
- `retrieved_tokens(q)` is the Qwen3 token count of the rendered context block —
  numbers, titles, passage IDs and whitespace included — using the tokenizer pin
  in `config/models.toml` and the counter from #25.

### Fitness

```
fitness(g) = mean_q nDCG@10(q) − 0.01 · mean_q retrieved_tokens(q) / 1000
```

Frozen: λ = 0.01, metric k = 10, binary gains, generated dev during the search.
The same formula scores finalists on human dev.

### Guards

- **Finalist gate:** generated-dev `recall@5` ≥ the same split's baseline
  `recall@5` − 1 pp.
- **Context cap:** 2000 tokens is a renderer invariant from
  `config/prompts/rag_v1.toml`, asserted on every render. It is not a genome
  gate: the renderer drops whole passages to satisfy it and the score is
  computed after the drop.

### Baseline

`config/pipeline/baseline.toml`, tagged `baseline` and frozen with the GA-schema
ticket before the first GA run. It is scored once per split (generated dev,
human dev) at protocol start, never re-scored, and reported alongside. Guards
use the baseline from the same split. The baseline is not scored on test.

### Finalists and winner

- Finalists are the top 10 by generated-dev fitness among genomes that pass the
  finalist gate. With fewer than 10 passers, all passers are finalists; with no
  passers, the run reports a constraint failure and produces no winner.
- The winner is the finalist with the highest human-dev fitness. Ties break on
  generated-dev fitness, then on genome ID (lexicographic).
- All 10 finalists are reported with both scores.

### Test discipline

- Only the winner is scored on human test and generated test, once each.
- The scoring event is recorded in the committed ledger `eval/test-runs.jsonl`:
  protocol version, human-test hash, generated-test hash, winner ID, git sha,
  timestamp. `make eval-test WINNER=<id>` scores both splits and refuses when a
  line already exists for those question hashes. `--rerun-reason` records an
  explicit exception.
- No test score is printed or used during the GA, and no A/B is run on test.

### Splits and hashes

- `eval/questions.jsonl` + `eval/questions.sha256` and `eval/generated.jsonl` +
  `eval/generated.sha256`; both frozen before GA code.
- The full-file hash is the SHA-256 of the committed bytes (UTF-8, LF;
  `.gitattributes` pins `eval/*.jsonl` to `eol=lf`).
- The per-split hash is the SHA-256 of the canonical JSONL serialisation of that
  split's rows in file order: `json.dumps(..., ensure_ascii=False,
  sort_keys=True, separators=(",", ":"))`, one LF per row.
- `make eval` verifies the full-file hash and the hash of every split it scores,
  and refuses on mismatch.

### Frozen configuration

- `config/eval.toml` holds the protocol constants: protocol version, fitness
  k and λ, guard k and tolerance, finalist count, bootstrap method/level/
  resamples/seed, report rounding and overfit threshold, test-ledger path.
- Every run manifest records `protocol_version` and `eval_config_sha256`.
- Changing a constant requires a new ADR that supersedes this one.
- Model, prompt and tokenizer pins stay in `config/models.toml` and
  `config/prompts/rag_v1.toml`; they are recorded, not duplicated.

### Run record

`runs/<run_id>/manifest.json` once per run, plus `runs/<run_id>/genomes.jsonl`
with one object per evaluated genome. Required manifest fields:

- `run_id`, timestamps, `protocol_version`, `eval_config_sha256`;
- `git_sha` + `dirty`, Python version, `uv.lock` hash, package versions, Ollama
  version;
- model tags and digests, sampler params (`temperature`, `seed`, `top_k`,
  `top_p`, `min_p`, `repeat_penalty`, `num_ctx`, `num_predict`,
  `num_parallel`);
- embedding model/revision/dimension/`max_seq_length`/normalisation/device/
  batch; index type and params;
- corpus hash; question full-file and split hashes; `prompt_id` +
  `prompt_sha256`; tokenizer model/revision;
- hardware (machine label, CPU, RAM, GPU, driver, OS);
- metrics, N per split, K genomes evaluated, bootstrap method/level/resamples/
  seed, guard results;
- `retrieval_sha256`: SHA-256 over the per-question ordered passage IDs, for
  cross-machine equality.

Each genome line carries `genome_id`, generation, config, per-split metrics and
guard pass/fail, `retrieval_sha256`, machine-specific latency and tokens/sec,
and an answer-output hash when answer-level sanity is run.

Records are validated on write. `dirty: true` runs are allowed for exploration
but are never reportable; only clean-git-sha runs enter a report.

### Reporting

- Means (`nDCG@10`, retrieved tokens): percentile bootstrap 95% CI, 10,000
  resamples of questions, seed 20261204.
- Proportions (`recall@5`, `recall@10`/hit@10, audit rates): Wilson 95% CI.
- A/B: paired bootstrap over question-level differences with the same resamples
  and seed; report Δ + 95% CI, significant iff the CI excludes 0. No p-value.
  A/B runs on dev splits only.
- Headline: the winner's human-test mean nDCG + CI, `recall@5` + Wilson CI, N,
  split, K genomes, and all 10 finalists with generated-dev and human-dev
  scores.
- The dev−test gap is reported. A gap of ≥ 5 pp flags the result as overfit
  instead of presenting the dev number as the result.
- The generated-vs-human delta is reported as two means and their difference,
  descriptive only: the question sets differ, so no CI or significance claim.
- Round to 2 decimals.
- Audit status comes from `eval/generation-manifest.json`; it is currently
  `audit: null` (#17 closed not planned), and the report must say so rather than
  claim audit pass rates. The human set's verification (author-of-record,
  cross-check waived) is recorded as a limitation.

### Cross-machine rules

- Retrieval metrics and `retrieval_sha256` must be identical for the same index
  and genome across machines. A mismatch is a defect and invalidates the run; it
  is never reported as hardware variance.
- Answer text, latency, tokens/sec and load time are recorded per machine and
  never pooled. No cross-machine answer-text equality is claimed.
- Answer-level sanity (HHEM-2.1-Open on 30 stratified questions plus a manual
  spot check), if run, happens on one machine — the M2 demo stack — and is
  labelled as such. It is never fitness.

## Consequences

- `ragopt-eval` must implement hash verification, the post-render scoring set,
  the baseline gate, the test ledger and run-record validation before any GA
  result is reportable.
- The baseline values and the GA schema are not fixed here; they remain fog
  until the GA-schema ticket. No GA run is valid until
  `config/pipeline/baseline.toml` exists.
- The generated set is unaudited and the human test is n = 50 (≈ ±12 pp), with
  selection optimism still present. These are recorded limitations, not hidden.
- Test scoring becomes a git-visible event; a second look requires an explicit,
  recorded exception.
- The ADR is immutable once merged. Any change to the constants or the rules
  requires a new ADR that supersedes 0001.

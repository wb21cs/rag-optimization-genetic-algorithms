# Generated evaluation questions

Synthetic dev/test questions generated from the pinned corpus, per the
[#5 decision](https://github.com/wb21cs/rag-optimization-genetic-algorithms/issues/5)
and the [#17 ticket](https://github.com/wb21cs/rag-optimization-genetic-algorithms/issues/17).

The human-written set (#9, `eval/questions.jsonl`) lives beside this one. The GA
screens on the generated dev split; the human dev split re-scores finalists and
the human test split scores the winner once.

## Runbook

Everything is driven by `scripts/generate-wizard.sh`, which walks through the
Groq key, pilot, main batch, finalization and audit handoff. The equivalent
make targets are:

| Step | Command | Output |
|---|---|---|
| Pilot (50 sections) | `make pilot` | `data/generation/pilot-ledger.jsonl` |
| Main (1,000-section plan) | `make generate` | `data/generation/main-plan.jsonl`, `main-ledger.jsonl` |
| Top-up (only if short) | `uv run python scripts/generate_questions.py topup --batches 40` | `data/generation/topup-ledger.jsonl` |
| Finalize | `make generate-finalize` | `eval/generated.jsonl`, hashes, manifest |
| Freeze after #9 | `make generate-finalize HUMAN_SET=eval/questions.jsonl` | re-hashed, frozen |
| Audit sheet | `make audit-sample` | `data/generation/review-sheet.jsonl` |
| Audit report | `make audit-report` | merged into `eval/generation-manifest.json` |

`GROQ_API_KEY` comes from the git-ignored `.env`. The generator is stdlib-only;
`finalize` uses the project environment for `sentence-transformers`.

`main` refuses to start until the 50-section pilot is complete, then freezes the
1,000-section sample in `data/generation/main-plan.jsonl`. `finalize` only uses
attempts from that plan; any off-plan attempts are ignored. The manifest's
`plan` block records the plan size, attempted/missing sections and ignored
attempts.

Groq's free tier is 8K tokens/minute and 200K tokens/day. The full
1,000-attempt batch needs roughly 2–3 days. Minute limits retry; a daily limit
stops the run cleanly and the next run resumes from the ledger once the cap
frees up. Upgrade the Groq plan to finish in one sitting.

### Audit

Two reviewers (@S4afou + @Inesaini) label a stratified 5% sample (at least 50
questions) independently:

```sh
python3 scripts/audit_questions.py review --reviewer "Your Name"
```

Labels are `answerable` / `leaky` / `ambiguous`. The report records per-class
rates, raw agreement and Cohen's κ, and the manifest fails its target flag when
answerable < 90% or leaky ≥ 5%.

If the audit misses, fix the prompt or filters and regenerate from a clean
ledger. Never hand-clean accepted questions: the ledger is the provenance.

## Pipeline

- **Model:** `openai/gpt-oss-120b` on Groq's free tier, one passage per request;
  minute limits retry with `Retry-After`; daily limits stop immediately and
  resume from the ledger once the cap frees up.
- **Sampling:** one passage per section, 60–450 words, at most half code;
  domain attempts follow corpus size (Python 350 / PostgreSQL 320 / Docker 190 /
  Git 140 out of 1,000). The 50 pilot sections are excluded from the main batch.
- **Prompt:** user-style, no heading reuse, at most four consecutive copied
  words, answers from the passage alone, JSON `{question, quote}`. The prompt
  hash and version are recorded in the manifest.
- **Filters:** 6–40 words; a real question mark; no prompt artifacts; no 8-gram
  overlap with the passage; no heading reuse; the quote must sit in the passage
  at ≥ 95% token match with at least 8 words; cosine > 0.95 near-duplicates are
  dropped. Dedupe uses `sentence-transformers/all-MiniLM-L6-v2` as a temporary
  model until #8 pins the retrieval embedding model.
- **Split:** 75/25 dev/test, stratified by domain, fixed seed.
- **Freeze:** questions whose `section_id` is a human gold section are dropped
  once #9 lands, then the full-file and per-split SHA-256 are recomputed.

## Artifacts

Committed:

- `eval/generated.jsonl` — `{id, question, section_id, support_span, domain,
  split}`. `support_span` is `[start, end]` in characters of the normalized
  document (`corpus/out/normalized/<corpus>/<path>.md`).
- `eval/generated.sha256` — full file plus `#split=dev` and `#split=test`.
- `eval/generation-manifest.json` — model, prompt hash, filter version, counts,
  pass rate, corpus manifest hash, sampling seed, dedupe method, audit result,
  freeze state.

Ignored (`data/generation/`): raw attempts, rejections and their reasons,
transport errors, the review sheet, reviewer labels.

## Freeze state

`eval/generated.jsonl` is **not frozen** until #9's human set exists and `make
generate-finalize HUMAN_SET=eval/questions.jsonl` reruns. The manifest says so
in `frozen` / `frozen_note`; never treat a `frozen: false` file as a benchmark.

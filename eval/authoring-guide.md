# Human evaluation set — authoring guide

`eval/questions.jsonl` holds the 150 human-written questions for issue #9. The GA
screens on the generated dev split, re-scores finalists on this set's dev split,
and scores the winner once on its test split. Treat the file as a benchmark, not
as a draft.

## What the set contains

| Domain | Questions | Dev | Test | Easy | Medium | Hard |
|---|---|---|---|---|---|---|
| Python | 38 | 25 | 13 | 11 | 20 | 7 |
| PostgreSQL | 38 | 25 | 13 | 12 | 18 | 8 |
| Docker | 37 | 25 | 12 | 11 | 19 | 7 |
| Git | 37 | 25 | 12 | 11 | 18 | 8 |
| **Total** | **150** | **100** | **50** | **45** | **75** | **30** |

Every question is single-section: one passage answers it. No question shares a
section with another, and none reuses a section already used by
`eval/generated.jsonl`, so freezing the generated set does not shrink it.

## Schema

One JSON object per line, keys sorted:

```json
{"author":"S4afou","difficulty":"easy","domain":"docker","id":"hum-dk-00000001",
 "question":"What does Docker Agent do automatically when it loads an older configuration file?",
 "section_id":"docker/ai/docker-agent/configuration/overview#config-versioning",
 "split":"test","support_span":[12688,12778]}
```

- `section_id` — stable gold label: `<corpus>/<path>#<heading-slug>`.
- `support_span` — `[start, end]` character offsets in the normalized document
  `corpus/out/normalized/<corpus>/<path>.md`. It marks the shortest phrase that
  answers the question, never the quote text.
- `split` — assigned by the script from `SEED = 20261207`, stratified by domain
  and difficulty. Never set it by hand.
- `id` — `hum-<domain>-<8 hex>`, derived from the section so it is stable.

## Difficulty rubric

Label the difficulty of *retrieving and reading* the answer, not of the topic.

- **easy (30%)** — the answer is one clause that states the fact directly; a
  single keyword match on the question's main term finds it. "Which command
  removes untracked files?" → the sentence naming `git clean -f`.
- **medium (50%)** — the answer needs the surrounding sentence, a condition, or
  a comparison across two adjacent sentences; the question's wording differs
  from the passage's.
- **hard (20%)** — the answer is implicit: it follows from a caveat, a
  cross-reference, an enumerated case, or a definition the question does not
  name. The reader must connect two ideas in the passage.

Targets are ~30/50/20 per domain; the script validates the totals, not the
per-domain share, so use judgement when the corpus pushes a domain off target.

## Writing rules (enforced by `validate`)

- 6–40 words, ending in `?`.
- No prompt artifacts (`the passage`, `the text`, `according to the above`, …).
- Do not reuse the section heading verbatim.
- The answer must come from the passage alone; no outside knowledge.
- The span must resolve to exactly one place inside the section.

## The span resolver

Quotes are resolved to offsets so nobody hand-types numbers. Drafts live in the
git-ignored `data/human-eval/drafts.jsonl` and keep the quote; the committed file
keeps only the offsets.

```sh
# Check one quote before adding it to the drafts file.
python scripts/human_eval.py resolve \
  --section "git/git-clean#description" \
  --quote "Normally, only files unknown to Git are removed"

# Compile drafts -> eval/questions.jsonl (resolves every quote, assigns splits).
python scripts/human_eval.py build

# Schema, counts, span resolution and question hygiene. Must print "errors": [].
python scripts/human_eval.py validate

# Re-hash after any change to the committed file.
python scripts/human_eval.py freeze
```

`resolve` needs at least 6 words and rejects ambiguous quotes: extend the quote
until it occurs once inside the section.

## Provenance and verification status

This set was **drafted by an assistant** (DeepSeek V4.1 Flash via OpenCode) while
@S4afou owned issue #9, under the "I draft, you verify" arrangement. The
`author` field records the author of record, @S4afou, who is responsible for the
content and signs off on it. The per-question provenance ledger (drafted vs.
verified) lives with the drafts in `data/human-eval/`, which is git-ignored
because it contains the quotes.

**@S4afou verified all 150 questions on 2026-12-07** using the per-question
checklist (kept with the drafts in `data/human-eval/`). The second-person
cross-check called for by the #5 resolution was **waived by @S4afou** on
2026-12-07, so the set carries the author-of-record's verification only. If a
later review changes any question, edit the draft, rebuild and re-freeze so the
committed hash covers the final text.

## Cross-check (waived)

The #5 resolution asked for a second person to confirm the spans. @S4afou waived
that step for this set; the checklist below is kept for any future spot-check.
For each question:

1. Read only `question` + `section_id` + `support_span`; open the span in the
   normalized document.
2. Confirm the span **answers** the question without outside knowledge.
3. Confirm the span is the **shortest** answering phrase and sits inside the
   section.
4. Confirm the difficulty label and that the question does not leak the heading.

Fix the draft in `data/human-eval/drafts.jsonl`, rerun `build` → `validate` →
`freeze`, and commit the refreshed `eval/questions.jsonl` + `eval/questions.sha256`.

## Freeze

`eval/questions.jsonl` is frozen when `eval/questions.sha256` matches it:

```
<sha256>  questions.jsonl
<sha256>  questions.jsonl#split=dev
<sha256>  questions.jsonl#split=test
```

Never edit the committed file directly: edit drafts, rebuild, re-freeze. Once
this set is frozen, run `make generate-finalize HUMAN_SET=eval/questions.jsonl`
so the generated set drops the human gold sections and is hashed in turn.

The hashes cover the committed bytes (LF). `.gitattributes` pins
`eval/*.jsonl` to `eol=lf`, so a Windows checkout with `core.autocrlf=true`
keeps the same bytes and `sha256sum -c` / `Get-FileHash` still match.

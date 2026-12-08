# RAG optimization with genetic algorithms

School project: optimize a retrieval-augmented generation (RAG) pipeline with a
genetic algorithm (GA) over four documentation corpora (Python, Docker,
PostgreSQL, Git).

`ragopt-index` builds the shared 512-token vector index used by evaluation and
the demo; `ragopt-eval` scores a pipeline config with the ADR 0001 post-render
metrics; `ragopt-ga` runs the ADR 0002 genetic search and writes the run record,
learning curve and winner config. The fixed prompt renderer and its token-budget
enforcement live in `src/ragopt/prompt.py`.

## Setup

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). Python
3.13 is pinned in `.python-version` and installed by uv on first sync.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/wb21cs/rag-optimization-genetic-algorithms.git
cd rag-optimization-genetic-algorithms
make setup
make lint
make test
```

## Make targets

| Target | What it does | Artifacts |
|---|---|---|
| `make setup` | Sync the environment and dev tools | `.venv/` |
| `make index [ARGS=...]` | Embed all passages into `data/index/512/` (resumable) | `data/index/512/` |
| `make eval [CONFIG=...] [SPLIT=dev]` | Score a config on generated and human questions for one split | `runs/<run_id>/` |
| `make ga [ARGS=...]` | Run the ADR 0002 GA and write the run record | `runs/ga/<run_id>/`, `config/pipeline/winner.toml` |
| `make ga-smoke [ARGS=...]` | Non-reportable 6x2 GA check on the first 20 dev questions | `runs/ga/<run_id>/` |
| `make demo [ARGS=...]` | Preflight, warm up and open the local Gradio demo | — |
| `make demo-precompute` | Answer the 5 demo questions with the baseline config | `data/demo/` |
| `make test` | Run pytest | — |
| `make lint` | Check formatting and lint | — |
| `make fmt` | Format and auto-fix lint | — |
| `make models` | Compare installed Ollama model digests with the lock | `config/models.toml` |

`data/` and `runs/` are gitignored. Curated run records for the report are
copied into `docs/`.

## Demo

The demo runs locally on the M2 with the demo model from `config/models.toml`
(#6, #13). Both surfaces share one `answer()` path:

```bash
make corpus && make index          # once: corpus, then the BGE vector cache
make demo-precompute               # once: frozen baseline answers
make demo                          # http://127.0.0.1:7860, share=False
uv run ragopt-ask "How do I limit how much memory a container can use?" --json
```

`ragopt-ask --json` prints the answer, citations, passages (`passage_id`,
`title`, `score`, `used`), timings and `prompt_id` / `prompt_sha256`. Add
`--fallback` to either command to use the iteration model `qwen3:1.7b`.

Before starting, both commands check that Ollama is reachable, the model
digest matches the lock and the corpus and index exist; `ragopt-demo` then
answers one hidden warm-up question before opening the page. The five
presentation questions live in `config/demo/questions.jsonl` and are never used
in evaluation.

`config/demo/demo.toml` picks the baseline and tuned pipeline configs.
`config/pipeline/baseline.toml` now scores the shared `data/index/512/` index;
`make ga` writes `config/pipeline/winner.toml` as a complete pipeline config.
Until that file exists, the demo keeps both panels on the small fixture index so
it runs without the full corpus. Swap the paths there when the winner lands.

The GA runner enforces the ADR 0002 genome domains in `src/ragopt/ga.py`
(`top_k` 5..10, `candidate_depth` in {10, 20, 50, 100}, `alpha` in [0, 1] at
four decimal places). The general pipeline loader stays permissive for demo
configs. Use `make ga ARGS="--budget extended"` for the pre-registered 40x20
budget; the default is 30x15. The search scores generated dev, re-scores the top
10 passers on human dev, and scores the winner once on each test split, writing
the event to `eval/test-runs.jsonl`.

## Machine configuration

Configuration has three layers. Later layers override earlier ones:

| Layer | Committed | Holds |
|---|---|---|
| `config/models.toml` | yes | Model roles, Ollama tags/digests, embedding and tokenizer pins, index params |
| `config/local.toml` | no | Machine-only values: model directory, thread count, KV dtype, non-default Ollama URL |
| `.env` | no | `GROQ_API_KEY` (copy from `.env.example`) |

Environment variables override both files, for example
`RAGOPT_OLLAMA_URL` (default `http://localhost:11434`).

The model lock pins the iteration model `qwen3:1.7b` and the demo model
`qwen3:4b-instruct-2507-q4_K_M`, with the digests recorded in
`docs/setup/hardware.md`, and the embedding model
`BAAI/bge-small-en-v1.5`; the embedding decision and measurements are in
`docs/setup/embeddings.md`. The Qwen3 tokenizer used for prompt-budget counts
is pinned by Hugging Face revision in `config/models.toml`.

## Review gate

Trunk-based development. Every change lands through a pull request; direct
pushes to `main` are rejected. CI runs ruff formatting, ruff lint and pytest on
Ubuntu with Python 3.13. `.github/CODEOWNERS` requires review from @wb21cs.
PRs target one concern, about 400 changed lines or fewer, and merge by squash.

## Layout

```
src/ragopt/       package and console entry points
tests/            unit tests
config/           committed model lock; local overrides are ignored
docs/             setup notes, research, ADRs, agent conventions
eval/             generated dev/test questions, hashes and generation manifest
scripts/          one-off operational scripts, not packaged
data/             indexes and corpora (ignored)
runs/             evaluation run records (ignored)
```

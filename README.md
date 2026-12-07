# RAG optimization with genetic algorithms

School project: optimize a retrieval-augmented generation (RAG) pipeline with a
genetic algorithm (GA) over four documentation corpora (Python, Docker,
PostgreSQL, Git).

The index, evaluation and model-check commands still parse their arguments and
exit non-zero with `not implemented` until their pipeline tickets land. The
fixed prompt renderer and its token-budget enforcement live in
`src/ragopt/prompt.py`.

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
| `make index [ARGS=...]` | Build retrieval indexes for one or all corpora | `data/index/` |
| `make eval CONFIG=... [SPLIT=dev]` | Score one pipeline config on one split | `runs/<run_id>/` |
| `make test` | Run pytest | — |
| `make lint` | Check formatting and lint | — |
| `make fmt` | Format and auto-fix lint | — |
| `make models` | Compare installed Ollama model digests with the lock | `config/models.toml` |

`data/` and `runs/` are gitignored. Curated run records for the report are
copied into `docs/`.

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

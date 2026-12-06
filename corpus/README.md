# Corpus pipeline

Fetches the four pinned documentation sources, builds each with its own
toolchain, normalises every page to one Markdown dialect, and cuts it into
passages with stable IDs.

Nothing extracted is committed: `corpus/data/`, `corpus/build/` and
`corpus/out/` are git-ignored. The committed artefacts are the scripts, the
manifest metadata and the tests.

## Quick start

Requirements: Python 3.13, `uv`, `git`, Node/npm, Perl, `xmllint` and
`xsltproc` on `PATH`.

```sh
python3 corpus/fetch.py        # blobless, sparse clones at the pinned SHAs
python3 corpus/setup.py        # Sphinx, Hugo, Asciidoctor.js, DocBook XSL/DTD
uv run --no-project corpus/extract.py
```

Or through the Makefile:

```sh
make corpus-setup
make corpus
make corpus-smoke
```

The first Docker build runs `npm ci` in the Docker checkout (~275 MB). The
PostgreSQL DocBook build is the slow step (20+ minutes on a laptop); use
`--skip-build` to reuse generated HTML.

On Windows, `fetch.py` forces an LF checkout and `extract.py` passes the
DocBook catalog as a file URI with a relative `base.dir`. PostgreSQL chunking
is still much slower there than on Linux; Python, Docker and Git build in
minutes.

## Pins

| Corpus | Repository | Ref | Commit | Licence |
|---|---|---|---|---|
| `python` | `python/cpython` | `3.13` | `e82a65ade532d4204e9c507e462dbcce8815fb93` | PSF-2.0 |
| `docker` | `docker/docs` | `main` | `183a94a67c3f632ac8c7ab28efbcd03cccd68c55` | Apache-2.0 |
| `postgres` | `postgres/postgres` | `REL_17_STABLE` | `2edfcde3f3a3116e499114a63c9d3bd441ba5562` | PostgreSQL |
| `git` | `git/git` | `v2.47.0` | `777489f9e09c8d0dd6b12f9d90de6376330577a2` | GPL-2.0-only |

`corpus/manifest.json` records the same pins plus licence URLs, tool versions,
fallback flags, document counts and passage counts. Re-running `fetch.py`
invalidates the extraction counts for the corpora it re-fetches.

## Extraction

Each corpus uses its own build path:

- **Python** — `sphinx-build -b html` over `Doc/`.
- **Docker** — `hugo` over `content/` (the site's own theme, shortcodes and
  vendored upstream docs are used).
- **PostgreSQL** — generated DocBook tables, `xmllint --noent`, then
  `xsltproc` with the PostgreSQL chunked-HTML stylesheet.
- **Git** — Asciidoctor.js over the `.txt` AsciiDoc sources (manpages,
  articles, `howto/`, `technical/`).

All four then pass through `corpus/extract.py`'s shared HTML→Markdown
normaliser: headings, fenced code, pipe tables and admonitions are kept;
navigation, sidebars, scripts, images and link URLs are dropped.

## Outputs

All under `corpus/out/` (ignored by Git):

- `normalized/<corpus>/<path>.md` — the normalised document. Passage offsets
  point into this text.
- `documents.jsonl` — `{corpus, doc_path, title, sha256, characters, sections,
  passages}`.
- `passages.jsonl` — `{passage_id, section_id, corpus, doc_path, title,
  heading_path, ordinal, char_start, char_end, content_hash, text}`.
- `smoke.json` — validation summary.

### Passage IDs

```
<corpus>/<path>#<heading-slug>/<ordinal>@<sha256-12>
```

- `section_id` is the stable `<corpus>/<path>#<heading-slug>` part.
- `ordinal` is 1-based within a section.
- `content_hash` is the first 12 hex characters of SHA-256 over the passage
  text.
- `char_start` / `char_end` locate the passage in the normalised Markdown, so
  gold support spans survive chunk-size changes.
- Duplicate headings under one page get `-2`, `-3`, … suffixes.
- The chunker targets 512 tokens at 4 characters/token (no tokenizer
  dependency); `--chunk-size` and `--overlap` are available for experiments.

## Smoke test

`extract.py` validates every run automatically:

- at least one passage for every corpus marked `built` in the manifest;
- all passage IDs unique;
- every `char_start`/`char_end` slice matches the stored text;
- every `content_hash` matches the text;
- every `passage_id` starts with its `section_id`.

Run it alone with:

```sh
uv run --no-project corpus/extract.py --smoke-only
```

## Fallback and licensing

The manifest schema has `fallback` and `fallback_url` fields for a build that
cannot use a source toolchain. This checkout builds all four locally, so all
four are `false`. `corpus/setup.py` reports a missing tool instead of silently
switching to published HTML.

Do not commit extracted text. Git's documentation is GPL-2.0-only; the other
three are permissive but still large enough to keep out of the repository. The
pins and tool versions in `corpus/manifest.json` are enough to regenerate the
corpus.

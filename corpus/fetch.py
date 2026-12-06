#!/usr/bin/env python3
"""Fetch the four pinned documentation trees used by the RAG corpus.

The trees are cloned into ``corpus/data/<corpus>`` and are never committed.
Each corpus is pinned to an exact commit SHA; the SHA is recorded in
``corpus/manifest.json`` together with the repository, source path, licence and
the extraction toolchain.

Usage:
    python corpus/fetch.py                 # fetch every corpus
    python corpus/fetch.py --corpus git    # fetch one corpus
    python corpus/fetch.py --force         # discard and re-clone
    python corpus/fetch.py --check         # verify existing checkouts only

The script only needs ``git`` and Python 3.11+; it uses a blobless, sparse
checkout so only the documentation tree is downloaded.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

CORPUS_DIR = Path(__file__).resolve().parent
REPO_ROOT = CORPUS_DIR.parent
DATA_DIR = CORPUS_DIR / "data"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"

# Pins resolved on 2026-12-05.  The branch/tag names are kept for humans; the
# SHA is what is actually fetched, so a moving branch cannot change the corpus.
CORPORA: dict[str, dict[str, Any]] = {
    "python": {
        "repo": "https://github.com/python/cpython.git",
        "ref": "3.13",
        "sha": "e82a65ade532d4204e9c507e462dbcce8815fb93",
        "path": "Doc",
        "sparse": ["Doc", "Include", "Parser", "Grammar", "Lib/test"],
        "licence": "PSF-2.0",
        "licence_url": "https://github.com/python/cpython/blob/e82a65ade532d4204e9c507e462dbcce8815fb93/LICENSE",
        "source_url": "https://github.com/python/cpython/tree/e82a65ade532d4204e9c507e462dbcce8815fb93/Doc",
        "tool": "sphinx",
        "fallback_url": "https://docs.python.org/3.13/",
    },
    "docker": {
        "repo": "https://github.com/docker/docs.git",
        "ref": "main",
        "sha": "183a94a67c3f632ac8c7ab28efbcd03cccd68c55",
        "path": "content",
        "sparse": [
            "content",
            "layouts",
            "assets",
            "static",
            "data",
            "i18n",
            "archetypes",
            "_vendor",
        ],
        "licence": "Apache-2.0",
        "licence_url": "https://github.com/docker/docs/blob/183a94a67c3f632ac8c7ab28efbcd03cccd68c55/LICENSE",
        "source_url": "https://github.com/docker/docs/tree/183a94a67c3f632ac8c7ab28efbcd03cccd68c55/content",
        "tool": "hugo",
        "fallback_url": "https://docs.docker.com/",
    },
    "postgres": {
        "repo": "https://github.com/postgres/postgres.git",
        "ref": "REL_17_STABLE",
        "sha": "2edfcde3f3a3116e499114a63c9d3bd441ba5562",
        "path": "doc/src/sgml",
        "sparse": [
            "doc/src/sgml",
            "src/backend/catalog",
            "src/backend/utils",
            "src/include/parser",
        ],
        "licence": "PostgreSQL",
        "licence_url": "https://github.com/postgres/postgres/blob/2edfcde3f3a3116e499114a63c9d3bd441ba5562/COPYRIGHT",
        "source_url": "https://github.com/postgres/postgres/tree/2edfcde3f3a3116e499114a63c9d3bd441ba5562/doc/src/sgml",
        "tool": "docbook-xsl",
        "fallback_url": "https://www.postgresql.org/docs/17/",
    },
    "git": {
        "repo": "https://github.com/git/git.git",
        "ref": "v2.47.0",
        "sha": "777489f9e09c8d0dd6b12f9d90de6376330577a2",
        "path": "Documentation",
        "sparse": ["Documentation"],
        "licence": "GPL-2.0-only",
        "licence_url": "https://github.com/git/git/blob/777489f9e09c8d0dd6b12f9d90de6376330577a2/COPYING",
        "source_url": "https://github.com/git/git/tree/777489f9e09c8d0dd6b12f9d90de6376330577a2/Documentation",
        "tool": "asciidoctor",
        "fallback_url": "https://git-scm.com/docs",
    },
}


def run(cmd: list[str], *, cwd: Path | None = None) -> str:
    """Run a command, streaming its output only on failure."""
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def head_sha(dest: Path) -> str:
    return run(["git", "-C", str(dest), "rev-parse", "HEAD"])


def fetch_one(name: str, spec: dict[str, Any], *, force: bool) -> None:
    dest = DATA_DIR / name
    if dest.exists():
        if not force:
            actual = head_sha(dest)
            if actual != spec["sha"]:
                raise RuntimeError(
                    f"{name}: existing checkout is at {actual}, expected {spec['sha']}; "
                    "re-run with --force"
                )
            print(f"{name}: already at {spec['sha'][:12]}")
            return
        shutil.rmtree(dest)

    dest.mkdir(parents=True)
    print(f"{name}: fetching {spec['repo']} @ {spec['sha'][:12]} ({spec['ref']})")
    run(["git", "init", "--quiet"], cwd=dest)
    run(["git", "remote", "add", "origin", spec["repo"]], cwd=dest)
    # Git for Windows defaults to CRLF checkout, which breaks the PostgreSQL
    # DocBook helper scripts (and changes hashes).  The pinned corpus is LF.
    run(["git", "config", "core.autocrlf", "false"], cwd=dest)
    run(["git", "config", "core.eol", "lf"], cwd=dest)
    run(["git", "config", "core.sparseCheckout", "true"], cwd=dest)
    run(["git", "sparse-checkout", "init", "--cone"], cwd=dest)
    run(["git", "sparse-checkout", "set", *spec["sparse"]], cwd=dest)
    run(
        ["git", "fetch", "--depth", "1", "--filter=blob:none", "origin", spec["sha"]],
        cwd=dest,
    )
    run(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=dest)

    actual = head_sha(dest)
    if actual != spec["sha"]:
        raise RuntimeError(f"{name}: checked out {actual}, expected {spec['sha']}")
    print(f"{name}: ok ({spec['path']})")


def manifest_entry(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Manifest data known before extraction runs."""
    return {
        "repo": spec["repo"],
        "ref": spec["ref"],
        "sha": spec["sha"],
        "path": spec["path"],
        "licence": spec["licence"],
        "licence_url": spec["licence_url"],
        "source_url": spec["source_url"],
        "tool": spec["tool"],
        "fallback": False,
        "fallback_url": None,
    }


def write_manifest(names: list[str]) -> None:
    """Merge fetch metadata into the manifest, preserving extraction results."""
    current: dict[str, Any] = {}
    if MANIFEST_PATH.exists():
        current = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    corpora = current.get("corpora", {})
    for name in names:
        entry = corpora.get(name, {})
        entry.update(manifest_entry(name, CORPORA[name]))
        # Extraction fields are invalidated by a re-fetch of that corpus.
        entry.pop("passages", None)
        entry.pop("documents", None)
        entry.pop("characters", None)
        entry.pop("tool_version", None)
        entry.pop("built", None)
        corpora[name] = entry
    current["schema_version"] = 1
    current["corpora"] = corpora
    MANIFEST_PATH.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def check(names: list[str]) -> int:
    failures = 0
    for name in names:
        dest = DATA_DIR / name
        if not dest.exists():
            print(f"{name}: MISSING (run fetch)", file=sys.stderr)
            failures += 1
            continue
        actual = head_sha(dest)
        if actual != CORPORA[name]["sha"]:
            print(f"{name}: SHA mismatch {actual}", file=sys.stderr)
            failures += 1
        else:
            print(f"{name}: ok {actual[:12]}")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--corpus",
        action="append",
        choices=sorted(CORPORA),
        help="corpus to fetch; repeatable (default: all)",
    )
    parser.add_argument("--force", action="store_true", help="discard and re-clone")
    parser.add_argument("--check", action="store_true", help="verify checkouts only")
    args = parser.parse_args(argv)

    names = args.corpus or list(CORPORA)
    if args.check:
        return check(names)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        fetch_one(name, CORPORA[name], force=args.force)
    write_manifest(names)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

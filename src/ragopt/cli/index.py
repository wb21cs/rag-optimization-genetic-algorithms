"""Build the shared 512-token retrieval index."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ragopt.index import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    DEFAULT_PASSAGES,
    IndexBuildError,
    build_index,
    default_index_dir,
    load_index_config,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragopt-index",
        description=(
            "Embed the corpus and write data/index/512/ (passages, vectors, FAISS, manifest)."
        ),
    )
    parser.add_argument("--passages", type=Path, default=DEFAULT_PASSAGES, metavar="PATH")
    parser.add_argument(
        "--out",
        type=Path,
        help="index directory (default: data/index/<chunk-size>)",
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--batch-size", type=int, help="embedding batch (default: config pin)")
    parser.add_argument("--threads", type=int, help="FAISS/torch threads (default: config pin)")
    parser.add_argument(
        "--force",
        action="store_true",
        help="rebuild even when the manifest index key already matches",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        index_dir = args.out or default_index_dir(
            args.chunk_size, args.overlap, load_index_config().cache_dir
        )
        manifest = build_index(
            passages_path=args.passages,
            index_dir=index_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            batch_size=args.batch_size,
            threads=args.threads,
            force=args.force,
        )
    except (IndexBuildError, OSError, KeyError, ValueError) as error:
        print(f"ragopt-index: {error}", file=sys.stderr)
        return 2
    print(f"artifacts: {index_dir} ({manifest['index']['n_vectors']} vectors)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

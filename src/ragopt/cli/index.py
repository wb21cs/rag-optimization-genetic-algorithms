"""Build retrieval indexes."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from ragopt.cli._stub import not_implemented


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragopt-index",
        description="Build retrieval indexes for one or all corpora. Not implemented yet.",
    )
    parser.add_argument(
        "--corpus",
        action="append",
        metavar="NAME",
        help="corpus to index; repeatable (default: all corpora)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    return not_implemented("ragopt-index")


if __name__ == "__main__":
    raise SystemExit(main())

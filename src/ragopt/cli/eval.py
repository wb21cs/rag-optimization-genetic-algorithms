"""Evaluate one pipeline config on one split."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from ragopt.cli._stub import not_implemented


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragopt-eval",
        description="Score one pipeline config on one split. Not implemented yet.",
    )
    parser.add_argument("--config", metavar="PATH", help="pipeline config TOML")
    parser.add_argument(
        "--split",
        choices=("dev", "test"),
        default="dev",
        help="question split to evaluate (default: dev)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    return not_implemented("ragopt-eval")


if __name__ == "__main__":
    raise SystemExit(main())

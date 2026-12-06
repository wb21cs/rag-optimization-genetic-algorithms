"""Compare installed Ollama model digests against the committed model lock."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from ragopt.cli._stub import not_implemented


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragopt-models",
        description=(
            "Check installed Ollama models against config/models.toml. Not implemented yet."
        ),
    )
    parser.add_argument(
        "--config",
        default="config/models.toml",
        metavar="PATH",
        help="model lock to check (default: config/models.toml)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    return not_implemented("ragopt-models")


if __name__ == "__main__":
    raise SystemExit(main())

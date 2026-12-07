"""Evaluate one pipeline config on both frozen files for one split."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ragopt.dataset import FrozenHashError
from ragopt.evaluation import (
    BASELINE_CONFIG,
    GENERATED_PATH,
    HUMAN_PATH,
    RUNS_DIR,
    EvaluationError,
    run_eval,
)
from ragopt.pipeline import PipelineConfigError
from ragopt.retrieval import IndexMissingError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragopt-eval",
        description=(
            "Score one pipeline config on generated and human questions for a split, "
            "using the ADR 0001 post-render scorer."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=BASELINE_CONFIG,
        metavar="PATH",
        help=f"pipeline config TOML (default: {BASELINE_CONFIG})",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test"),
        default="dev",
        help="question split to evaluate (default: dev)",
    )
    parser.add_argument("--generated", type=Path, default=GENERATED_PATH, metavar="PATH")
    parser.add_argument("--human", type=Path, default=HUMAN_PATH, metavar="PATH")
    parser.add_argument("--out", type=Path, default=RUNS_DIR, metavar="DIR")
    parser.add_argument("--limit", type=int, default=0, help="smoke: first N scorable questions")
    parser.add_argument("--batch-size", type=int, help="query batch (default: config pin)")
    parser.add_argument("--threads", type=int, help="FAISS/torch threads (default: config pin)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_eval(
            config_path=args.config,
            split=args.split,
            generated_path=args.generated,
            human_path=args.human,
            out_dir=args.out,
            batch_size=args.batch_size,
            threads=args.threads,
            limit=args.limit,
        )
    except (
        EvaluationError,
        FrozenHashError,
        IndexMissingError,
        PipelineConfigError,
        OSError,
        KeyError,
    ) as error:
        print(f"ragopt-eval: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

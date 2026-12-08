"""Run the ADR 0002 genetic search and write the run record."""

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
)
from ragopt.ga import DEFAULT_SEED
from ragopt.ga_runner import (
    BUDGETS,
    SMOKE_BUDGET,
    WINNER_CONFIG,
    GAError,
    run_ga,
)
from ragopt.pipeline import PipelineConfigError
from ragopt.retrieval import IndexMissingError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragopt-ga",
        description=(
            "Search the ADR 0002 genome on generated dev, re-score finalists on "
            "human dev and write the ADR 0001 run record."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=BASELINE_CONFIG,
        metavar="PATH",
        help=f"baseline pipeline config TOML (default: {BASELINE_CONFIG})",
    )
    parser.add_argument("--generated", type=Path, default=GENERATED_PATH, metavar="PATH")
    parser.add_argument("--human", type=Path, default=HUMAN_PATH, metavar="PATH")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "ga", metavar="DIR")
    parser.add_argument(
        "--budget",
        choices=tuple(BUDGETS),
        default="default",
        help="pre-registered search budget (default: default 30x15)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="search seed")
    parser.add_argument("--limit", type=int, default=0, help="smoke: first N dev questions")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="non-reportable 6x2 run on the first 20 questions; implies --skip-test",
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="score dev only and do not touch the test ledger",
    )
    parser.add_argument(
        "--winner",
        type=Path,
        default=WINNER_CONFIG,
        metavar="PATH",
        help=f"winner pipeline config to write (default: {WINNER_CONFIG})",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        metavar="PATH",
        help="test ledger path (default: config/eval.toml [test].ledger)",
    )
    parser.add_argument("--batch-size", type=int, help="query batch (default: config pin)")
    parser.add_argument("--threads", type=int, help="FAISS/torch threads (default: config pin)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke:
        budget = SMOKE_BUDGET
        limit = args.limit or 20
        skip_test = True
    else:
        budget = BUDGETS[args.budget]
        limit = args.limit
        skip_test = args.skip_test

    try:
        run = run_ga(
            config_path=args.config,
            generated_path=args.generated,
            human_path=args.human,
            out_dir=args.out,
            winner_path=args.winner,
            ledger_path=args.ledger,
            budget=budget,
            seed=args.seed,
            limit=limit,
            smoke=args.smoke,
            skip_test=skip_test,
            batch_size=args.batch_size,
            threads=args.threads,
        )
    except (
        GAError,
        EvaluationError,
        FrozenHashError,
        IndexMissingError,
        PipelineConfigError,
        OSError,
        KeyError,
    ) as error:
        print(f"ragopt-ga: {error}", file=sys.stderr)
        return 2
    if run.constraint_failure:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Answer one question from the command line (the demo's CLI fallback)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ragopt.demo import DEMO_PATH, DemoRuntime, load_demo_settings
from ragopt.pipeline import load_pipeline_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragopt-ask",
        description="Retrieve, render the fixed prompt and answer one question locally.",
    )
    parser.add_argument("question", help="the question to answer")
    parser.add_argument("--json", action="store_true", help="print one JSON object, no stream")
    side = parser.add_mutually_exclusive_group()
    side.add_argument("--baseline", action="store_true", help="use the demo's baseline side")
    side.add_argument("--config", type=Path, metavar="PATH", help="pipeline config TOML")
    parser.add_argument(
        "--fallback", action="store_true", help="use the iteration model (qwen3:1.7b)"
    )
    parser.add_argument("--include-text", action="store_true", help="add passage text to JSON")
    parser.add_argument("--demo-config", type=Path, default=DEMO_PATH, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None, runtime: DemoRuntime | None = None) -> int:
    args = build_parser().parse_args(argv)
    if runtime is None:
        runtime = DemoRuntime(load_demo_settings(args.demo_config), fallback=args.fallback)

    problems = runtime.preflight()
    if problems:
        for problem in problems:
            print(f"ragopt-ask: {problem}", file=sys.stderr)
        return 1

    if args.config:
        config = load_pipeline_config(args.config)
    else:
        config = runtime.baseline if args.baseline else runtime.tuned

    def stream(token: str) -> None:
        sys.stdout.write(token)
        sys.stdout.flush()

    result = runtime.ask(args.question, config, on_token=None if args.json else stream)

    if args.json:
        print(json.dumps(result.to_json(include_text=args.include_text), indent=2))
        return 0

    if result.timings.get("ttft_s") is None:
        print(result.answer)
    print("\n")
    for citation in result.citations:
        print(f"[{citation.n}] {citation.title} — {citation.passage_id}")
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    t = result.timings
    print(
        f"\n{result.model} · {config.name} top_k={config.top_k} · "
        f"retrieval {t['retrieval_ms']} ms · TTFT {t.get('ttft_s')} s · "
        f"{t.get('decode_tok_s')} tok/s · total {t['total_s']} s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

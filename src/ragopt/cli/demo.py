"""Local Gradio demo: baseline vs tuned retrieval, live tuned answer.

Bound to 127.0.0.1 with ``share=False``; nothing is hosted. The baseline answer
is precomputed (``--precompute-baseline``) and shown as frozen; only the tuned
answer is generated live. No GA runs here.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragopt.answer import AnswerResult, RetrievedPassage
from ragopt.demo import DEMO_PATH, DemoRuntime, load_demo_settings
from ragopt.pipeline import PipelineConfig, genome_diff

PANEL_PLACEHOLDER = "_waiting…_"


# ---------------------------------------------------------------- formatting


def format_passages(passages: Sequence[RetrievedPassage], config: PipelineConfig) -> str:
    lines = [
        f"**{config.name}** · top_k {config.top_k} · depth {config.candidate_depth} · "
        f"alpha {config.alpha:g} · chunk {config.chunk_size}/{config.overlap}",
        "",
    ]
    if not passages:
        lines.append("_no passages retrieved_")
    for p in passages:
        mark = "" if p.used else " · _dropped (over the 2000-token budget)_"
        ranks = f"dense #{p.dense_rank or '–'} · BM25 #{p.bm25_rank or '–'}"
        lines.append(f"{p.rank}. **{p.title}** `{p.passage_id}` · {ranks}{mark}")
    return "\n".join(lines)


def format_genome_diff(baseline: PipelineConfig, tuned: PipelineConfig) -> str:
    diff = genome_diff(baseline, tuned)
    header = f"Baseline `{baseline.name}` vs tuned `{tuned.name}`"
    if not diff:
        return f"{header}\n\nNo genome differences: both sides run the same configuration."
    rows = [header, "", "| Gene | Baseline | Tuned |", "|---|---|---|"]
    rows += [f"| `{field}` | {left} | {right} |" for field, left, right in diff]
    return "\n".join(rows)


def format_answer(result: AnswerResult) -> str:
    parts = [result.answer, ""]
    if result.citations:
        parts.append("**Sources**")
        parts += [f"- [{c.n}] {c.title} — `{c.passage_id}`" for c in result.citations]
    for warning in result.warnings:
        parts.append(f"\n> ⚠️ {warning}")
    return "\n".join(parts)


def format_timings(result: AnswerResult) -> str:
    t = result.timings

    def show(key: str, unit: str) -> str:
        return "—" if t.get(key) is None else f"{t[key]} {unit}"

    return (
        f"`{result.model}` · retrieval {show('retrieval_ms', 'ms')} · "
        f"TTFT {show('ttft_s', 's')} · decode {show('decode_tok_s', 'tok/s')} · "
        f"total {show('total_s', 's')} · context {result.token_counts['context']} tokens"
    )


def format_baseline_answer(record: dict[str, Any] | None, baseline: PipelineConfig) -> str:
    if record is None:
        return (
            "_No precomputed baseline answer for this question. Baseline answers are "
            "generated before the demo for the five preset questions only._"
        )
    stale = record["config"]["sha256"] != baseline.sha256
    note = " ⚠️ stale: the baseline config changed since" if stale else ""
    return (
        f"**Precomputed** on {record['generated_at']} with `{record['model']}`{note}\n\n"
        f"{record['answer']}"
    )


# ------------------------------------------------------- precomputed baseline


def load_baseline_answers(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def precompute_baseline(runtime: DemoRuntime) -> Path:
    answers: dict[str, dict[str, Any]] = {}
    for question in runtime.questions:
        print(f"baseline: {question.id}", flush=True)
        result = runtime.ask(question.question, runtime.baseline)
        record = result.to_json()
        record["generated_at"] = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        answers[question.question] = record
    path = runtime.settings.baseline_answers
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------- app


def stream_tuned(runtime: DemoRuntime, question: str) -> Iterator[tuple[str, AnswerResult | None]]:
    """Yield the growing tuned answer, then the final result once."""
    tokens: queue.Queue[str | None] = queue.Queue()
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["result"] = runtime.ask(question, runtime.tuned, on_token=tokens.put)
        except Exception as error:  # surfaced in the UI below
            box["error"] = error
        finally:
            tokens.put(None)

    threading.Thread(target=work, daemon=True).start()
    text = ""
    while (token := tokens.get()) is not None:
        text += token
        yield text, None
    if "error" in box:
        raise box["error"]
    yield text, box["result"]


def build_app(runtime: DemoRuntime, status: str):
    import gradio as gr

    answers = load_baseline_answers(runtime.settings.baseline_answers)
    diff = format_genome_diff(runtime.baseline, runtime.tuned)

    def run(question: str):
        question = (question or "").strip()
        if not question:
            yield ("_Type a question or pick a preset._",) + (PANEL_PLACEHOLDER,) * 4 + (diff,)
            return
        started = time.perf_counter()
        base = runtime.retrieve(question, runtime.baseline)
        tuned = runtime.retrieve(question, runtime.tuned)
        base_md = format_passages(base.passages, runtime.baseline)
        tuned_md = format_passages(tuned.passages, runtime.tuned)
        base_answer = format_baseline_answer(answers.get(question), runtime.baseline)
        yield "_generating…_", base_md, tuned_md, base_answer, PANEL_PLACEHOLDER, diff
        try:
            for text, result in stream_tuned(runtime, question):
                if result is None:
                    yield text, base_md, tuned_md, base_answer, PANEL_PLACEHOLDER, diff
                else:
                    wall = f"{format_timings(result)} · wall {time.perf_counter() - started:.1f} s"
                    yield format_answer(result), base_md, tuned_md, base_answer, wall, diff
        except Exception as error:
            yield f"**Error:** {error}", base_md, tuned_md, base_answer, PANEL_PLACEHOLDER, diff

    with gr.Blocks(title="RAG + GA demo") as app:
        gr.Markdown(
            "# RAG over Python, Docker, PostgreSQL and Git docs\n"
            "Baseline vs GA-tuned retrieval. Everything runs locally on this laptop."
        )
        gr.Markdown(status)
        with gr.Row():
            presets = [gr.Button(q.question, size="sm") for q in runtime.questions]
        with gr.Row():
            box = gr.Textbox(label="Question", scale=5, autofocus=True)
            ask = gr.Button("Ask", variant="primary", scale=1)
        tuned_answer = gr.Markdown(label="Tuned answer (live)")
        timings = gr.Markdown()
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Baseline retrieval")
                base_panel = gr.Markdown()
            with gr.Column():
                gr.Markdown("### Tuned retrieval")
                tuned_panel = gr.Markdown()
        with gr.Accordion("Baseline answer (precomputed, frozen)", open=False):
            base_answer = gr.Markdown()
        with gr.Accordion("Genome diff", open=True):
            diff_panel = gr.Markdown(diff)

        outputs = [tuned_answer, base_panel, tuned_panel, base_answer, timings, diff_panel]
        ask.click(run, box, outputs)
        box.submit(run, box, outputs)
        for button, question in zip(presets, runtime.questions, strict=True):
            button.click(lambda q=question.question: q, None, box).then(run, box, outputs)
    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragopt-demo", description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--fallback", action="store_true", help="use qwen3:1.7b")
    parser.add_argument("--no-warm-up", action="store_true", help="skip the hidden warm-up")
    parser.add_argument(
        "--precompute-baseline",
        action="store_true",
        help="answer the five preset questions with the baseline config and exit",
    )
    parser.add_argument("--demo-config", type=Path, default=DEMO_PATH, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    runtime = DemoRuntime(load_demo_settings(args.demo_config), fallback=args.fallback)
    problems = runtime.preflight()
    if problems:
        for problem in problems:
            print(f"ragopt-demo: {problem}", file=sys.stderr)
        return 1

    if args.precompute_baseline:
        print(f"wrote {precompute_baseline(runtime)}")
        return 0

    status = f"Model `{runtime.pin.tag}` · prompt `{runtime.template.prompt_id}`"
    if not args.no_warm_up:
        print("warming up (encoder, index, tokenizer, LLM)…", flush=True)
        warm = runtime.warm_up()
        status += f" · warm-up {warm.timings['total_s']} s"
        print(
            f"warm-up: first streamed token {time.perf_counter() - started:.1f} s after launch "
            f"(ttft {warm.timings.get('ttft_s')} s, load {warm.timings.get('load_s')} s, "
            f"total {warm.timings['total_s']} s)",
            flush=True,
        )
    print(f"ready in {time.perf_counter() - started:.1f} s", flush=True)
    build_app(runtime, status).launch(server_name="127.0.0.1", server_port=args.port, share=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

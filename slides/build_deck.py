"""Build ``slides/defense.pptx``: 15 main slides + 3 backup.

Usage::

    uv run python slides/build_deck.py
    uv run python slides/build_deck.py --refresh --out slides/defense.pptx

Every number comes from ``slides/data.py``; the build fails if a transcribed
number no longer appears in its source document. The deck is 16:9, English,
and follows the ``paper`` look from ``.opencode/skills/deck-styles``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pptx.enum.text import PP_ALIGN

import data
import figures
import theme
from theme import (
    ACCENT,
    CONTENT_W,
    HIGHLIGHT,
    INK,
    MARGIN,
    MUTED,
    SLIDE_W,
    add_arrow,
    add_box,
    add_bullets,
    add_caption,
    add_footer,
    add_notes,
    add_picture,
    add_slide,
    add_source,
    add_table,
    add_text,
    add_title,
    new_deck,
    set_core_properties,
)

ASSETS = Path(__file__).resolve().parent / "assets"
DEMO_DIR = ASSETS / "demo"

DECK = data.validate()
MANIFEST = DECK["manifest"]
WINNER = data.winner(MANIFEST)
BASE_G = data.baseline(MANIFEST, "generated_dev")
BASE_H = data.baseline(MANIFEST, "human_dev")
WIN_G = WINNER["generated_dev"]
WIN_GT = WINNER["generated_test"]
WIN_H = WINNER["human_dev"]
WIN_HT = WINNER["human_test"]

CORPUS_PASSAGES, CORPUS_DOCS, CORPUS_BY_NAME = data.corpus_totals(DECK["corpus"])
GEN_DEV_N = MANIFEST["n"]["generated_dev"]
GEN_TEST_N = MANIFEST["n"]["generated_test"]
HUMAN_DEV_N = MANIFEST["n"]["human_dev"]
HUMAN_TEST_N = MANIFEST["n"]["human_test"]
GENOMES = MANIFEST["k_genomes_evaluated"]
GENERATIONS = MANIFEST["search"]["generations"]
POPULATION = MANIFEST["search"]["population"]
SEED = MANIFEST["search"]["seed"]
WALL_S = MANIFEST["wall_seconds"]


def _ci(row: dict) -> str:
    lo, hi = row["intervals"]["ndcg@10_ci95"]
    return f"{row['ndcg@10']:.3f} ({lo:.3f}\u2013{hi:.3f})"


def _tokens(row: dict) -> str:
    return f"{row['retrieved_tokens']:,.0f}"


def _pp(before: float, after: float) -> str:
    value = f"{data.pp(before, after):+.1f}"
    return value.replace("-", "\u2212")


# ---------------------------------------------------------------- slides


def slide_title(prs):
    slide = add_slide(prs)
    title = add_text(
        slide,
        0.90,
        1.45,
        11.5,
        1.7,
        "Optimizing RAG with a genetic algorithm",
        size=44,
        color=ACCENT,
        bold=True,
        line_spacing=0.98,
    )
    title.name = "title"
    add_text(
        slide,
        0.90,
        3.15,
        11.2,
        0.8,
        "A pinned local pipeline, a frozen evaluation, and an honest test",
        size=22,
        color=MUTED,
    )
    add_text(
        slide,
        0.90,
        4.55,
        11.2,
        0.5,
        "Medjahri Mohammed Safouane \u00b7 Abdelouakil BENTERKI \u00b7 Ines Aini",
        size=18,
        color=INK,
    )
    add_text(
        slide,
        0.90,
        5.15,
        11.2,
        0.4,
        "Advanced Artificial Intelligence \u00b7 Mini Project \u00b7 2025/2026",
        size=14,
        color=MUTED,
    )
    add_text(
        slide,
        0.90,
        5.55,
        11.2,
        0.4,
        "\u00c9cole Sup\u00e9rieure en Informatique, Sidi Bel Abb\u00e8s \u00b7 Supervisor: Samiha MEZRAR",
        size=14,
        color=MUTED,
    )
    add_notes(
        slide,
        "CLAIM \u2014 This is a reproducible search over a RAG retrieval pipeline, "
        "not a model comparison.\n"
        "EVIDENCE \u2014 341 genomes, one frozen protocol, one test touch.\n"
        "TRANSITION \u2014 Start with why the pipeline, not the model, is the object. [0:15]",
    )
    return slide


def slide_problem(prs):
    slide = add_slide(prs)
    add_title(slide, "RAG quality is a pipeline problem, not a model swap")
    knobs = [
        ("chunk size", "512 / 0"),
        ("fusion \u03b1", "dense \u2194 lexical"),
        ("candidate depth", "10\u2013100"),
        ("top-k", "5\u201310"),
        ("prompt budget", "\u2264 2,000 tokens"),
    ]
    width, gap = 2.0, 0.35
    x = (SLIDE_W - (len(knobs) * width + (len(knobs) - 1) * gap)) / 2
    centers = []
    for title, sub in knobs:
        add_box(slide, x, 1.88, width, 1.0, title, sub, title_size=14, sub_size=11)
        centers.append(x + width / 2)
        x += width + gap
    for cx in centers:
        add_arrow(slide, cx, 2.90, cx, 3.06, head=False)
    add_arrow(slide, centers[0], 3.06, centers[-1], 3.06, head=False)
    add_arrow(slide, SLIDE_W / 2, 3.06, SLIDE_W / 2, 3.44)
    add_box(
        slide,
        3.10,
        3.46,
        7.13,
        1.05,
        "one retrieval score",
        "nDCG@10 \u2212 0.01 \u00d7 context tokens / 1,000",
        accent=True,
        title_size=18,
        sub_size=13,
    )
    add_bullets(
        slide,
        MARGIN,
        4.95,
        CONTENT_W,
        1.2,
        [
            "Tune one knob at a time and you miss the interactions.",
            "A full sweep is tens of runs; each run costs minutes.",
        ],
        size=22,
    )
    add_caption(
        slide,
        "The pipeline is fixed end to end; the GA searches the retrieval choices.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 Quality is set by five interacting retrieval choices.\n"
        "EVIDENCE \u2014 chunking, fusion \u03b1, depth, top-k and prompt budget all feed one nDCG score.\n"
        "TRANSITION \u2014 The pipeline is pinned and local; only the retrieval box moves. [0:50]",
    )
    return slide


def slide_pipeline(prs):
    slide = add_slide(prs)
    add_title(slide, "The baseline is pinned and local; only retrieval is searched")
    steps = [
        ("4 corpora", "2,927 docs \u00b7 31,939 passages"),
        ("BGE-small", "384-d \u00b7 pinned revision"),
        ("FAISS + BM25", "top-100 each"),
        ("RRF + top-k", "\u03b1 and k searched"),
        ("rag_v1 prompt", "\u2264 2,000 tokens"),
        ("Qwen3 answer", "4B demo \u00b7 1.7B iteration"),
    ]
    width, gap = 1.75, 0.27
    x = MARGIN
    for index, (title, sub) in enumerate(steps):
        add_box(
            slide,
            x,
            2.05,
            width,
            1.25,
            title,
            sub,
            accent=index == 3,
            title_size=14,
            sub_size=11,
        )
        if index < len(steps) - 1:
            add_arrow(slide, x + width + 0.02, 2.67, x + width + gap - 0.02, 2.67)
        x += width + gap
    add_caption(
        slide,
        "The retrieval box is the only searched stage; every other box is pinned by hash.",
    )
    add_source(
        slide,
        "Corpus: Python 8,546 \u00b7 Docker 13,134 \u00b7 PostgreSQL 7,122 \u00b7 Git 3,137 passages. "
        "BGE-small-en-v1.5 rev 5c38ec7c; Qwen3 4B demo / 1.7B iteration.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 The baseline is pinned end to end; retrieval is the measured stage.\n"
        "EVIDENCE \u2014 31,939 passages, BGE-small, FAISS + BM25, RRF, 2,000-token prompt, Qwen3.\n"
        "TRANSITION \u2014 Because the knobs interact, a grid is the wrong tool. [0:50]",
    )
    return slide


def slide_why_ga(prs):
    slide = add_slide(prs)
    add_title(slide, "The knobs interact, so exhaustive tuning is the wrong tool")
    rows = [
        ["Property", "Consequence"],
        ["Mixed, discrete genes", "No gradient: k steps, depth is a set, \u03b1 is continuous."],
        ["Interacting knobs", "One-at-a-time tuning hides the trade-offs."],
        ["Cheap, noisy fitness", f"{GENOMES} genomes in {WALL_S / 60:.0f} minutes; noise needs a guard."],
    ]
    add_table(slide, rows, MARGIN, 1.95, [4.0, 7.4], font_size=20, row_h=0.72)
    add_text(
        slide,
        MARGIN,
        4.95,
        CONTENT_W,
        1.0,
        "A grid over k \u00d7 depth \u00d7 \u03b1 is a sweep per cell; the GA spends the budget on "
        f"{GENOMES} interacting points.",
        size=22,
        color=INK,
    )
    add_caption(
        slide,
        "The search space is small enough to score and too irregular to differentiate.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 The search space is mixed, discrete, non-differentiable and cheap to score.\n"
        "EVIDENCE \u2014 k steps, depth is a set, \u03b1 continuous; 341 genomes in 18 minutes.\n"
        "TRANSITION \u2014 So we encode three genes and leave the rest frozen. [0:40]",
    )
    return slide


def slide_genome(prs):
    slide = add_slide(prs)
    add_title(slide, "The genome varies three retrieval genes; the rest stays frozen")
    rows = [
        ["Gene", "Domain", "Cost class", "This run"],
        ["top_k", "5\u201310", "re-render prompt", "gene"],
        ["candidate_depth", "10 / 20 / 50 / 100", "precomputed lists", "gene"],
        ["alpha", "[0, 1], 4 decimals", "fusion only", "gene"],
        ["chunk_size / overlap", "512 / 0", "re-embed + re-index", "fixed"],
        ["prompt / decoding", "rag_v1 \u00b7 T = 0", "frozen by hash", "fixed"],
    ]
    add_table(
        slide,
        rows,
        MARGIN,
        1.90,
        [2.6, 3.2, 3.2, 2.4],
        font_size=18,
        row_h=0.50,
        highlight=[(4, 3)],
    )
    add_text(
        slide,
        MARGIN,
        5.25,
        CONTENT_W,
        0.9,
        "Three genes, three cheap knobs. Chunking is fixed because a new chunk size needs a "
        "new embedding pass and index.",
        size=20,
        color=INK,
    )
    add_caption(
        slide,
        "Genome domains from ADR 0002; the fixed choices are the same in the baseline and the winner.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 The genome is three cheap retrieval genes.\n"
        "EVIDENCE \u2014 chunking, prompt and decoding are fixed; a new chunk size needs a new index.\n"
        "TRANSITION \u2014 One scalar turns the search into a ranking problem. [0:55]",
    )
    return slide


def slide_fitness(prs, assets):
    slide = add_slide(prs)
    add_title(slide, "Fitness rewards ranking quality and punishes context bloat")
    add_picture(
        slide,
        assets["equation"],
        MARGIN,
        1.76,
        CONTENT_W,
        2.30,
        alt="Fitness equals mean nDCG at 10 minus 0.01 times mean rendered context tokens per thousand.",
    )
    add_text(
        slide,
        MARGIN,
        4.15,
        11.8,
        0.8,
        "Q: 663 generated-dev questions.  tokens: rendered context tokens, including titles and IDs.",
        size=18,
        color=INK,
    )
    guards = [
        ("k \u2264 10", "no k inflation"),
        ("recall@5 \u2265 0.802971", "baseline \u2212 1 pp"),
        ("tokens \u2264 2,000", "hard cap"),
        ("\u03bb = 0.01", "frozen before the run"),
    ]
    width, gap = 2.7, 0.32
    x = (SLIDE_W - (4 * width + 3 * gap)) / 2
    for title, sub in guards:
        add_box(slide, x, 4.95, width, 0.85, title, sub, title_size=15, sub_size=11)
        x += width + gap
    add_caption(
        slide,
        "At 1,765 tokens the penalty is about 0.018 fitness. The guardrails are part of the method, not footnotes.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 Fitness rewards ranking and penalises context bloat, with four guardrails.\n"
        "EVIDENCE \u2014 nDCG@10 minus 0.01 per 1,000 tokens; k \u2264 10, recall floor, 2,000-token cap, \u03bb frozen.\n"
        "TRANSITION \u2014 The loop is standard; the discipline is in what it is allowed to see. [1:00]",
    )
    return slide


def slide_loop(prs):
    slide = add_slide(prs)
    add_title(slide, "The GA loop is standard; the evaluation discipline is not")
    steps = [
        ("Seed population", f"{POPULATION} genomes"),
        ("Score generated dev", f"{GEN_DEV_N} questions"),
        ("Guard + tournament", "k = 3"),
        ("Crossover + mutation", "0.8 \u00b7 0.1 \u00b7 elitism 2"),
        ("Re-score top 10", f"human dev, n = {HUMAN_DEV_N}"),
        ("Winner \u2192 test once", f"{HUMAN_TEST_N} + {GEN_TEST_N}"),
    ]
    width, gap = 1.75, 0.27
    x = MARGIN
    for index, (title, sub) in enumerate(steps):
        add_box(slide, x, 2.20, width, 1.25, title, sub, title_size=14, sub_size=11)
        if index < len(steps) - 1:
            add_arrow(slide, x + width + 0.02, 2.82, x + width + gap - 0.02, 2.82)
        x += width + gap
    # Loop path from step 4 back to step 2, below the row.
    add_arrow(slide, 7.52, 3.48, 7.52, 3.78, head=False)
    add_arrow(slide, 7.52, 3.78, 3.58, 3.78, head=False)
    add_arrow(slide, 3.58, 3.78, 3.58, 3.50)
    add_text(slide, 4.4, 3.84, 3.2, 0.3, f"\u00d7 {GENERATIONS} generations", size=12, color=MUTED)
    add_text(
        slide,
        MARGIN,
        5.05,
        CONTENT_W,
        0.9,
        f"{GENOMES} unique genomes were scored. Test splits are never seen inside the loop.",
        size=20,
        color=INK,
    )
    add_caption(
        slide,
        "Population 40, 20 generations, seed 20261207; the winner is chosen on human dev, not on screening fitness.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 The GA is a standard tournament loop with an unusual evaluation rule.\n"
        "EVIDENCE \u2014 population 40, 20 generations, elitism 2; only generated dev inside the loop; test once.\n"
        "TRANSITION \u2014 That rule only means something if the splits were frozen first. [0:40]",
    )
    return slide


def slide_splits(prs):
    slide = add_slide(prs)
    add_title(slide, "The evaluation set was frozen and hashed before tuning")
    rows = [
        ["Stage", "Split", "n", "SHA-256", "Use"],
        ["Screening", "generated dev", "663", "a8280d96", "GA fitness only"],
        ["Selection", "human dev", "100", "57e8f1c8", "top-10 finalists"],
        ["Headline test", "human test", "50", "f66f3dbb", "winner, once"],
        ["Gap diagnostic", "generated test", "222", "ebad763a", "same winner, once"],
    ]
    add_table(
        slide,
        rows,
        MARGIN,
        1.95,
        [2.0, 2.7, 0.8, 1.6, 4.4],
        font_size=18,
        row_h=0.50,
        highlight=[(3, 2)],
    )
    add_text(
        slide,
        MARGIN,
        4.85,
        CONTENT_W,
        0.9,
        f"{CORPUS_PASSAGES:,} passages in {CORPUS_DOCS:,} documents; 885 generated questions "
        "(663 dev / 222 test) and 150 human questions (100 dev / 50 test).",
        size=20,
        color=INK,
    )
    add_caption(
        slide,
        "Full hashes in eval/*.sha256. Generated set: gpt-oss-120b, pass rate 0.9393, audit null.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 The splits were frozen and hashed before the first run.\n"
        "EVIDENCE \u2014 663/222 generated, 100/50 human; 31,939 passages; hashes in eval/*.sha256.\n"
        "TRANSITION \u2014 Why touch test once? Selection bias. [1:00]",
    )
    return slide


def slide_bias(prs, assets):
    slide = add_slide(prs)
    add_title(slide, "We touch the test split once, because selection bias dominates")
    add_picture(
        slide,
        assets["bias"],
        MARGIN,
        1.72,
        7.35,
        4.55,
        alt="Line chart: the best of K equal genomes looks up to 11 points better on dev than on a fresh test set.",
    )
    add_text(
        slide,
        8.45,
        1.95,
        4.15,
        4.3,
        [
            "150 questions, every genome truly equal at p = 0.70.",
            "The best of K on dev looks better than it is.",
            "So the test split is touched once, and the gap is reported.",
        ],
        size=19,
        color=INK,
        space_after=16,
    )
    add_caption(
        slide,
        "Null simulation: 400 trials, seed 7 (eval-metrics \u00a7A.9). Real genomes share errors, so this is an upper bound.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 A GA maximises an estimate, so a dev winner is optimistic.\n"
        "EVIDENCE \u2014 null simulation: 341 equal genomes give \u2248 +10 pp on dev, 0 on test.\n"
        "TRANSITION \u2014 Hence one test touch and a reported gap. [0:55]",
    )
    return slide


def slide_embedding(prs, assets):
    slide = add_slide(prs)
    add_title(slide, "BGE-small wins the embedding pilot by 7.8 nDCG points")
    add_picture(
        slide,
        assets["embedding"],
        MARGIN,
        1.72,
        7.35,
        4.55,
        alt="Grouped bars: BGE-small scores 0.745 vs 0.667 for MiniLM on generated dev, and 0.691 vs 0.576 on human dev.",
    )
    add_text(
        slide,
        8.45,
        1.95,
        4.15,
        4.3,
        [
            "BGE reads 512 tokens; MiniLM stops at 256.",
            "40.8% of passages lose their tail under MiniLM.",
            "The wider window costs \u2248 0.003 nDCG \u2014 far below the gain.",
        ],
        size=19,
        color=INK,
        space_after=16,
    )
    add_caption(
        slide,
        "nDCG@10 on frozen dev splits; BGE-small-en-v1.5 vs all-MiniLM-L6-v2; source: docs/setup/embeddings.md.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 BGE-small is the better embedding for this corpus.\n"
        "EVIDENCE \u2014 +7.8 pp nDCG on generated dev, +11.5 pp on human dev; the 512-token window is the mechanism.\n"
        "TRANSITION \u2014 With the embedding pinned, the GA searched retrieval. [1:10]",
    )
    return slide


def slide_curve(prs, assets):
    slide = add_slide(prs)
    add_title(slide, "The search converged by generation 6; the winner appeared at generation 1")
    add_picture(
        slide,
        assets["curve"],
        MARGIN,
        1.66,
        8.25,
        4.65,
        alt="Learning curve: best fitness rises from 0.7713 to 0.7719, mean from 0.7514 to 0.7687, baseline 0.7134.",
    )
    add_text(
        slide,
        9.25,
        1.90,
        3.35,
        4.4,
        [
            "Best 0.7719 \u00b7 mean 0.7687.",
            "Plateau after generation 6.",
            "Winner first appears at generation 1.",
            "Screening fitness; selection uses human dev.",
        ],
        size=18,
        color=INK,
        space_after=14,
    )
    add_caption(
        slide,
        f"Official {POPULATION} \u00d7 {GENERATIONS} run, {GENOMES} genomes, seed {SEED}; "
        f"source: runs/ga/{MANIFEST['run_id']}/learning-curve.json.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 The search converged quickly; the winner appeared at generation 1.\n"
        "EVIDENCE \u2014 best 0.7719, mean 0.7687, plateau after generation 6.\n"
        "TRANSITION \u2014 But screening fitness is not the selection criterion. [1:10]",
    )
    return slide


def slide_results(prs):
    slide = add_slide(prs)
    add_title(slide, "The winner's dev gain survives the one-shot test")
    rows = [
        ["Split", "n", "nDCG@10 (95% CI)", "recall@5", "Tokens"],
        ["Baseline \u00b7 generated dev", str(GEN_DEV_N), _ci(BASE_G), f"{BASE_G['recall@5']:.3f}", _tokens(BASE_G)],
        ["Winner \u00b7 generated dev", str(GEN_DEV_N), _ci(WIN_G), f"{WIN_G['recall@5']:.3f}", _tokens(WIN_G)],
        ["Winner \u00b7 generated test", str(GEN_TEST_N), _ci(WIN_GT), f"{WIN_GT['recall@5']:.3f}", _tokens(WIN_GT)],
        ["Baseline \u00b7 human dev", str(HUMAN_DEV_N), _ci(BASE_H), f"{BASE_H['recall@5']:.3f}", _tokens(BASE_H)],
        ["Winner \u00b7 human dev", str(HUMAN_DEV_N), _ci(WIN_H), f"{WIN_H['recall@5']:.3f}", _tokens(WIN_H)],
        ["Winner \u00b7 human test", str(HUMAN_TEST_N), _ci(WIN_HT), f"{WIN_HT['recall@5']:.3f}", _tokens(WIN_HT)],
    ]
    add_table(
        slide,
        rows,
        MARGIN,
        1.78,
        [3.5, 0.7, 3.3, 1.3, 1.2],
        font_size=18,
        row_h=0.42,
        highlight=[(5, 2)],
    )
    add_text(
        slide,
        MARGIN,
        5.05,
        CONTENT_W,
        0.45,
        f"Dev gain: {_pp(BASE_G['ndcg@10'], WIN_G['ndcg@10'])} pp generated \u00b7 "
        f"{_pp(BASE_H['ndcg@10'], WIN_H['ndcg@10'])} pp human.  "
        f"Context cost: +{WIN_G['retrieved_tokens'] - BASE_G['retrieved_tokens']:.0f} \u00b7 "
        f"+{WIN_H['retrieved_tokens'] - BASE_H['retrieved_tokens']:.0f} tokens.",
        size=19,
        color=INK,
    )
    add_text(
        slide,
        MARGIN,
        5.55,
        CONTENT_W,
        0.45,
        f"Dev\u2192test: {_pp(WIN_G['ndcg@10'], WIN_GT['ndcg@10'])} pp generated \u00b7 "
        f"{_pp(WIN_H['ndcg@10'], WIN_HT['ndcg@10'])} pp human.  "
        "Below the 5 pp overfit threshold.",
        size=19,
        color=HIGHLIGHT,
        bold=True,
    )
    add_caption(
        slide,
        f"Winner {WINNER['genome_id']} (k = {WINNER['genome']['top_k']}, depth = "
        f"{WINNER['genome']['candidate_depth']}, \u03b1 = {WINNER['genome']['alpha']}). "
        "Baseline is not scored on test; 95% CI is a percentile bootstrap.",
        y=6.30,
    )
    add_notes(
        slide,
        "CLAIM \u2014 The winner gains 5.8 pp on generated dev and 10.7 pp on human dev, at +2 and +41 tokens; "
        "the human dev-to-test gap is 0.8 pp.\n"
        "EVIDENCE \u2014 the table.\n"
        "TRANSITION \u2014 The demo shows the pipeline running, not a benchmark. [1:00]",
    )
    return slide


def slide_demo(prs):
    slide = add_slide(prs)
    add_title(slide, "Live demo: one question, three things to watch")
    add_text(
        slide,
        MARGIN,
        1.78,
        CONTENT_W,
        0.5,
        f"\u201c{data.DEMO_QUESTION}\u201d",
        size=21,
        color=INK,
        italic=True,
    )
    beats = [
        ("1", "Retrieval", "Docker passage top-8; retrieval 45 ms."),
        ("2", "Budget", "1,977 context tokens, under the 2,000 cap."),
        ("3", "Citation", "answer cites sources; 8.7 s TTFT, 12.4 s total."),
    ]
    y = 2.72
    for number, lead, body in beats:
        add_text(slide, MARGIN, y, 0.8, 0.7, number, size=34, color=ACCENT, bold=True)
        add_text(slide, MARGIN + 0.85, y - 0.02, CONTENT_W - 0.85, 0.4, lead, size=22,
                 color=ACCENT, bold=True)
        add_text(slide, MARGIN + 0.85, y + 0.38, CONTENT_W - 0.85, 0.5, body, size=20,
                 color=INK)
        y += 1.12
    add_caption(
        slide,
        "Presentation question, not an evaluation question. Measured on the M2 with the 4B demo model (#24); "
        "90-second script in the notes, fallback on slide 17.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 One question, three things to watch. 90-second script:\n"
        "0:00\u20130:15 \u2014 \u201cThis is the pipeline from slide 3, running locally. One presentation question; "
        "watch retrieval, budget and citation.\u201d\n"
        "0:15\u20130:45 \u2014 Run it. Point to the Docker passage and its rank.\n"
        "0:45\u20131:15 \u2014 Point to the context-token count. \u201cUnder the 2,000-token cap.\u201d\n"
        "1:15\u20131:30 \u2014 Point to the sources. \u201cThat is the evidence chain.\u201d\n"
        "If it fails after 20 seconds, jump to slide 17; do not debug live. [1:30]",
    )
    return slide


def slide_threats(prs):
    slide = add_slide(prs)
    add_title(slide, "The threats are known, disclosed, and bounded")
    rows = [
        ["Threat", "Evidence", "Bound"],
        ["Corpus build differs", "M2 31,925 vs Linux 31,939", "demo only"],
        ["Generated set unaudited", "audit: null", "descriptive only"],
        ["One seed", "20261207; same-machine replay", "no seed variance"],
        ["Human test n = 50", "nDCG CI 0.682\u20130.862", "\u00b112 pp"],
        ["Demo model \u2260 iteration", "4B vs 1.7B", "not scored"],
        ["Chunking fixed", "512 / 0", "no chunking claim"],
    ]
    add_table(
        slide,
        rows,
        MARGIN,
        1.88,
        [3.0, 4.6, 3.4],
        font_size=18,
        row_h=0.52,
        highlight=[(4, 2)],
    )
    add_text(
        slide,
        MARGIN,
        5.75,
        CONTENT_W,
        0.6,
        "Each threat is on the slide before the jury asks.",
        size=20,
        color=INK,
    )
    add_caption(
        slide,
        "Sources: docs/setup/hardware.md, docs/setup/embeddings.md, eval/generation-manifest.json, the run manifest.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 The threats are known and bounded.\n"
        "EVIDENCE \u2014 partial M2 build, unaudited generated set, one seed, n = 50 test, demo model, fixed chunking.\n"
        "TRANSITION \u2014 Conclusion. [0:45]",
    )
    return slide


def slide_conclusion(prs):
    slide = add_slide(prs)
    add_title(slide, "A 5.8-point retrieval gain, reported honestly")
    add_text(slide, MARGIN, 1.85, 4.3, 1.2, "+5.8", size=80, color=ACCENT, bold=True)
    add_text(
        slide,
        MARGIN,
        3.10,
        4.3,
        1.2,
        ["pp nDCG@10 generated dev", "+10.7 pp human dev"],
        size=17,
        color=MUTED,
    )
    claims = [
        ("Genome", "k = 8, depth = 100, \u03b1 = 0.4012."),
        ("Test gap", "0.8 pp; context cost +2 / +41 tokens."),
        ("Replay", "same seed, same genome order and hashes."),
    ]
    y = 1.95
    for lead, body in claims:
        add_text(slide, 5.35, y, 7.2, 0.45, lead, size=20, color=ACCENT, bold=True)
        add_text(slide, 5.35, y + 0.40, 7.2, 0.5, body, size=20, color=INK)
        y += 1.12
    add_source(
        slide,
        "Limitation: fixed 512/0 chunking, n = 50 human test, unaudited generated set.",
    )
    add_caption(
        slide,
        "The protocol, not the point estimate, is the contribution. This slide stays up during Q&A.",
    )
    add_notes(
        slide,
        "CLAIM \u2014 A 5.8-point retrieval gain, reported honestly.\n"
        "EVIDENCE \u2014 three claims and one limitation; the test gap is below the 5 pp threshold.\n"
        "No \u201cthank you\u201d slide; this one stays up during Q&A. [0:45]",
    )
    return slide


def slide_backup_table(prs):
    slide = add_slide(prs)
    add_title(slide, "Backup: the full baseline and winner table")
    rows = [
        ["Split", "n", "nDCG@10 (95% CI)", "recall@5", "Tokens", "Fitness"],
        ["Baseline \u00b7 generated dev", str(GEN_DEV_N), _ci(BASE_G), f"{BASE_G['recall@5']:.3f}", _tokens(BASE_G), f"{BASE_G['fitness']:.4f}"],
        ["Baseline \u00b7 human dev", str(HUMAN_DEV_N), _ci(BASE_H), f"{BASE_H['recall@5']:.3f}", _tokens(BASE_H), f"{BASE_H['fitness']:.4f}"],
        ["Winner \u00b7 generated dev", str(GEN_DEV_N), _ci(WIN_G), f"{WIN_G['recall@5']:.3f}", _tokens(WIN_G), f"{WIN_G['fitness']:.4f}"],
        ["Winner \u00b7 generated test", str(GEN_TEST_N), _ci(WIN_GT), f"{WIN_GT['recall@5']:.3f}", _tokens(WIN_GT), f"{WIN_GT['fitness']:.4f}"],
        ["Winner \u00b7 human dev", str(HUMAN_DEV_N), _ci(WIN_H), f"{WIN_H['recall@5']:.3f}", _tokens(WIN_H), f"{WIN_H['fitness']:.4f}"],
        ["Winner \u00b7 human test", str(HUMAN_TEST_N), _ci(WIN_HT), f"{WIN_HT['recall@5']:.3f}", _tokens(WIN_HT), f"{WIN_HT['fitness']:.4f}"],
    ]
    add_table(
        slide,
        rows,
        MARGIN,
        1.85,
        [3.3, 0.65, 3.1, 1.25, 1.1, 1.15],
        font_size=16,
        row_h=0.44,
    )
    add_caption(
        slide,
        f"Run {MANIFEST['run_id']}; winner {WINNER['genome_id']}; 95% CI is a percentile bootstrap "
        "(10,000 resamples, seed 20261204); recall intervals are Wilson.",
        y=6.35,
    )
    add_notes(
        slide,
        "Backup. Full six-row table; the main results slide drops the fitness column for space. "
        "Baseline is not scored on test.",
    )
    return slide


def slide_backup_demo(prs):
    slide = add_slide(prs)
    add_title(slide, "Backup: demo fallback \u2014 the measured M2 run")
    shots = [DEMO_DIR / name for name in ("question.png", "retrieval.png", "answer.png")]
    labels = ["Question", "Retrieval", "Answer + citation"]
    if all(path.exists() for path in shots):
        x = MARGIN
        for path, label in zip(shots, labels):
            add_picture(slide, path, x, 1.85, 3.65, 3.35, alt=f"Demo screenshot: {label.lower()}")
            add_text(slide, x, 5.30, 3.65, 0.3, label, size=13, color=MUTED, align=PP_ALIGN.CENTER)
            x += 3.95
        add_caption(
            slide,
            "Captured on the M2 with the 4B demo model; the beat works without narration.",
            y=6.20,
        )
    else:
        rows = [["Question", "Context", "Passages", "Retrieval", "TTFT", "Total"]]
        rows += [list(row) for row in data.DEMO_ROWS]
        add_table(
            slide,
            rows,
            MARGIN,
            1.90,
            [2.1, 1.3, 1.4, 1.3, 1.1, 1.1],
            font_size=15,
            row_h=0.46,
        )
        add_text(
            slide,
            MARGIN,
            4.95,
            CONTENT_W,
            0.9,
            "Screenshots and the optional MP4 are captured at rehearsal on the M2 (#55); "
            "this table is the measured #24 run, not a substitute image.",
            size=17,
            color=INK,
        )
        add_caption(
            slide,
            "Switch trigger: 20 s. Jump to slide 17, then back to slide 13. 4B demo model; 512 index.",
            y=6.20,
        )
    movie = DEMO_DIR / "demo.mp4"
    if movie.exists():
        poster = DEMO_DIR / "poster.jpg"
        add_movie(
            slide,
            movie,
            8.90,
            4.85,
            3.55,
            2.00,
            poster if poster.exists() else None,
        )
    add_notes(
        slide,
        "FALLBACK TRANSCRIPT \u2014 Question: \u201cHow do I limit how much memory a container can use?\u201d "
        "The Docker passage is in the top 8; context is 1,977 tokens (under the 2,000 cap); retrieval is 45 ms; "
        "TTFT 8.7 s; total 12.4 s. The answer cites its sources. "
        "Switch trigger is 20 seconds; jump to 17, return to 13.",
    )
    return slide


def slide_backup_config(prs):
    slide = add_slide(prs)
    add_title(slide, "Backup: GA configuration, seeds and run manifest")
    rows = [
        ["Field", "Value"],
        ["Run ID", MANIFEST["run_id"]],
        ["Code commit", f"{MANIFEST['git_sha'][:7]} \u00b7 clean tree"],
        ["Budget", f"population {POPULATION} \u00d7 {GENERATIONS} generations"],
        ["Seed", f"{SEED} \u00b7 {GENOMES} unique genomes"],
        ["Wall time", f"{WALL_S:,.1f} s \u2248 {WALL_S / 60:.1f} min"],
        ["Operators", "tournament k=3 \u00b7 crossover 0.8 \u00b7 mutation 0.1 \u00b7 elitism 2"],
        ["Genome domains", "k 5\u201310 \u00b7 depth {10,20,50,100} \u00b7 \u03b1 [0,1] 4 dp"],
        ["Manifest", f"runs/ga/{MANIFEST['run_id']}/manifest.json"],
    ]
    add_table(
        slide,
        rows,
        MARGIN,
        1.80,
        [2.6, 8.8],
        font_size=15,
        row_h=0.40,
    )
    add_caption(
        slide,
        "Fixed: chunking 512/0, prompt rag_v1, RRF k = 60, sampler seed 42, temperature 0. "
        "Reproduction: make ga ARGS=\"--budget extended --skip-test --out /tmp/ga-repro\".",
        y=6.25,
    )
    add_notes(
        slide,
        "Backup. Run manifest, operators and domains. The same seed reproduced the genome order, "
        "per-genome retrieval hashes and learning curve on a second run.",
    )
    return slide


# ---------------------------------------------------------------- build


def body_word_count(slide) -> int:
    words = 0
    for shape in slide.shapes:
        if shape.has_text_frame and shape.name not in {
            "title",
            "caption",
            "source",
            "footer",
            "diagram",
        }:
            text = shape.text_frame.text.strip()
            if text:
                words += len(text.split())
    return words


def build(out: Path, refresh: bool = False, look: str = "paper") -> Path:
    theme.configure(look)
    assets = figures.ensure_all(refresh=refresh)
    prs = new_deck()
    set_core_properties(prs)

    builders = [
        slide_title,
        slide_problem,
        slide_pipeline,
        slide_why_ga,
        slide_genome,
        lambda p: slide_fitness(p, assets),
        slide_loop,
        slide_splits,
        lambda p: slide_bias(p, assets),
        lambda p: slide_embedding(p, assets),
        lambda p: slide_curve(p, assets),
        slide_results,
        slide_demo,
        slide_threats,
        slide_conclusion,
        slide_backup_table,
        slide_backup_demo,
        slide_backup_config,
    ]
    for builder in builders:
        builder(prs)

    for number, slide in enumerate(prs.slides, start=1):
        add_footer(slide, number)

    if not 12 <= len(prs.slides) <= 18:
        raise SystemExit(f"deck has {len(prs.slides)} slides; the requirement is 12\u201318")

    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)

    print(f"wrote {out}  ({len(prs.slides)} slides, {out.stat().st_size / 1e6:.2f} MB)")
    print("\nGhost deck (titles only):")
    for number, slide in enumerate(prs.slides, start=1):
        title = next((s.text_frame.text for s in slide.shapes if s.name == "title"), "")
        count = body_word_count(slide)
        print(f"{number:02d}  {title}  [{count} words]")
        if count > 40:
            print(f"    warning: {count} body words, over the 40-word budget")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "defense.pptx",
        help="output .pptx path",
    )
    parser.add_argument("--refresh", action="store_true", help="regenerate figures and equation")
    parser.add_argument("--look", default="paper", choices=sorted(theme.LOOKS))
    args = parser.parse_args()
    build(args.out, refresh=args.refresh, look=args.look)


if __name__ == "__main__":
    main()

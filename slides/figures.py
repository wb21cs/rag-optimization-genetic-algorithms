"""Deterministic figures and the fitness equation for the defense deck.

Reads the committed GA run record through ``data.py`` and writes 300 DPI PNGs
into ``slides/assets``. No network, no random draws: the selection-bias series
is transcribed from the committed simulation table.

Run directly to refresh: ``uv run python slides/figures.py --refresh``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import data
import theme

ASSETS = Path(__file__).resolve().parent / "assets"
FIG_DIR = ASSETS / "figures"
EQ_DIR = ASSETS / "equations"


def _hex(value: str) -> str:
    return "#" + value


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": theme.FONT,
            "font.size": 12,
            "axes.edgecolor": _hex(theme.HAIRLINE),
            "axes.labelcolor": _hex(theme.INK),
            "xtick.color": _hex(theme.MUTED),
            "ytick.color": _hex(theme.MUTED),
            "text.color": _hex(theme.INK),
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        }
    )


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return path


def build_embedding(path: Path | None = None) -> Path:
    """Grouped horizontal bars: BGE vs MiniLM nDCG@10 on the two dev splits."""
    _style()
    path = path or FIG_DIR / "embedding-pilot.png"
    ink, muted, accent = _hex(theme.INK), _hex(theme.MUTED), _hex(theme.ACCENT)
    gray = _hex(theme.BASELINE_SERIES)

    rows = [
        ("Generated dev", "generated_dev", 3.0, 2.5),
        ("Human dev", "human_dev", 1.2, 0.7),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bar_h = 0.34
    for label, key, y_bge, y_mini in rows:
        values = data.PILOT[key]
        ax.barh(y_bge, values["bge"], height=bar_h, color=accent)
        ax.barh(y_mini, values["minilm"], height=bar_h, color=gray)
        ax.text(values["bge"] + 0.012, y_bge, f"{values['bge']:.3f}", va="center",
                fontsize=12, fontweight="bold", color=accent)
        ax.text(values["minilm"] + 0.012, y_mini, f"{values['minilm']:.3f}", va="center",
                fontsize=12, color=muted)
        ax.text(0.0, y_bge + 0.44, f"{label} (n = {values['n']})", fontsize=12,
                fontweight="bold", color=ink)
        delta = (values["bge"] - values["minilm"]) * 100
        ax.text(0.92, (y_bge + y_mini) / 2, f"\u0394 +{delta:.1f} pp", va="center",
                ha="right", fontsize=11, fontweight="bold", color=_hex(theme.HIGHLIGHT))

    ax.set_yticks([3.0, 2.5, 1.2, 0.7])
    ax.set_yticklabels(["BGE-small", "MiniLM", "BGE-small", "MiniLM"], fontsize=12, color=ink)
    ax.set_xlim(0, 0.92)
    ax.set_ylim(0.25, 3.72)
    ax.set_xlabel("nDCG@10 (k = 10)", fontsize=12, color=muted)
    ax.tick_params(axis="both", length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])
    return _save(fig, path)


def build_learning_curve(run: dict, path: Path | None = None) -> Path:
    """Best and mean generated-dev fitness per generation, with the baseline."""
    _style()
    path = path or FIG_DIR / "learning-curve.png"
    ink, muted, accent = _hex(theme.INK), _hex(theme.MUTED), _hex(theme.ACCENT)
    gray, amber = _hex(theme.BASELINE_SERIES), _hex(theme.HIGHLIGHT)

    curve = run["curve"]
    gens = [row["generation"] for row in curve]
    best = [row["best_fitness"] for row in curve]
    mean = [row["mean_fitness"] for row in curve]
    baseline = run["manifest"]["baseline"]["generated_dev"]["fitness"]

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(gens, best, color=accent, linewidth=2.4, marker="o", markersize=4, label="best")
    ax.plot(gens, mean, color=gray, linewidth=2.0, linestyle="--", label="mean")
    ax.axhline(baseline, color=amber, linewidth=1.4, linestyle=":", label="baseline")
    ax.text(gens[-1] + 0.45, best[-1], f"best {best[-1]:.4f}", va="center",
            fontsize=11, fontweight="bold", color=accent)
    ax.text(gens[-1] + 0.45, mean[-1], f"mean {mean[-1]:.4f}", va="center",
            fontsize=11, color=muted)
    ax.text(gens[-1] + 0.45, baseline + 0.0008, f"baseline {baseline:.4f}", va="bottom",
            fontsize=11, color=amber)
    ax.annotate(
        "winner first appears (gen 1)",
        xy=(1, best[1]),
        xytext=(3.4, 0.7755),
        fontsize=11,
        color=ink,
        arrowprops={"arrowstyle": "-", "color": muted, "linewidth": 1.0},
    )
    ax.set_xlim(-0.4, 26.0)
    ax.set_ylim(0.705, 0.779)
    ax.set_xlabel("Generation", fontsize=12, color=muted)
    ax.set_ylabel("Generated-dev fitness", fontsize=12, color=muted)
    ax.tick_params(axis="both", length=0, labelsize=11)
    ax.set_xticks([0, 5, 10, 15, 19])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return _save(fig, path)


def build_bias(path: Path | None = None) -> Path:
    """Null simulation: best-of-K dev score minus a fresh-test score."""
    _style()
    path = path or FIG_DIR / "selection-bias.png"
    ink, muted, accent = _hex(theme.INK), _hex(theme.MUTED), _hex(theme.ACCENT)
    amber = _hex(theme.HIGHLIGHT)

    ks = [row[0] for row in data.BIAS]
    optimism = [row[1] for row in data.BIAS]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(ks, optimism, color=accent, linewidth=2.2, marker="o", markersize=5)
    for x, y in zip(ks, optimism):
        ax.annotate(f"+{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=10, color=ink)
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{int(value)}"))
    ax.minorticks_off()
    ax.set_xlim(15, 1300)
    ax.set_ylim(0, 13)
    ax.axvline(341, color=amber, linewidth=1.2, linestyle="--")
    ax.annotate(
        "341 genomes \u2248 +10 pp",
        xy=(341, 10.2),
        xytext=(70, 11.6),
        fontsize=11,
        fontweight="bold",
        color=amber,
        arrowprops={"arrowstyle": "->", "color": amber, "linewidth": 1.0},
    )
    ax.set_xlabel("K genomes scored on dev", fontsize=12, color=muted)
    ax.set_ylabel("Best dev \u2212 fresh test (pp)", fontsize=12, color=muted)
    ax.tick_params(axis="both", length=0, labelsize=11)
    return _save(fig, path)


EQUATION_TEX = r"""
\documentclass[12pt]{article}
\usepackage[margin=2pt]{geometry}
\usepackage{amsmath}
\usepackage{xcolor}
\pagestyle{empty}
\begin{document}
\color[HTML]{111827}
\hspace*{8pt}$\displaystyle
\begin{aligned}
\operatorname{fitness}(g)
&= \frac{1}{|Q|}\sum_{q\in Q}\operatorname{nDCG@10}(q;g)\\
&\quad -0.01\cdot\frac{1}{|Q|}\sum_{q\in Q}
\frac{\operatorname{tokens}(q;g)}{1000}
\end{aligned}$
\end{document}
""".strip()


def build_equation(path: Path | None = None, refresh: bool = False) -> Path:
    """Render the fitness formula with MiKTeX at 600 DPI; fall back to mathtext."""
    path = path or EQ_DIR / "fitness.png"
    if path.exists() and not refresh:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    work = path.parent / "_latex"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    tex = work / "fitness.tex"
    tex.write_text(EQUATION_TEX + "\n", encoding="utf-8")
    try:
        for command in (
            ["latex", "-interaction=nonstopmode", "-halt-on-error", "fitness.tex"],
            ["dvipng", "-D", "600", "-T", "tight", "-bg", "Transparent",
             "fitness.dvi", "-o", "fitness.png"],
        ):
            result = subprocess.run(command, cwd=work, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(result.stdout[-1500:] + result.stderr[-1500:])
        shutil.copyfile(work / "fitness.png", path)
    except (OSError, RuntimeError) as error:
        print(f"warning: LaTeX equation failed ({error}); using mathtext fallback")
        _equation_fallback(path)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return path


def _equation_fallback(path: Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(9.2, 1.5))
    ax.axis("off")
    formula = (
        r"$\mathrm{fitness}(g)=\frac{1}{|Q|}\sum_{q\in Q}\mathrm{nDCG@10}(q;g)"
        r"-0.01\cdot\frac{1}{|Q|}\sum_{q\in Q}\frac{\mathrm{tokens}(q;g)}{1000}$"
    )
    ax.text(0.5, 0.5, formula, ha="center", va="center", fontsize=22, color=_hex(theme.INK))
    _save(fig, path)


def ensure_all(refresh: bool = False) -> dict[str, Path]:
    """Generate the figures and equation if missing (or always with refresh)."""
    run = data.validate()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    targets = {
        "embedding": FIG_DIR / "embedding-pilot.png",
        "curve": FIG_DIR / "learning-curve.png",
        "bias": FIG_DIR / "selection-bias.png",
    }
    builders = {
        "embedding": lambda: build_embedding(targets["embedding"]),
        "curve": lambda: build_learning_curve(run, targets["curve"]),
        "bias": lambda: build_bias(targets["bias"]),
    }
    for key, target in targets.items():
        if refresh or not target.exists():
            builders[key]()
    equation = build_equation(EQ_DIR / "fitness.png", refresh=refresh)
    targets["equation"] = equation
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ASSETS, help="asset directory")
    parser.add_argument("--refresh", action="store_true", help="rebuild every asset")
    parser.add_argument("--look", default="paper", choices=sorted(theme.LOOKS))
    args = parser.parse_args()
    theme.configure(args.look)
    global FIG_DIR, EQ_DIR
    FIG_DIR = args.out / "figures"
    EQ_DIR = args.out / "equations"
    for key, path in ensure_all(refresh=args.refresh).items():
        print(f"{key:10s} {path}")


if __name__ == "__main__":
    main()

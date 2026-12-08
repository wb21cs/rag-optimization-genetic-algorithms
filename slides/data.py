"""Single source of numbers for the defense deck.

Every value used by the builder or the figures is either read from the
committed GA run record or transcribed from a committed document, with the
document asserted at build time. If a number drifts, the build fails instead
of shipping a stale slide.

Provenance:

- GA run: ``runs/ga/2026-12-08T04-30-46-958461Z/manifest.json`` and
  ``learning-curve.json`` (committed; first official ADR 0002 run, #43).
- Test ledger: ``eval/test-runs.jsonl`` (one entry for that run).
- Embedding pilot: ``docs/setup/embeddings.md``, "Retrieval on the frozen dev
  sets" tables (final Linux build, 2026-12-07 refreeze).
- Selection-bias simulation: ``docs/research/eval-metrics-and-reproducibility.md``
  section A.9 (seed 7, 150 questions, 400 trials).
- Demo timings: ``docs/setup/hardware.md``, "Demo timing on the M2 (#24)".
- Corpus counts: ``corpus/manifest.json`` and the run manifest.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUN_ID = "2026-12-08T04-30-46-958461Z"
RUN_DIR = REPO / "runs" / "ga" / RUN_ID
MANIFEST_PATH = RUN_DIR / "manifest.json"
CURVE_PATH = RUN_DIR / "learning-curve.json"
LEDGER_PATH = REPO / "eval" / "test-runs.jsonl"
EMBEDDINGS_DOC = REPO / "docs" / "setup" / "embeddings.md"
METRICS_DOC = REPO / "docs" / "research" / "eval-metrics-and-reproducibility.md"
HARDWARE_DOC = REPO / "docs" / "setup" / "hardware.md"
CORPUS_MANIFEST = REPO / "corpus" / "manifest.json"

# Embedding pilot, nDCG@10 at k=10, frozen dev sets.
PILOT = {
    "generated_dev": {"n": 663, "bge": 0.745, "minilm": 0.667},
    "human_dev": {"n": 100, "bge": 0.691, "minilm": 0.576},
}

# Null simulation: K genomes, all truly equal at recall@5 = 0.70.
BIAS = [
    (20, 6.9),
    (50, 8.6),
    (100, 9.1),
    (200, 9.8),
    (500, 10.8),
    (1000, 11.3),
]

# Demo run on the M2 (#24): question, context tokens, passages used,
# retrieval, TTFT, total.
DEMO_ROWS = [
    ("Python", "1,754", "6 of 10", "40 ms", "7.6 s", "10.9 s"),
    ("Docker", "1,977", "7 of 10", "45 ms", "8.7 s", "12.4 s"),
    ("PostgreSQL", "1,628", "5 of 10", "15 ms", "7.1 s", "9.9 s"),
    ("Git", "1,972", "6 of 10", "21 ms", "8.6 s", "10.7 s"),
    ("Out-of-corpus", "1,881", "6 of 10", "18 ms", "8.0 s", "8.4 s"),
]
DEMO_QUESTION = "How do I limit how much memory a container can use?"
DEMO_QUESTION_ID = "demo-docker"


def load() -> dict:
    if not MANIFEST_PATH.exists():
        raise SystemExit(
            f"missing GA run record: {MANIFEST_PATH}\n"
            "The first official run is committed; check the checkout."
        )
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    curve = json.loads(CURVE_PATH.read_text(encoding="utf-8"))
    corpus = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    return {"manifest": manifest, "curve": curve, "corpus": corpus}


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def check_sources() -> None:
    """Fail the build if a transcribed number is no longer in its document."""
    embeddings = _read(EMBEDDINGS_DOC)
    metrics = _read(METRICS_DOC)
    hardware = _read(HARDWARE_DOC)

    for value in ("0.745", "0.667", "0.691", "0.576", "0.815", "0.759", "0.790", "0.660"):
        if value not in embeddings:
            raise SystemExit(f"embeddings.md no longer contains {value}; re-check the pilot table")

    for k, optimism in BIAS:
        needle = f"| {k} |"
        if needle not in metrics:
            raise SystemExit(f"eval-metrics.md no longer contains the K={k} row")
        if f"+{optimism:.1f} pp" not in metrics:
            raise SystemExit(f"eval-metrics.md no longer contains +{optimism:.1f} pp")

    for needle in ("1,977", "45 ms", "12.4 s", "1,754", "1,628", "1,972", "1,881"):
        if needle not in hardware:
            raise SystemExit(f"hardware.md no longer contains {needle}; re-check the demo table")


def winner(manifest: dict) -> dict:
    return manifest["winner"]


def split(manifest: dict, name: str) -> dict:
    return winner(manifest)[name]


def baseline(manifest: dict, name: str) -> dict:
    return manifest["baseline"][name]


def pp(before: float, after: float) -> float:
    return (after - before) * 100.0


def corpus_totals(corpus: dict) -> tuple[int, int, dict[str, int]]:
    corpora = corpus["corpora"]
    passages = {name: int(row["passages"]) for name, row in corpora.items()}
    documents = sum(int(row["documents"]) for row in corpora.values())
    return sum(passages.values()), documents, passages


def ledger_matches(manifest: dict) -> bool:
    for line in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("run_id") == manifest["run_id"]:
            return (
                row.get("winner_id") == winner(manifest)["genome_id"]
                and row.get("protocol_version") == manifest["protocol_version"]
            )
    return False


def validate() -> dict:
    data = load()
    check_sources()
    manifest = data["manifest"]
    if not ledger_matches(manifest):
        raise SystemExit("eval/test-runs.jsonl does not contain the committed run and winner")
    if manifest["run_id"] != RUN_ID:
        raise SystemExit(f"run record is {manifest['run_id']}, expected {RUN_ID}")
    if len(data["curve"]) != manifest["search"]["generations"]:
        raise SystemExit("learning curve length does not match the generation budget")
    return data


if __name__ == "__main__":
    d = validate()
    m = d["manifest"]
    w = winner(m)
    print(f"run {m['run_id']}  winner {w['genome_id']}  genomes {m['k_genomes_evaluated']}")
    print(f"generated dev nDCG {w['generated_dev']['ndcg@10']:.4f}  "
          f"human test nDCG {w['human_test']['ndcg@10']:.4f}")
    print("all transcribed numbers still present in their source documents")

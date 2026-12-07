#!/usr/bin/env python3
"""Author, validate and freeze the human evaluation set (issue #9).

Workflow:

    sample    draw a deterministic review sheet of candidate passages
    resolve   resolve one quote to its support span (the authoring tool)
    build     compile ``data/human-eval/drafts.jsonl`` into ``eval/questions.jsonl``
    split     (re)assign dev/test by seed, stratified by domain and difficulty
    validate  schema, counts, span resolution and question hygiene
    freeze    write ``eval/questions.sha256`` (full file + per-split)

The drafts file is a working file under the git-ignored ``data/`` tree: it keeps
the answering quote, which the committed file does not. ``build`` resolves each
quote against the normalized document, so the committed ``support_span`` is
always a real, unique offset pair rather than hand-typed numbers.

Nothing here calls a model. The questions are written by a human; this script
only checks them and turns quotes into offsets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_OUT = ROOT / "corpus" / "out"
PASSAGES = CORPUS_OUT / "passages.jsonl"
EVAL = ROOT / "eval"
QUESTIONS = EVAL / "questions.jsonl"
HASHES = EVAL / "questions.sha256"
WORK = ROOT / "data" / "human-eval"
DRAFTS = WORK / "drafts.jsonl"
CANDIDATES = WORK / "candidates.jsonl"

SEED = 20261207
DOMAIN_TARGETS = {"python": 38, "postgres": 38, "docker": 37, "git": 37}
DEV_TARGETS = {"python": 25, "postgres": 25, "docker": 25, "git": 25}
DIFFICULTIES = ("easy", "medium", "hard")
DIFFICULTY_SHARE = {"easy": 0.30, "medium": 0.50, "hard": 0.20}

QUESTION_MIN_WORDS, QUESTION_MAX_WORDS = 6, 40
QUOTE_MIN_WORDS = 6
PASSAGE_MIN_WORDS, PASSAGE_MAX_WORDS = 60, 450
PASSAGE_MAX_CODE = 0.5

ARTIFACT_RE = re.compile(
    r"\b(the passage|the text|according to the above|this excerpt|"
    r"the provided (?:text|passage)|in the passage)\b",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"[A-Za-z0-9_]+")
GENERIC_HEADINGS = {"introduction", "summary", "overview", "example", "examples", "notes"}
REQUIRED = (
    "id",
    "question",
    "section_id",
    "support_span",
    "domain",
    "difficulty",
    "author",
    "split",
)


# ── small utilities ────────────────────────────────────────────────────────


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def jsonl_bytes(items: list[dict]) -> bytes:
    return b"".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        for item in items
    )


def write_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(jsonl_bytes(items))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_ratio(text: str) -> float:
    total = len(text)
    if not total:
        return 1.0
    inside = 0
    fenced = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("```"):
            fenced = not fenced
            inside += len(line)
        elif fenced or line.startswith("    ") or line.startswith("\t"):
            inside += len(line)
    return inside / total


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.casefold())


def word_offsets(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0).casefold(), m.start(), m.end()) for m in WORD_RE.finditer(text)]


def domain_of(section_id: str) -> str:
    return section_id.split("/", 1)[0]


def normalized_path(section_id: str) -> Path:
    """Map ``<corpus>/<doc_path>#<heading>`` to ``normalized/<corpus>/<doc_path>.md``."""
    prefix = section_id.split("#", 1)[0]
    corpus, doc_path = prefix.split("/", 1)
    return CORPUS_OUT / "normalized" / corpus / f"{doc_path}.md"


# ── corpus ─────────────────────────────────────────────────────────────────


def load_passages() -> list[dict]:
    if not PASSAGES.exists():
        sys.exit(f"{PASSAGES} missing; build the corpus first (see corpus/README.md)")
    return read_jsonl(PASSAGES)


def eligible(row: dict) -> bool:
    count = len(row["text"].split())
    return (
        PASSAGE_MIN_WORDS <= count <= PASSAGE_MAX_WORDS
        and code_ratio(row["text"]) <= PASSAGE_MAX_CODE
    )


def sections_of(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["section_id"]].append(row)
    return {sid: sorted(items, key=lambda r: r["ordinal"]) for sid, items in grouped.items()}


def section_bounds(rows: list[dict], section_id: str) -> tuple[int, int]:
    items = [row for row in rows if row["section_id"] == section_id]
    if not items:
        sys.exit(f"unknown section_id: {section_id}")
    return min(row["char_start"] for row in items), max(row["char_end"] for row in items)


def generated_sections() -> set[str]:
    return {row["section_id"] for row in read_jsonl(EVAL / "generated.jsonl")}


def sample_domain(rows: list[dict], domain: str, count: int, exclude: set[str]) -> list[dict]:
    """At most one passage per section, deterministic for (seed, domain)."""
    pool = [row for row in rows if row["corpus"] == domain and eligible(row)]
    grouped = sections_of(pool)
    sections = sorted(sid for sid in grouped if sid not in exclude)
    rng = random.Random(f"{SEED}-human-{domain}")
    rng.shuffle(sections)
    picked: list[dict] = []
    for section_id in sections:
        picked.append(rng.choice(grouped[section_id]))
        if len(picked) == count:
            break
    return picked


# ── spans ──────────────────────────────────────────────────────────────────


def resolve_quote(rows: list[dict], section_id: str, quote: str) -> tuple[int, int]:
    """Resolve a quote to its unique document-global span inside the section.

    Raises ``ValueError`` when the quote is too short, absent, or ambiguous.
    """
    q = word_offsets(quote)
    if len(q) < QUOTE_MIN_WORDS:
        raise ValueError(f"quote has {len(q)} words; need at least {QUOTE_MIN_WORDS}")
    start_bound, end_bound = section_bounds(rows, section_id)
    text = normalized_path(section_id).read_text(encoding="utf-8")
    p = word_offsets(text)
    q_words = [token for token, _, _ in q]
    n = len(q_words)
    matches: list[tuple[int, int]] = []
    for index in range(len(p) - n + 1):
        if p[index][1] < start_bound or p[index + n - 1][2] > end_bound:
            continue
        if all(p[index + offset][0] == q_words[offset] for offset in range(n)):
            matches.append((p[index][1], p[index + n - 1][2]))
    if not matches:
        raise ValueError("quote not found in the section")
    if len(matches) > 1:
        raise ValueError(f"quote is ambiguous ({len(matches)} matches); use a longer quote")
    return matches[0]


def span_is_clean(text: str, start: int, end: int) -> bool:
    """Reject spans that start or end inside a word."""
    if start <= 0 or end >= len(text):
        return True
    return not (text[start - 1].isalnum() and text[start].isalnum()) and not (
        text[end - 1].isalnum() and text[end].isalnum()
    )


# ── split ──────────────────────────────────────────────────────────────────


def _allocate(total: int, weights: dict[str, int]) -> dict[str, int]:
    """Largest-remainder allocation of ``total`` across weighted buckets."""
    denominator = sum(weights.values())
    if not denominator:
        return {key: 0 for key in weights}
    raw = {key: total * value / denominator for key, value in weights.items()}
    result = {key: int(value) for key, value in raw.items()}
    remainder = total - sum(result.values())
    order = sorted(raw, key=lambda key: (raw[key] - result[key], key), reverse=True)
    for key in order[:remainder]:
        result[key] += 1
    return result


def assign_splits(items: list[dict]) -> list[dict]:
    """Assign dev/test by fixed seed, stratified by domain and difficulty."""
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_domain[item["domain"]].append(item)
    for domain, group in by_domain.items():
        dev_total = DEV_TARGETS.get(domain, round(len(group) * 0.66))
        by_difficulty: dict[str, list[dict]] = defaultdict(list)
        for item in group:
            by_difficulty[item["difficulty"]].append(item)
        weights = {difficulty: len(by_difficulty[difficulty]) for difficulty in DIFFICULTIES}
        dev_by_difficulty = _allocate(dev_total, weights)
        for difficulty, bucket in by_difficulty.items():
            rng = random.Random(f"{SEED}-split-{domain}-{difficulty}")
            rng.shuffle(bucket)
            take = min(dev_by_difficulty.get(difficulty, 0), len(bucket))
            for index, item in enumerate(bucket):
                item["split"] = "dev" if index < take else "test"
    return items


# ── commands ───────────────────────────────────────────────────────────────


def cmd_sample(args: argparse.Namespace) -> int:
    rows = load_passages()
    exclude = generated_sections()
    domains = [args.domain] if args.domain else list(DOMAIN_TARGETS)
    picked: list[dict] = []
    for domain in domains:
        count = args.count or DOMAIN_TARGETS[domain]
        picked.extend(sample_domain(rows, domain, count, exclude))
    picked.sort(key=lambda row: (row["corpus"], row["section_id"]))
    write_jsonl(CANDIDATES, picked)
    counts = Counter(row["corpus"] for row in picked)
    print(f"wrote {CANDIDATES} ({len(picked)} passages: {dict(sorted(counts.items()))})")
    return 0


def cmd_resolve(args: argparse.Namespace) -> int:
    span = resolve_quote(load_passages(), args.section, args.quote)
    print(json.dumps({"section_id": args.section, "support_span": list(span)}))
    return 0


def cmd_build(_: argparse.Namespace) -> int:
    rows = load_passages()
    drafts = read_jsonl(DRAFTS)
    if not drafts:
        sys.exit(f"{DRAFTS} missing or empty; write the drafts first")
    items: list[dict] = []
    errors: list[str] = []
    for draft in drafts:
        try:
            span = resolve_quote(rows, draft["section_id"], draft["quote"])
        except (KeyError, ValueError) as error:
            errors.append(f"{draft.get('id', '?')}: {error}")
            continue
        items.append(
            {
                "id": draft["id"],
                "question": draft["question"].strip(),
                "section_id": draft["section_id"],
                "support_span": list(span),
                "domain": draft.get("domain") or domain_of(draft["section_id"]),
                "difficulty": draft["difficulty"],
                "author": draft["author"],
                "split": draft.get("split", "dev"),
            }
        )
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        sys.exit(f"{len(errors)} draft(s) could not be resolved; fix them and rerun")
    items = assign_splits(items)
    items.sort(key=lambda item: (item["domain"], item["id"]))
    write_jsonl(QUESTIONS, items)
    print(f"wrote {QUESTIONS} ({len(items)} questions)")
    return 0


def cmd_split(_: argparse.Namespace) -> int:
    items = read_jsonl(QUESTIONS)
    if not items:
        sys.exit(f"{QUESTIONS} missing; run build first")
    items = assign_splits(items)
    items.sort(key=lambda item: (item["domain"], item["id"]))
    write_jsonl(QUESTIONS, items)
    print(f"reassigned splits in {QUESTIONS}")
    return 0


def check_question(item: dict, rows: list[dict]) -> list[str]:
    reasons: list[str] = []
    question = item.get("question", "")
    count = len(question.split())
    if count < QUESTION_MIN_WORDS:
        reasons.append("too_short")
    if count > QUESTION_MAX_WORDS:
        reasons.append("too_long")
    if not question.rstrip().endswith("?"):
        reasons.append("not_a_question")
    if ARTIFACT_RE.search(question):
        reasons.append("prompt_artifact")
    if item.get("difficulty") not in DIFFICULTIES:
        reasons.append("bad_difficulty")
    if item.get("split") not in ("dev", "test"):
        reasons.append("bad_split")
    if not item.get("author"):
        reasons.append("missing_author")
    section_id = item.get("section_id", "")
    if domain_of(section_id) != item.get("domain"):
        reasons.append("domain_mismatch")
    span = item.get("support_span")
    if not (isinstance(span, list) and len(span) == 2 and all(isinstance(v, int) for v in span)):
        reasons.append("bad_span")
        return reasons
    start_bound, end_bound = section_bounds(rows, section_id)
    if not (start_bound <= span[0] < span[1] <= end_bound):
        reasons.append("span_outside_section")
        return reasons
    text = normalized_path(section_id).read_text(encoding="utf-8")
    if not text[span[0] : span[1]].strip():
        reasons.append("empty_span")
    if not span_is_clean(text, span[0], span[1]):
        reasons.append("span_mid_word")
    headings = [row for row in rows if row["section_id"] == section_id]
    heading = words((headings[0].get("heading_path") or [""])[-1])
    if len(heading) >= 2 and heading[0] not in GENERIC_HEADINGS:
        q_tokens = words(question)
        if any(
            q_tokens[i : i + len(heading)] == heading
            for i in range(len(q_tokens) - len(heading) + 1)
        ):
            reasons.append("heading_reuse")
    return reasons


def cmd_validate(_: argparse.Namespace) -> int:
    rows = load_passages()
    items = read_jsonl(QUESTIONS)
    if not items:
        sys.exit(f"{QUESTIONS} missing; run build first")
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_sections: set[str] = set()
    for item in items:
        missing = [key for key in REQUIRED if key not in item]
        if missing:
            errors.append(f"{item.get('id', '?')}: missing {missing}")
            continue
        if item["id"] in seen_ids:
            errors.append(f"{item['id']}: duplicate id")
        seen_ids.add(item["id"])
        if item["section_id"] in seen_sections:
            errors.append(f"{item['id']}: duplicate section {item['section_id']}")
        seen_sections.add(item["section_id"])
        for reason in check_question(item, rows):
            errors.append(f"{item['id']}: {reason}")

    by_domain = Counter(item["domain"] for item in items)
    by_split = Counter(item["split"] for item in items)
    by_difficulty = Counter(item["difficulty"] for item in items)
    for domain, target in DOMAIN_TARGETS.items():
        if by_domain[domain] != target:
            errors.append(f"domain {domain}: {by_domain[domain]} questions, want {target}")
    for domain, target in DEV_TARGETS.items():
        got = sum(1 for item in items if item["domain"] == domain and item["split"] == "dev")
        if got != target:
            errors.append(f"dev {domain}: {got} questions, want {target}")
    overlap = generated_sections() & seen_sections
    if overlap:
        print(f"warning: {len(overlap)} section(s) also appear in the generated set")

    report = {
        "questions": len(items),
        "by_domain": dict(sorted(by_domain.items())),
        "by_split": dict(sorted(by_split.items())),
        "by_difficulty": dict(sorted(by_difficulty.items())),
        "difficulty_share": {
            key: round(value / len(items), 3) for key, value in sorted(by_difficulty.items())
        },
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


def cmd_freeze(_: argparse.Namespace) -> int:
    if cmd_validate(argparse.Namespace()) != 0:
        sys.exit("validation failed; not freezing")
    items = read_jsonl(QUESTIONS)
    data = QUESTIONS.read_bytes()
    dev = [item for item in items if item["split"] == "dev"]
    test = [item for item in items if item["split"] == "test"]
    HASHES.write_text(
        f"{sha256_bytes(data)}  questions.jsonl\n"
        f"{sha256_bytes(jsonl_bytes(dev))}  questions.jsonl#split=dev\n"
        f"{sha256_bytes(jsonl_bytes(test))}  questions.jsonl#split=test\n",
        encoding="utf-8",
    )
    print(f"wrote {HASHES}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sample = sub.add_parser("sample", help="draw the candidate review sheet")
    sample.add_argument("--domain", choices=list(DOMAIN_TARGETS))
    sample.add_argument("--count", type=int)
    sample.set_defaults(func=cmd_sample)

    resolve = sub.add_parser("resolve", help="resolve a quote to a support span")
    resolve.add_argument("--section", required=True)
    resolve.add_argument("--quote", required=True)
    resolve.set_defaults(func=cmd_resolve)

    build = sub.add_parser("build", help="compile drafts into eval/questions.jsonl")
    build.set_defaults(func=cmd_build)

    split = sub.add_parser("split", help="reassign dev/test splits")
    split.set_defaults(func=cmd_split)

    validate = sub.add_parser("validate", help="check schema, counts and spans")
    validate.set_defaults(func=cmd_validate)

    freeze = sub.add_parser("freeze", help="write questions.sha256")
    freeze.set_defaults(func=cmd_freeze)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

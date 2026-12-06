#!/usr/bin/env python3
"""Audit the generated question set (issue #17).

    sample   draw the stratified 5% (>= 50) review sheet
    review   label it, one question at a time, as answerable / leaky / ambiguous
    report   raw agreement + Cohen's kappa, merged into the generation manifest

Two reviewers label independently; the sheet is deterministic, so each reviewer
only sees the shared ids. Labels land in ``data/generation/audit-<name>.jsonl``
and are never committed.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data" / "generation"
GENERATED = ROOT / "eval" / "generated.jsonl"
MANIFEST = ROOT / "eval" / "generation-manifest.json"
PASSAGES = ROOT / "corpus" / "out" / "passages.jsonl"
SHEET = WORK / "review-sheet.jsonl"
SEED = 20261204
LABELS = ("answerable", "leaky", "ambiguous")
TARGETS = {"answerable": 0.90, "leaky": 0.05}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-") or "reviewer"


def build_sample(size: int | None = None) -> list[dict]:
    items = read_jsonl(GENERATED)
    if not items:
        sys.exit(f"{GENERATED} missing; run finalize first")
    passages: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(PASSAGES):
        passages[row["section_id"]].append(row)
    wanted = size or max(50, round(0.05 * len(items)))
    wanted = min(wanted, len(items))

    by_domain: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_domain[item["domain"]].append(item)
    rng = random.Random(f"{SEED}-audit")
    domains = sorted(by_domain)
    shares = {domain: wanted * len(by_domain[domain]) / len(items) for domain in domains}
    takes = {domain: int(shares[domain]) for domain in domains}
    shortfall = wanted - sum(takes.values())
    for domain in sorted(domains, key=lambda d: (-(shares[d] - takes[d]), d))[:shortfall]:
        takes[domain] += 1

    chosen: list[dict] = []
    for domain in domains:
        group = list(by_domain[domain])
        rng.shuffle(group)
        chosen.extend(group[: takes[domain]])

    sheet = []
    for index, item in enumerate(sorted(chosen, key=lambda row: row["id"]), 1):
        start, end = item["support_span"]
        passage = next(
            (
                row
                for row in passages.get(item["section_id"], [])
                if row["char_start"] <= start < row["char_end"] and end <= row["char_end"]
            ),
            None,
        )
        if passage is None:
            sys.exit(f"no passage covers {item['id']} ({item['section_id']})")
        sheet.append(
            {
                "index": index,
                "id": item["id"],
                "question": item["question"],
                "domain": item["domain"],
                "section_id": item["section_id"],
                "support_span": item["support_span"],
                "passage": passage["text"],
            }
        )
    WORK.mkdir(parents=True, exist_ok=True)
    SHEET.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in sheet),
        encoding="utf-8",
    )
    print(f"wrote {SHEET} ({len(sheet)} questions, {wanted} requested)")
    return sheet


def review(name: str) -> int:
    sheet = read_jsonl(SHEET)
    if not sheet:
        sys.exit(f"{SHEET} missing; run `sample` first")
    labels_path = WORK / f"audit-{slug(name)}.jsonl"
    labelled = {row["id"] for row in read_jsonl(labels_path)}
    todo = [row for row in sheet if row["id"] not in labelled]
    print(f"reviewer {name}: {len(todo)} of {len(sheet)} left\n")
    for row in todo:
        print("─" * 78)
        print(f"[{row['index']}/{len(sheet)}] {row['domain']} · {row['id']}")
        print(f"\nQ: {row['question']}\n")
        print(row["passage"][:1600])
        print("\nA = answerable from the passage · L = leaky (gives the answer away)")
        print("B = ambiguous / not really answerable · S = skip · Q = quit")
        while True:
            choice = input("label> ").strip().casefold()
            if choice in ("a", "l", "b", "s", "q"):
                break
        if choice == "q":
            break
        if choice == "s":
            continue
        label = {"a": "answerable", "l": "leaky", "b": "ambiguous"}[choice]
        with labels_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"id": row["id"], "reviewer": name, "label": label}) + "\n")
    print(f"\nlabels: {labels_path}")
    return 0


def cohen_kappa(left: list[str], right: list[str]) -> float:
    n = len(left)
    if not n:
        return 0.0
    observed = sum(1 for a, b in zip(left, right, strict=True) if a == b) / n
    expected = 0.0
    for label in set(left) | set(right):
        expected += (left.count(label) / n) * (right.count(label) / n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def label_files() -> list[tuple[str, list[dict]]]:
    files = sorted(WORK.glob("audit-*.jsonl"))
    return [(path.stem.removeprefix("audit-"), read_jsonl(path)) for path in files]


def report(write_manifest: bool = False) -> dict:
    sheets = {row["id"]: row for row in read_jsonl(SHEET)}
    reviewers = label_files()
    if len(reviewers) < 2:
        sys.exit(f"need two reviewers, found {len(reviewers)}")
    # use the first two files, in name order
    (name_a, labels_a), (name_b, labels_b) = reviewers[:2]
    by_id_a = {row["id"]: row["label"] for row in labels_a if row["id"] in sheets}
    by_id_b = {row["id"]: row["label"] for row in labels_b if row["id"] in sheets}
    shared = sorted(set(by_id_a) & set(by_id_b))
    if not shared:
        sys.exit("the reviewers share no labelled questions")

    counts = Counter()
    for qid in shared:
        counts[by_id_a[qid]] += 1
        counts[by_id_b[qid]] += 1
    total = len(shared) * 2
    rates = {label: round(counts[label] / total, 4) for label in LABELS}
    raw = sum(1 for qid in shared if by_id_a[qid] == by_id_b[qid]) / len(shared)
    kappa = cohen_kappa([by_id_a[q] for q in shared], [by_id_b[q] for q in shared])
    per_label = {}
    for label in LABELS:
        left = ["yes" if by_id_a[q] == label else "no" for q in shared]
        right = ["yes" if by_id_b[q] == label else "no" for q in shared]
        per_label[label] = round(cohen_kappa(left, right), 4)

    result = {
        "sample_size": len(shared),
        "reviewers": [name_a, name_b],
        "rates": rates,
        "raw_agreement": round(raw, 4),
        "kappa": round(kappa, 4),
        "kappa_by_label": per_label,
        "targets": TARGETS,
        "targets_met": rates["answerable"] >= TARGETS["answerable"]
        and rates["leaky"] < TARGETS["leaky"],
    }
    out = WORK / "audit-report.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    if write_manifest:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        manifest["audit"] = result
        MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"merged audit into {MANIFEST}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample")
    sample.add_argument("--size", type=int, default=None)
    rev = sub.add_parser("review")
    rev.add_argument("--reviewer", required=True)
    rep = sub.add_parser("report")
    rep.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "sample":
        build_sample(args.size)
        return 0
    if args.command == "review":
        return review(args.reviewer)
    if args.command == "report":
        report(args.write_manifest)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

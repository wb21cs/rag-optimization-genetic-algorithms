#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["beautifulsoup4>=4.12,<5", "markdownify>=1.0,<2"]
# ///
"""Extract the pinned documentation trees to normalised Markdown and passages.

Each corpus is built with its own toolchain, then one shared HTML→Markdown
normaliser runs over the generated pages.  The normaliser keeps headings, code
blocks, tables and admonitions, and drops navigation, sidebars, scripts and
images.

Outputs (all under ``corpus/`` and git-ignored):

    out/normalized/<corpus>/<doc_path>.md   normalised Markdown
    out/documents.jsonl                    one record per document
    out/passages.jsonl                     one record per passage (with text)
    out/smoke.json                         validation summary
    manifest.json                          pins, licences, tool versions, counts

Passage IDs have the form::

    <corpus>/<path>#<heading-slug>/<ordinal>@<sha256-12>

``section_id`` (``<corpus>/<path>#<heading-slug>``) is stored separately, and
``char_start`` / ``char_end`` locate the passage in the normalised Markdown.

Usage:
    python corpus/extract.py                    # build all, extract, smoke
    python corpus/extract.py --corpus git       # one corpus
    python corpus/extract.py --skip-build       # reuse generated HTML
    python corpus/extract.py --smoke-only       # validate existing output
    python corpus/extract.py --chunk-size 256 --overlap 32
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Tag
from markdownify import MarkdownConverter

try:  # script mode vs package import
    from .fetch import CORPORA, CORPUS_DIR, DATA_DIR, MANIFEST_PATH, REPO_ROOT
except ImportError:  # pragma: no cover - exercised when run as a script
    from fetch import CORPORA, CORPUS_DIR, DATA_DIR, MANIFEST_PATH, REPO_ROOT

TOOLS_DIR = REPO_ROOT / ".tools"
BUILD_DIR = CORPUS_DIR / "build"
OUT_DIR = CORPUS_DIR / "out"

CHARS_PER_TOKEN = 4  # documented approximation; no tokenizer dependency
CORPUS_ORDER = list(CORPORA)

# ---------------------------------------------------------------------------
# Toolchain discovery
# ---------------------------------------------------------------------------


class ToolchainError(RuntimeError):
    """A required extraction tool is missing or failed."""


def run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
    )
    if check and proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-20:])
        raise ToolchainError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{tail}")
    return proc


def tool_path(name: str, *extra: str) -> str:
    candidates = [
        TOOLS_DIR / "venv" / "bin" / name,
        TOOLS_DIR / "node_modules" / ".bin" / name,
        TOOLS_DIR / "node_modules" / "hugo-extended" / "bin" / name,
        TOOLS_DIR / "bin" / name,
        *(TOOLS_DIR / "share" / e for e in extra),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    raise ToolchainError(
        f"required tool {name!r} not found; run `python corpus/setup.py` "
        "or install it and add it to PATH"
    )


def find_docbook_xsl() -> Path:
    candidates = [
        TOOLS_DIR / "share" / "docbook-xsl-1.79.2",
        TOOLS_DIR / "share" / "docbook-xsl-release" / "docbook-xsl-1.79.2",
        TOOLS_DIR / "share" / "docbook-xsl",
        TOOLS_DIR / "share" / "docbook-xsl" / "xsl",
        Path("/usr/share/xml/docbook/stylesheet/docbook-xsl"),
        Path("/usr/share/xml/docbook/stylesheet/nwalsh"),
    ]
    for candidate in candidates:
        if (candidate / "xhtml" / "chunk.xsl").exists() or (
            candidate / "html" / "chunk.xsl"
        ).exists():
            return candidate
    raise ToolchainError("DocBook XSL stylesheets not found; run `python corpus/setup.py`")


def find_docbook_xml() -> Path:
    candidates = [
        TOOLS_DIR / "share" / "docbook-xml-4.5",
        Path("/usr/share/xml/docbook/schema/dtd/4.5"),
        Path("/usr/share/xml/docbook/4.5"),
    ]
    for candidate in candidates:
        if (candidate / "docbookx.dtd").exists():
            return candidate
    raise ToolchainError("DocBook XML 4.5 DTD not found; run `python corpus/setup.py`")


def node_env() -> dict[str, str]:
    env = dict(os.environ)
    env["NODE_PATH"] = str(TOOLS_DIR / "node_modules")
    return env


def tool_version(corpus: str) -> str:
    if corpus == "python":
        return run([tool_path("sphinx-build"), "--version"]).stdout.strip()
    if corpus == "docker":
        return run([tool_path("hugo"), "version"]).stdout.splitlines()[0].strip()
    if corpus == "postgres":
        xslt = run(["xsltproc", "--version"]).stdout.splitlines()[0].strip()
        return f"{xslt}; docbook-xsl 1.79.2"
    if corpus == "git":
        proc = run(
            [
                tool_path("node"),
                "-e",
                "console.log(require('@asciidoctor/core')().getVersion())",
            ],
            env=node_env(),
        )
        return f"asciidoctor.js {proc.stdout.strip()}"
    raise KeyError(corpus)


# ---------------------------------------------------------------------------
# Build steps
# ---------------------------------------------------------------------------


def require_fetched(corpus: str) -> Path:
    root = DATA_DIR / corpus
    if not root.exists():
        raise ToolchainError(f"{corpus}: {root} is missing; run `python corpus/fetch.py` first")
    return root


def build_python(build_dir: Path) -> Path:
    src = require_fetched("python") / CORPORA["python"]["path"]
    out = build_dir / "python" / "html"
    sphinx = tool_path("sphinx-build")
    print("python: sphinx-build -b html (this takes about a minute)")
    run(
        [
            sphinx,
            "-b",
            "html",
            "-q",
            "-j",
            "auto",
            str(src),
            str(out),
        ],
        cwd=src,
    )
    return out


def build_docker(build_dir: Path) -> Path:
    src = require_fetched("docker")
    out = build_dir / "docker" / "html"
    if not (src / "node_modules").exists():
        print("docker: npm ci (first run only)")
        run(
            ["npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund"],
            cwd=src,
        )
    print("docker: hugo build")
    run(
        [
            tool_path("hugo"),
            "--source",
            str(src),
            "--destination",
            str(out),
            "--quiet",
        ],
        cwd=REPO_ROOT,
    )
    return out


def _write_generated(cmd: list[str], cwd: Path, target: Path) -> None:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise ToolchainError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()[-2000:]}"
        )
    target.write_text(proc.stdout, encoding="utf-8")


def _postgres_version(src: Path) -> tuple[str, str]:
    configure = src.parents[2] / "configure"
    text = configure.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"PACKAGE_VERSION='([^']+)'", text)
    if not match:
        raise ToolchainError(f"could not read PostgreSQL version from {configure}")
    version = match.group(1)
    return version, version.split(".")[0]


def build_postgres(build_dir: Path) -> Path:
    src = require_fetched("postgres") / CORPORA["postgres"]["path"]
    build = build_dir / "postgres"
    html_out = build / "html"
    build.mkdir(parents=True, exist_ok=True)
    if html_out.exists():
        shutil.rmtree(html_out)
    html_out.mkdir(parents=True, exist_ok=True)

    version, major = _postgres_version(src)
    print(f"postgres: generating DocBook helpers for {version}")
    (src / "version.sgml").write_text(
        f'<!ENTITY version "{version}">\n<!ENTITY majorversion "{major}">\n',
        encoding="utf-8",
    )

    catalog_src = src.parents[2] / "src"
    perl = shutil.which("perl")
    if not perl:
        raise ToolchainError("perl is required to build the PostgreSQL docs")
    jobs = [
        (
            [
                perl,
                "mk_feature_tables.pl",
                "YES",
                str(catalog_src / "backend/catalog/sql_feature_packages.txt"),
                str(catalog_src / "backend/catalog/sql_features.txt"),
            ],
            src / "features-supported.sgml",
        ),
        (
            [
                perl,
                "mk_feature_tables.pl",
                "NO",
                str(catalog_src / "backend/catalog/sql_feature_packages.txt"),
                str(catalog_src / "backend/catalog/sql_features.txt"),
            ],
            src / "features-unsupported.sgml",
        ),
        (
            [
                perl,
                "generate-errcodes-table.pl",
                str(catalog_src / "backend/utils/errcodes.txt"),
            ],
            src / "errcodes-table.sgml",
        ),
        (
            [
                perl,
                "generate-keywords-table.pl",
                ".",
                str(catalog_src / "include/parser/kwlist.h"),
            ],
            src / "keywords-table.sgml",
        ),
        (
            [perl, "generate-targets-meson.pl", "targets-meson.txt"],
            src / "targets-meson.sgml",
        ),
        (
            [
                perl,
                str(catalog_src / "backend/utils/activity/generate-wait_event_types.pl"),
                "--docs",
                str(catalog_src / "backend/utils/activity/wait_event_names.txt"),
            ],
            src / "wait_event_types.sgml",
        ),
    ]
    for cmd, target in jobs:
        _write_generated(cmd, src, target)

    xsl_dir = find_docbook_xsl()
    xml_dir = find_docbook_xml()
    xsl_copy = build / "xsl"
    if xsl_copy.exists():
        shutil.rmtree(xsl_copy)
    xsl_copy.mkdir()
    xsl_uri = xsl_dir.resolve().as_uri()
    xml_uri = xml_dir.resolve().as_uri()
    for stylesheet in src.glob("stylesheet*.xsl"):
        text = stylesheet.read_text(encoding="utf-8")
        text = text.replace(
            "http://docbook.sourceforge.net/release/xsl/current/",
            f"{xsl_uri}/",
        )
        (xsl_copy / stylesheet.name).write_text(text, encoding="utf-8")

    catalog = build / "catalog.xml"
    catalog.write_text(
        '<?xml version="1.0"?>\n'
        '<catalog xmlns="urn:oasis:names:tc:entity:xmlns:xml:catalog">\n'
        f'  <rewriteURI uriStartString="http://docbook.sourceforge.net/release/xsl/current/" '
        f'rewritePrefix="{xsl_uri}/"/>\n'
        f'  <rewriteSystem systemIdStartString="http://www.oasis-open.org/docbook/xml/4.5/" '
        f'rewritePrefix="{xml_uri}/"/>\n'
        f'  <rewriteSystem systemIdStartString="http://docbook.org/xml/4.5/" '
        f'rewritePrefix="{xml_uri}/"/>\n'
        f'  <nextCatalog catalog="{xml_uri}/catalog.xml"/>\n'
        "</catalog>\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    # XML_CATALOG_FILES is whitespace-separated, so a Windows path containing
    # spaces must be passed as a percent-encoded file URI.  Do not set
    # SGML_CATALOG_FILES: libxml2 fails to parse it as XML and then drops the
    # XML catalog too.
    env["XML_CATALOG_FILES"] = catalog.resolve().as_uri()

    full_xml = build / "postgres-full.xml"
    print("postgres: xmllint resolve entities")
    run(
        [
            "xmllint",
            "--nonet",
            "--noent",
            "--loaddtd",
            "--catalogs",
            "--path",
            ".",
            "--output",
            str(full_xml),
            "postgres.sgml",
        ],
        cwd=src,
        env=env,
    )

    print("postgres: xsltproc chunked HTML (this takes 20+ minutes)")
    # Run from the build directory with a relative base.dir: libxslt treats
    # base.dir as a URI, so an absolute Windows path (backslashes, spaces)
    # silently produces no chunks.
    run(
        [
            "xsltproc",
            "--catalogs",
            "--nonet",
            "--path",
            ".",
            "--stringparam",
            "pg.version",
            version,
            "--stringparam",
            "base.dir",
            "html/",
            "xsl/stylesheet.xsl",
            "postgres-full.xml",
        ],
        cwd=build,
        env=env,
    )
    return html_out


def git_documents(src: Path) -> list[tuple[Path, str]]:
    """Return (path, doctype) for Git's real documentation pages."""
    docs: dict[Path, str] = {}
    for path in sorted(src.glob("git-*.txt")):
        docs[path] = "manpage"
    for name in ("git.txt", "gitk.txt", "gitweb.txt", "scalar.txt"):
        docs[src / name] = "manpage"
    docs[src / "user-manual.txt"] = "book"
    for name in (
        "MyFirstContribution.txt",
        "MyFirstObjectWalk.txt",
        "SubmittingPatches.txt",
        "DecisionMaking.txt",
        "ReviewingGuidelines.txt",
        "ToolsForGit.txt",
    ):
        docs[src / name] = "article"
    for sub in ("howto", "technical"):
        for path in sorted((src / sub).glob("*.txt")):
            if path.name == "api-index-skel.txt":
                continue
            docs[path] = "article"
    for name in ("git-tools.txt", "git-bisect-lk2009.txt"):
        docs[src / name] = "article"
    return [(path, docs[path]) for path in sorted(docs) if path.exists()]


def build_git(build_dir: Path) -> Path:
    src = require_fetched("git") / CORPORA["git"]["path"]
    build = build_dir / "git"
    out = build / "html"
    if out.exists():
        shutil.rmtree(out)
    jobs = []
    for path, doctype in git_documents(src):
        rel = path.relative_to(src).with_suffix(".html")
        jobs.append(
            {
                "input": str(path),
                "output": str(out / rel),
                "doctype": doctype,
            }
        )
    jobs_file = build / "jobs.json"
    jobs_file.parent.mkdir(parents=True, exist_ok=True)
    jobs_file.write_text(json.dumps(jobs), encoding="utf-8")
    print(f"git: asciidoctor {len(jobs)} documents")
    run(
        [
            tool_path("node"),
            str(CORPUS_DIR / "asciidoctor_render.cjs"),
            str(jobs_file),
        ],
        env=node_env(),
    )
    return out


BUILDERS = {
    "python": build_python,
    "docker": build_docker,
    "postgres": build_postgres,
    "git": build_git,
}


# ---------------------------------------------------------------------------
# HTML → Markdown
# ---------------------------------------------------------------------------

REMOVE_SELECTORS = [
    "script",
    "style",
    "noscript",
    "svg",
    "form",
    "button",
    "nav",
    "aside",
    "footer",
    ".headerlink",
    ".sphinxsidebar",
    ".sphinxsidebarwrapper",
    ".related",
    ".breadcrumb",
    ".breadcrumbs",
    ".pagination",
    ".navheader",
    ".navfooter",
    ".toc",
    ".contents",
    ".local-toc",
    ".feedback",
    ".edit-this-page",
    ".edit-page",
    ".copy-button",
    ".pagefind",
    ".skip-link",
    ".sidebar",
    ".site-header",
    ".site-footer",
    ".announcement",
]

MAIN_SELECTORS = {
    "python": ["div[role=main]", "article[role=main]", "div.body", "main"],
    "docker": ["article.prose", "main", "article", "div[role=main]", "div.prose"],
    "postgres": ["body#docContent", "div#docContent", "div.refentry", "body"],
    "git": ["#content", "body"],
}

FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
ATTR_RE = re.compile(r"\s*\{#[^}]*\}\s*$")


def safe_doc_path(path: str) -> str:
    parts = [
        part for part in path.replace("\\", "/").split("/") if part and part not in (".", "..")
    ]
    return "/".join(parts) or "index"


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text[:80] or "section"


def clean_heading(text: str) -> str:
    text = ATTR_RE.sub("", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[`*~]", "", text)
    text = re.sub(r"\s+#+\s*$", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _code_language(el: Tag) -> str | None:
    for cls in el.get("class") or []:
        if cls.startswith("language-"):
            return cls[len("language-") :]
    for parent in el.parents:
        if not isinstance(parent, Tag):
            continue
        for cls in parent.get("class") or []:
            if cls.startswith("highlight-"):
                return cls[len("highlight-") :]
    return None


class CorpusMarkdownConverter(MarkdownConverter):
    """Markdown converter tuned for documentation prose."""

    def convert_a(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        return text

    def convert_img(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        return ""


def _admonition_class(value: str | list[str] | None) -> bool:
    if not value:
        return False
    if isinstance(value, list):
        value = " ".join(value)
    return "admonition" in value or "alert" in value


def _convert_admonitions(soup: BeautifulSoup) -> None:
    for div in soup.find_all("div", class_=_admonition_class):
        title_el = div.find(
            class_=re.compile(r"(admonition-title|alert-title|admonition-heading|title)")
        )
        title = title_el.get_text(" ", strip=True).rstrip(":") if title_el else ""
        if title_el:
            title_el.decompose()
        blockquote = soup.new_tag("blockquote")
        if title:
            para = soup.new_tag("p")
            strong = soup.new_tag("strong")
            strong.string = f"{title}:"
            para.append(strong)
            blockquote.append(para)
        for child in list(div.children):
            blockquote.append(child.extract())
        div.replace_with(blockquote)


def _select_main(soup: BeautifulSoup, corpus: str) -> Tag:
    for selector in MAIN_SELECTORS[corpus]:
        found = soup.select_one(selector)
        if isinstance(found, Tag):
            return found
    if soup.body:
        return soup.body
    return soup


def tidy_markdown(markdown: str) -> str:
    """Collapse blank lines outside fenced code and trim trailing spaces."""
    out: list[str] = []
    fence: str | None = None
    blank = 0
    for line in markdown.splitlines():
        stripped = line.strip()
        if fence:
            out.append(line.rstrip())
            if stripped.startswith(fence):
                fence = None
            continue
        match = FENCE_RE.match(stripped)
        if match:
            fence = match.group(1)[0] * 3
            out.append(stripped)
            blank = 0
            continue
        if not stripped or stripped == "¶":
            blank += 1
            if blank <= 1:
                out.append("")
            continue
        blank = 0
        out.append(line.rstrip())
    while out and not out[0]:
        out.pop(0)
    while out and not out[-1]:
        out.pop()
    return "\n".join(out) + "\n"


def html_to_markdown(html: str, corpus: str, doc_path: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    _convert_admonitions(soup)
    main = _select_main(soup, corpus)
    for selector in REMOVE_SELECTORS:
        for element in main.select(selector):
            element.decompose()

    title_el = main.find("h1")
    title = title_el.get_text(" ", strip=True) if title_el else ""
    title = re.sub(r"\s*¶\s*$", "", title).strip()
    if not title and soup.title and soup.title.string:
        title = soup.title.string.strip()
    if not title:
        title = doc_path

    converter = CorpusMarkdownConverter(
        heading_style="ATX",
        bullets="-",
        escape_asterisks=False,
        escape_underscores=False,
        wrap=False,
        newline_style="\n",
        code_language_callback=_code_language,
    )
    markdown = tidy_markdown(converter.convert(str(main)))
    return markdown, title


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Heading:
    start: int
    body_start: int
    level: int
    text: str
    slug: str


def parse_headings(markdown: str) -> list[Heading]:
    headings: list[Heading] = []
    slug_counts: Counter[str] = Counter()
    fence: str | None = None
    offset = 0
    for line in markdown.splitlines(keepends=True):
        stripped = line.strip()
        if fence:
            if stripped.startswith(fence):
                fence = None
            offset += len(line)
            continue
        match = FENCE_RE.match(stripped)
        if match:
            fence = match.group(1)[0] * 3
            offset += len(line)
            continue
        heading = HEADING_RE.match(stripped)
        if heading:
            level = len(heading.group(1))
            text = clean_heading(heading.group(2))
            if text:
                base = slugify(text)
                slug_counts[base] += 1
                slug = base if slug_counts[base] == 1 else f"{base}-{slug_counts[base]}"
                headings.append(
                    Heading(
                        start=offset,
                        body_start=offset + len(line),
                        level=level,
                        text=text,
                        slug=slug,
                    )
                )
        offset += len(line)
    return headings


def _split_blocks(markdown: str, start: int, end: int) -> list[tuple[int, int]]:
    blocks: list[tuple[int, int]] = []
    block_start: int | None = None
    fence: str | None = None
    pos = start
    for line in markdown[start:end].splitlines(keepends=True):
        line_start = pos
        pos += len(line)
        stripped = line.strip()
        if fence:
            if block_start is None:
                block_start = line_start
            if stripped.startswith(fence):
                fence = None
            continue
        match = FENCE_RE.match(stripped)
        if match:
            if block_start is None:
                block_start = line_start
            fence = match.group(1)[0] * 3
            continue
        if not stripped:
            if block_start is not None:
                blocks.append((block_start, line_start))
                block_start = None
        elif block_start is None:
            block_start = line_start
    if block_start is not None:
        blocks.append((block_start, end))
    return blocks


def _split_oversized(markdown: str, start: int, end: int, budget: int) -> Iterator[tuple[int, int]]:
    pos = start
    while end - pos > budget:
        floor = pos + max(1, budget // 2)
        split = markdown.rfind("\n", floor, pos + budget)
        if split <= pos:
            split = markdown.rfind(" ", floor, pos + budget)
        if split <= pos:
            split = pos + budget
        yield (pos, split)
        pos = split
        while pos < end and markdown[pos].isspace():
            pos += 1
    if pos < end:
        yield (pos, end)


def _chunk_ranges(
    markdown: str,
    start: int,
    end: int,
    chunk_size: int,
    overlap: int,
) -> Iterator[tuple[int, int]]:
    budget = chunk_size * CHARS_PER_TOKEN
    overlap_budget = overlap * CHARS_PER_TOKEN
    blocks = _split_blocks(markdown, start, end)
    i = 0
    while i < len(blocks):
        block_start, block_end = blocks[i]
        if block_end - block_start > budget:
            yield from _split_oversized(markdown, block_start, block_end, budget)
            i += 1
            continue

        first = i
        chars = 0
        while i < len(blocks) and chars + (blocks[i][1] - blocks[i][0]) <= budget:
            chars += blocks[i][1] - blocks[i][0]
            i += 1
        if i == first:
            i += 1
            continue
        yield (blocks[first][0], blocks[i - 1][1])

        if overlap_budget and i < len(blocks):
            back = i
            carried = 0
            while back > first:
                size = blocks[back - 1][1] - blocks[back - 1][0]
                if carried + size > overlap_budget:
                    break
                carried += size
                back -= 1
            if back > first:
                i = back


def chunk_document(
    markdown: str,
    *,
    corpus: str,
    doc_path: str,
    title: str,
    chunk_size: int,
    overlap: int,
) -> list[dict[str, Any]]:
    headings = parse_headings(markdown)
    sections: list[tuple[str, list[str], int, int]] = []
    if not headings:
        sections.append(("preamble", [], 0, len(markdown)))
    else:
        if headings[0].start > 0:
            sections.append(("preamble", [], 0, headings[0].start))
        stack: list[Heading] = []
        for index, heading in enumerate(headings):
            while stack and stack[-1].level >= heading.level:
                stack.pop()
            stack.append(heading)
            end = headings[index + 1].start if index + 1 < len(headings) else len(markdown)
            sections.append(
                (
                    heading.slug,
                    [item.text for item in stack],
                    heading.body_start,
                    end,
                )
            )

    passages: list[dict[str, Any]] = []
    for slug, heading_path, start, end in sections:
        ordinal = 0
        for chunk_start, chunk_end in _chunk_ranges(markdown, start, end, chunk_size, overlap):
            raw = markdown[chunk_start:chunk_end]
            text = raw.strip()
            if not text:
                continue
            leading = len(raw) - len(raw.lstrip())
            trailing = len(raw) - len(raw.rstrip())
            char_start = chunk_start + leading
            char_end = chunk_end - trailing
            ordinal += 1
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
            section_id = f"{corpus}/{doc_path}#{slug}"
            passages.append(
                {
                    "passage_id": f"{section_id}/{ordinal}@{content_hash}",
                    "section_id": section_id,
                    "corpus": corpus,
                    "doc_path": doc_path,
                    "title": title,
                    "heading_path": heading_path,
                    "ordinal": ordinal,
                    "char_start": char_start,
                    "char_end": char_end,
                    "content_hash": content_hash,
                    "text": text,
                }
            )
    return passages


# ---------------------------------------------------------------------------
# Page discovery
# ---------------------------------------------------------------------------


def _python_pages(html_dir: Path) -> list[tuple[str, Path]]:
    skip = {"search", "404"}
    pages = []
    for path in sorted(html_dir.rglob("*.html")):
        rel = path.relative_to(html_dir).with_suffix("")
        if (
            rel.name in skip
            or rel.name.startswith("genindex")
            or rel.name.startswith("py-modindex")
            or rel.parts[0].startswith("_sources")
        ):
            continue
        doc_path = str(rel).replace("\\", "/")
        if doc_path.endswith("/index"):
            doc_path = doc_path[: -len("/index")]
        pages.append((doc_path or "index", path))
    return pages


def _docker_pages(html_dir: Path, source: Path) -> list[tuple[str, Path]]:
    proc = run(
        [tool_path("hugo"), "list", "all", "--source", str(source)],
        cwd=REPO_ROOT,
    )
    rows = csv.DictReader(io.StringIO(proc.stdout))
    pages: dict[str, Path] = {}
    for row in rows:
        source_path = row.get("path", "")
        if not source_path.endswith(".md"):
            continue
        if row.get("draft", "").lower() == "true":
            continue
        permalink = row.get("permalink", "")
        if not permalink:
            continue
        doc_path = urlparse(permalink).path.strip("/")
        if doc_path.endswith(".html"):
            doc_path = doc_path[: -len(".html")]
        doc_path = doc_path or "index"
        candidate = html_dir / doc_path / "index.html"
        if candidate.exists():
            pages.setdefault(doc_path, candidate)
    return sorted(pages.items())


def _postgres_pages(html_dir: Path) -> list[tuple[str, Path]]:
    skip = {"bookindex", "index"}
    return [(path.stem, path) for path in sorted(html_dir.glob("*.html")) if path.stem not in skip]


def _git_pages(html_dir: Path) -> list[tuple[str, Path]]:
    return [
        (str(path.relative_to(html_dir).with_suffix("")).replace("\\", "/"), path)
        for path in sorted(html_dir.rglob("*.html"))
    ]


PAGE_DISCOVERY = {
    "python": _python_pages,
    "postgres": _postgres_pages,
    "git": _git_pages,
}


def discover_pages(corpus: str, html_dir: Path) -> list[tuple[str, Path]]:
    if corpus == "docker":
        return _docker_pages(html_dir, require_fetched("docker"))
    return PAGE_DISCOVERY[corpus](html_dir)


# ---------------------------------------------------------------------------
# Extraction and manifest
# ---------------------------------------------------------------------------


def load_manifest() -> dict[str, Any]:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"schema_version": 1, "corpora": {}}


def save_manifest(manifest: dict[str, Any]) -> None:
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def extract_corpus(
    corpus: str,
    html_dir: Path,
    *,
    out_dir: Path,
    chunk_size: int,
    overlap: int,
) -> dict[str, Any]:
    pages = discover_pages(corpus, html_dir)
    if not pages:
        raise ToolchainError(f"{corpus}: no HTML pages found under {html_dir}")
    print(f"{corpus}: normalising {len(pages)} pages")

    documents: list[dict[str, Any]] = []
    passages: list[dict[str, Any]] = []
    normalized_root = out_dir / "normalized" / corpus
    if normalized_root.exists():
        shutil.rmtree(normalized_root)
    for raw_doc_path, html_path in pages:
        doc_path = safe_doc_path(raw_doc_path)
        try:
            html = html_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            print(f"{corpus}: skip {html_path}: {exc}", file=sys.stderr)
            continue
        markdown, title = html_to_markdown(html, corpus, doc_path)
        if len(markdown.strip()) < 40:
            continue
        document_passages = chunk_document(
            markdown,
            corpus=corpus,
            doc_path=doc_path,
            title=title,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        if not document_passages:
            continue
        target = normalized_root / (doc_path + ".md")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown, encoding="utf-8")
        documents.append(
            {
                "corpus": corpus,
                "doc_path": doc_path,
                "title": title,
                "sha256": hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
                "characters": len(markdown),
                "sections": len({p["section_id"] for p in document_passages}),
                "passages": len(document_passages),
            }
        )
        passages.extend(document_passages)

    passages.sort(key=lambda p: (p["corpus"], p["doc_path"], p["char_start"]))
    return {
        "documents": documents,
        "passages": passages,
        "characters": sum(d["characters"] for d in documents),
        "tool_version": tool_version(corpus),
    }


def write_outputs(
    results: dict[str, dict[str, Any]],
    *,
    out_dir: Path,
    chunk_size: int,
    overlap: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    def read_existing(name: str) -> list[dict[str, Any]]:
        path = out_dir / name
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    documents = [doc for doc in read_existing("documents.jsonl") if doc["corpus"] not in results]
    passages = [
        passage for passage in read_existing("passages.jsonl") if passage["corpus"] not in results
    ]
    documents += [doc for result in results.values() for doc in result["documents"]]
    passages += [p for result in results.values() for p in result["passages"]]
    documents.sort(key=lambda d: (d["corpus"], d["doc_path"]))
    passages.sort(key=lambda p: (p["corpus"], p["doc_path"], p["char_start"]))

    with (out_dir / "documents.jsonl").open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document, sort_keys=True) + "\n")
    with (out_dir / "passages.jsonl").open("w", encoding="utf-8") as handle:
        for passage in passages:
            handle.write(json.dumps(passage, sort_keys=True) + "\n")

    manifest = load_manifest()
    manifest.setdefault("schema_version", 1)
    manifest["generated_by"] = "corpus/extract.py"
    manifest["extraction"] = {
        "chunk_size_tokens": chunk_size,
        "overlap_tokens": overlap,
        "chars_per_token": CHARS_PER_TOKEN,
        "passage_id": "<corpus>/<path>#<heading-slug>/<ordinal>@<sha256-12>",
    }
    manifest.setdefault("corpora", {})
    for corpus, result in results.items():
        entry = manifest["corpora"].get(corpus, {})
        entry.update(
            {
                "documents": len(result["documents"]),
                "passages": len(result["passages"]),
                "characters": result["characters"],
                "tool_version": result["tool_version"],
                "built": True,
                "fallback": False,
                "fallback_url": None,
                "chunk_size_tokens": chunk_size,
                "overlap_tokens": overlap,
            }
        )
        manifest["corpora"][corpus] = entry
    save_manifest(manifest)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


def smoke(out_dir: Path) -> dict[str, Any]:
    passages_path = out_dir / "passages.jsonl"
    if not passages_path.exists():
        raise ToolchainError(f"{passages_path} missing; run extraction first")
    passages = [
        json.loads(line)
        for line in passages_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    counts = Counter(p["corpus"] for p in passages)
    errors: list[str] = []
    manifest = load_manifest()
    expected = [
        corpus for corpus in CORPORA if manifest.get("corpora", {}).get(corpus, {}).get("built")
    ] or CORPORA
    for corpus in expected:
        if counts[corpus] <= 0:
            errors.append(f"{corpus}: no passages")
    ids = [p["passage_id"] for p in passages]
    duplicates = [pid for pid, n in Counter(ids).items() if n > 1]
    if duplicates:
        errors.append(f"duplicate passage IDs: {duplicates[:5]}")

    document_cache: dict[tuple[str, str], str] = {}
    for passage in passages:
        key = (passage["corpus"], passage["doc_path"])
        if key not in document_cache:
            path = out_dir / "normalized" / key[0] / (key[1] + ".md")
            if not path.exists():
                errors.append(f"missing normalised document: {path}")
                continue
            document_cache[key] = path.read_text(encoding="utf-8")
        markdown = document_cache[key]
        start, end = passage["char_start"], passage["char_end"]
        if not (0 <= start < end <= len(markdown)):
            errors.append(f"bad offsets: {passage['passage_id']}")
            continue
        if markdown[start:end] != passage["text"]:
            errors.append(f"text does not match offsets: {passage['passage_id']}")
        expected = hashlib.sha256(passage["text"].encode("utf-8")).hexdigest()[:12]
        if passage["content_hash"] != expected:
            errors.append(f"content hash mismatch: {passage['passage_id']}")
        if not passage["passage_id"].startswith(passage["section_id"] + "/"):
            errors.append(f"section ID mismatch: {passage['passage_id']}")

    summary = {
        "ok": not errors,
        "passages": len(passages),
        "documents": len(document_cache),
        "by_corpus": dict(sorted(counts.items())),
        "unique_ids": len(set(ids)),
        "errors": errors[:50],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smoke.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--corpus",
        action="append",
        choices=CORPUS_ORDER,
        help="corpus to extract; repeatable (default: all)",
    )
    parser.add_argument("--chunk-size", type=int, default=512, help="target tokens")
    parser.add_argument("--overlap", type=int, default=0, help="overlap tokens")
    parser.add_argument("--skip-build", action="store_true", help="reuse existing generated HTML")
    parser.add_argument("--smoke-only", action="store_true", help="validate existing output only")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--build-dir", type=Path, default=BUILD_DIR)
    args = parser.parse_args(argv)

    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    if not 0 <= args.overlap < args.chunk_size:
        parser.error("--overlap must be >= 0 and smaller than --chunk-size")

    if args.smoke_only:
        summary = smoke(args.out_dir)
        print(json.dumps(summary, indent=2))
        return 0 if summary["ok"] else 1

    names = args.corpus or CORPUS_ORDER
    results: dict[str, dict[str, Any]] = {}
    for corpus in names:
        if args.skip_build:
            html_dir = {
                "python": args.build_dir / "python" / "html",
                "docker": args.build_dir / "docker" / "html",
                "postgres": args.build_dir / "postgres" / "html",
                "git": args.build_dir / "git" / "html",
            }[corpus]
            if not html_dir.exists():
                raise ToolchainError(f"{corpus}: {html_dir} missing; run without --skip-build")
        else:
            html_dir = BUILDERS[corpus](args.build_dir)
        results[corpus] = extract_corpus(
            corpus,
            html_dir,
            out_dir=args.out_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
        )

    write_outputs(
        results,
        out_dir=args.out_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    summary = smoke(args.out_dir)
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

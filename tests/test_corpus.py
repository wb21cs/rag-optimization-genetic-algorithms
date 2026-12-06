from __future__ import annotations

import hashlib
import json

import pytest
from corpus.extract import (
    OUT_DIR,
    chunk_document,
    clean_heading,
    html_to_markdown,
    parse_headings,
    slugify,
    smoke,
)


def test_slugify() -> None:
    assert slugify("Process Management") == "process-management"
    assert slugify("os.system()") == "os-system"
    assert slugify("!!!") == "section"
    assert clean_heading("`os` — Interfaces {#module-os}") == "os — Interfaces"


def test_html_to_markdown_keeps_docs_and_drops_chrome() -> None:
    html = """
    <html><head><title>Page</title></head><body>
      <nav><a href="/">nav link</a></nav>
      <div role="main">
        <h1>Title<a class="headerlink" href="#title">¶</a></h1>
        <p>Intro with <a href="/somewhere">a link</a> and <code>inline</code>.</p>
        <h2>Example</h2>
        <div class="highlight-python"><pre><code>print("hi")
</code></pre></div>
        <table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>
        <div class="admonition note"><p class="admonition-title">Note</p><p>Be careful.</p></div>
        <img src="x.png" alt="ignored">
      </div>
      <footer>footer link</footer>
    </body></html>
    """
    markdown, title = html_to_markdown(html, "python", "library/example")
    assert title == "Title"
    assert "# Title" in markdown
    assert "## Example" in markdown
    assert "```python" in markdown
    assert "| A | B |" in markdown
    assert "> **Note:**" in markdown
    assert "a link" in markdown
    assert "/somewhere" not in markdown
    assert "nav link" not in markdown
    assert "footer link" not in markdown
    assert "ignored" not in markdown


def test_headings_ignore_code_fences_and_disambiguate() -> None:
    markdown = """# Title

Intro.

```markdown
# not a heading
```

## Repeat

One.

## Repeat

Two.
"""
    headings = parse_headings(markdown)
    assert [heading.text for heading in headings] == ["Title", "Repeat", "Repeat"]
    assert [heading.slug for heading in headings] == ["title", "repeat", "repeat-2"]


def test_chunk_offsets_ids_and_hashes() -> None:
    markdown = """# Title

Intro paragraph with enough words to be its own chunk.

## Section

First paragraph in the section.

Second paragraph with more words.

```
code line one
code line two
```
"""
    passages = chunk_document(
        markdown,
        corpus="python",
        doc_path="library/example",
        title="Title",
        chunk_size=20,
        overlap=0,
    )
    assert len(passages) > 2
    ids = [passage["passage_id"] for passage in passages]
    assert len(ids) == len(set(ids))
    for passage in passages:
        start, end = passage["char_start"], passage["char_end"]
        assert markdown[start:end] == passage["text"]
        assert passage["section_id"] in passage["passage_id"]
        expected = hashlib.sha256(passage["text"].encode()).hexdigest()[:12]
        assert passage["content_hash"] == expected
        assert passage["ordinal"] >= 1


def test_chunk_overlap_produces_valid_offsets() -> None:
    markdown = "# Title\n\n" + "\n\n".join(
        f"Paragraph {index} " + "word " * 30 for index in range(8)
    )
    passages = chunk_document(
        markdown,
        corpus="git",
        doc_path="git-example",
        title="git-example",
        chunk_size=12,
        overlap=4,
    )
    assert len(passages) > 1
    for passage in passages:
        assert markdown[passage["char_start"] : passage["char_end"]] == passage["text"]


@pytest.mark.skipif(
    not (OUT_DIR / "passages.jsonl").exists(),
    reason="corpus output not built in this checkout",
)
def test_built_corpus_smoke() -> None:
    summary = smoke(OUT_DIR)
    assert summary["ok"], json.dumps(summary["errors"], indent=2)
    assert all(count > 0 for count in summary["by_corpus"].values())
    assert summary["unique_ids"] == summary["passages"]

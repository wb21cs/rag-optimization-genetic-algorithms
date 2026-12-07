# Presentation tooling for the RAG + GA defense

Research for the presentation-tooling decision. Compiled 2026-12-07. All URLs accessed 2026-12-07 unless noted.

Scope: a **10–15 minute, English, 12–18 slide** defense of this repo, delivered as a **real `.pptx`** (PDF is not accepted), with a **live demo** and a fallback. This document decides the toolchain, the skill install, and the design rules. It does not build the deck.

## Summary

| Decision | Choice | Why |
|---|---|---|
| Deliverable | Native `.pptx`, 16:9, **15 main slides + 3 backup** (18 total) | Meets the hard format requirement; backup slides absorb Q&A without inflating the talk |
| Primary builder | **In-repo `python-pptx` builder** + matplotlib figures + LaTeX-rendered equations | Native editable PPTX, exact layout control, Python already in the repo, native MP4 fallback via `add_movie`, no JS build step |
| Official skill | **Install `anthropics/skills` `pptx` for QA/OOXML only** | Its `slide_text.py` and `validate.py` are useful; its create path is `pptxgenjs` and its design defaults are consumer-deck, not academic |
| Content skill | Use `academic-pptx` as a **checklist**, not an executable dependency | Good action-title/exhibit rules (MIT), but stale references to an older official skill and a license-frontmatter mismatch |
| Runner-up | **Quarto `format: pptx`** | The only path here with native OMML equations and Markdown source; weaker layout control, and Quarto/Pandoc are not installed |
| Rejected | Beamer (PDF only), Marp/Slidev (image-first PPTX), raw PowerPoint (not reproducible) | Each fails a stated requirement or the “professional, reviewable” goal |
| Design | White, Arial/Consolas, navy + amber, assertion titles, one exhibit, ≤40 words, 32–36 pt titles / 22–24 pt body, 4.5:1 contrast, no decorative bars/icons | Peer-reviewed and standards-based rules, with the official skill’s “AI-slop” list as a backstop |
| Demo | 90-second scripted live beat + 3 screenshots and an optional 45–60 s MP4 | A live demo is required; a fallback is not optional |
| Honesty gate | **GA results do not exist yet**; do not invent convergence or test numbers | The repo currently has the embedding pilot, not a GA run; slides 11–12 are explicitly gated |

## The hard constraint: a real `.pptx`

A `.pptx` is a ZIP archive of OOXML parts; PowerPoint opens it and exposes text, shapes, tables, charts and notes as editable objects ([official skill](https://github.com/anthropics/skills/blob/main/skills/pptx/SKILL.md)). “Real” here means:

1. **It opens in PowerPoint without repair**, not just in a converter.
2. **Text and shapes are editable**, not a full-page screenshot per slide.
3. **Equations are either native OMML or high-resolution images**, not plain-text fractions.
4. **The demo fallback lives inside the file** (screenshots, optionally MP4), not in a separate folder.

This rules out Beamer, whose native output is PDF/PostScript ([CTAN](https://ctan.org/pkg/beamer)), and makes the default Marp/Slidev PPTX exports suspect: both rasterize each slide by default ([Marp CLI](https://github.com/marp-team/marp-cli), [Slidev export](https://sli.dev/guide/exporting)). Their “editable” modes are better, but still leave key content as pictures.

## Toolchain comparison

Scores are 1–5, higher is better. “Native” means editable OOXML, not a PDF or a page image.

| Tool | Native | Editable | Math | Layout control | Repo data | Demo media | Windows/offline | Setup | Reproducible | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`python-pptx`** | 5 | 5 | 2 | 5 | 5 | 5 | 5 | 4 | 5 | **Primary**: native deck, exact grid, Python, `add_movie` fallback |
| **Quarto `format: pptx`** | 5 | 5 | 5 | 2 | 4 | 2 | 4 | 3 | 5 | **Runner-up**: native OMML math and Markdown, but Pandoc’s layouts are coarse |
| **Slidev** | 4 | 4 | 2 | 3 | 3 | 2 | 3 | 2 | 4 | Not primary: `pptx` is images; editable mode rasterizes KaTeX/SVG/video |
| **Marp** | 3 | 2 | 3 | 3 | 3 | 2 | 4 | 4 | 5 | Not primary: `--pptx` is pre-rendered images; editable mode is experimental |
| **Beamer** | 1 | 1 | 5 | 4 | 4 | 2 | 5 | 4 | 5 | Disqualified: PDF, not PPTX |
| **Raw PowerPoint** | 5 | 5 | 5 | 5 | 2 | 5 | 5 | 5 | 1 | Last-mile only: not reviewable or reproducible |
| **`pptxgenjs`** | 5 | 5 | 2 | 5 | 3 | 5 | 4 | 3 | 4 | Official skill’s create path; not primary (JS, no math, design-forward defaults) |

### Why `python-pptx` wins

- **It produces the thing the course asked for.** Native text, tables, charts, speaker notes and media; PowerPoint 2016 can edit every slide.
- **The repo is Python.** The builder reads `runs/**.json`, `eval/**.jsonl` and `corpus/manifest.json` directly; no export step to a JS toolchain.
- **It gives exact layout control.** A 13.333 × 7.5 in canvas, 0.75 in margins, a fixed title baseline and a 12-column grid are enforceable in code. That is how the deck avoids the “Quarto report” look and the “AI template” look at the same time.
- **It can embed the demo fallback.** `add_movie()` is experimental but documented: it takes an MP4, a size, a MIME type and a poster frame ([API](https://python-pptx.readthedocs.io/en/latest/api/shapes.html#pptx.shapes.shapetree.SlideShapes.add_movie)). That is a better fallback than a folder of PNGs.
- **The math limitation is bounded.** `python-pptx` has no equation API; the request is open since 2014 ([#126](https://github.com/scanny/python-pptx/issues/126)) and the 2026 PR was not merged ([#1108](https://github.com/scanny/python-pptx/pull/1108)). For 2–3 equations, render LaTeX to a 600 DPI transparent PNG with MiKTeX’s `latex` + `dvipng` (both installed here). At that resolution the equation is clean at projection scale, and the rest of the deck stays editable.

The cost is code: roughly 400–700 lines for a 15-slide deck with helpers. That is a one-time cost, and it is reviewable in a way a binary `.pptx` is not.

### When Quarto is the better choice

Choose Quarto if **native, editable equations** matter more than pixel-level layout, and the team is comfortable with Markdown. Pandoc’s PowerPoint writer renders math as OMML, so equations remain editable in PowerPoint ([Pandoc manual](https://pandoc.org/MANUAL.html#math-rendering)). Quarto’s PPTX output supports incremental lists, two columns, speaker notes, background images and a custom `reference-doc` ([Quarto](https://quarto.org/docs/presentations/powerpoint.html)).

It is not primary because:

- Pandoc chooses from a fixed set of named layouts; there is no absolute positioning. Figure-first slides with callouts must be baked into the figure.
- Quarto and Pandoc are **not installed** on this machine, and the deck would need a reference template designed in PowerPoint anyway.
- Native video embedding is not a documented Pandoc PPTX feature; the demo fallback would be screenshots.

If the team already uses Quarto, this is a legitimate choice. If not, adding it for 15 slides is more setup than `python-pptx`.

### Why not Marp or Slidev

Marp’s `--pptx` output “usually consists of pre-rendered background images”; `--pptx-editable` is experimental, requires both a browser and LibreOffice Impress, can fail or degrade on complex themes, has lower reproducibility than the regular PPTX export, and does not support presenter notes ([Marp CLI](https://github.com/marp-team/marp-cli)). Slidev’s `--format pptx` exports slide images; `--format pptx-editable` rebuilds native shapes but “anything PowerPoint has no equivalent for” stays a picture—including **KaTeX formulas, SVG, Mermaid, icons and videos** ([Slidev](https://sli.dev/guide/exporting)).

For a math + figure + demo academic deck, both leave the most important content as pixels and add a Node/Chromium/LibreOffice toolchain. They are good web-slide tools; they are not the right primary for this deliverable.

### Why not Beamer

Beamer is a LaTeX class for producing presentations, with PDF/PostScript output ([CTAN](https://ctan.org/pkg/beamer)). It has the best math typesetting of the group, but it cannot produce a native `.pptx`. Converting its PDF to PPTX would not give editable slides, and the course explicitly does not accept PDF. If the requirement changes to “PDF accepted”, Beamer becomes the strongest option. The requirement has not changed.

### Why not raw PowerPoint

Manual PowerPoint can look the best, but it is not reproducible, not diffable, and not reviewable by three collaborators. A 15-slide deck edited by hand will drift in title position, body size and spacing. Use PowerPoint only for last-mile fixes after the builder is frozen, and do not rebuild afterward.

## The official `pptx` skill: install it for QA, not for design

The official skill lives at [`skills/pptx`](https://github.com/anthropics/skills/tree/main/skills/pptx), is Apache-2.0 per its [LICENSE.txt](https://github.com/anthropics/skills/blob/main/skills/pptx/LICENSE.txt), and is actively maintained: the skill file was last updated in commit `e4bb5d9` on 2026-11-16; the repo head was `c82f95b` on 2026-12-04. The repository has ~205,500 stars (as of 2026-12-07); the root has no detected license file, while the per-skill LICENSE.txt is Apache-2.0.

### What it actually does

| Task | Path | Useful here? |
|---|---|---|
| Create | Write a `pptxgenjs` script | **No**—JS, no equations, consumer design defaults |
| Edit | Unpack OOXML, edit `slideN.xml`, rezip | **Yes**—last-mile fixes |
| Read | `python scripts/slide_text.py deck.pptx` | **Yes**—content/notes QA |
| Thumbnail | `python scripts/thumbnail.py ...` | **No**—requires LibreOffice, absent here |
| Validate | `python scripts/office/validate.py deck.pptx` | **Yes**—schema, relationships, charts |
| Convert | LibreOffice helper (`scripts/office/soffice.py`, `run_soffice`) | **No**—`soffice` absent; use PowerPoint export |

Its dependency list is `pptxgenjs` (npm), `python-pptx`, `Pillow`, `defusedxml`, `lxml`, LibreOffice (`soffice`) and `pdftoppm` (Poppler) ([SKILL.md](https://github.com/anthropics/skills/blob/main/skills/pptx/SKILL.md#dependencies)). On this machine:

- Node 24.22.0 and npm 11.19.1 exist, but `pptxgenjs` is **not installed** globally.
- LibreOffice/`soffice` is **not installed**.
- `pdftoppm` **is** available via MiKTeX (`E:\MiKTeX\miktex\bin\x64\pdftoppm.exe`).
- PowerPoint 2016 (x86) is installed at `C:\Program Files (x86)\Microsoft Office\root\Office16\POWERPNT.EXE`.

So the skill’s *create* path is not turnkey here, and its *visual QA* path needs adaptation. The Python-only scripts (`slide_text.py`, `validate.py`) should work once their dependencies are installed.

### Design defaults to ignore

The official skill is excellent at what it is for—consumer/pitch decks—but several defaults are wrong for an academic defense:

- It recommends **1.5–2 minutes per slide**; a 15-minute talk then has 8–10 slides, not 15. PLOS’s 1 minute/slide is the better planning rule ([PLOS](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009554)).
- It recommends **14–16 pt body text**; that is below the academic floor and below IEEE SA’s 28 pt body for a conference room ([IEEE SA](https://standards.ieee.org/wp-content/uploads/2024/01/2024-eipatd-presentation-guidelines.pdf)).
- It says **“Don’t create text-only slides”** and recommends adding images, icons, charts or visual elements. For academic work, a decorative icon added to satisfy a checklist is worse than whitespace; nonessential images and SmartArt can backfire ([Penn State pilot studies](https://www.assertion-evidence.com/research-papers.html)).
- It encourages a **bold palette, dark/light “sandwich”, and a visual motif**. A defense should look like a paper talk, not a product launch.

Two of its rules are directly useful and should be kept:

> “**NEVER use accent lines under titles**—these are a hallmark of AI-generated slides.”
>
> “**NEVER add decorative color bars or accent stripes** … These read as AI-generated filler.”
>
> — [official skill, Avoid list](https://github.com/anthropics/skills/blob/main/skills/pptx/SKILL.md#avoid-common-mistakes)

Also keep its **safe-font list** (Arial, Calibri, Cambria, Times New Roman, Courier New, Bookman Old Style, Century Schoolbook) and its **visual QA checklist** (overflow first, overlaps, <0.3 in gaps, <0.5 in margins, inconsistent titles, leftover placeholders). Those are genre-neutral.

### Verdict

**Install the official `pptx` skill globally for QA and OOXML editing. Do not use its create path or its design defaults for this deck.** Its `slide_text.py` + `validate.py` + PowerPoint export is a strong Windows QA loop. It is not a substitute for a layout system.

## Agent Skills and install locations

The Agent Skills format is a directory with a `SKILL.md` file: YAML frontmatter (`name`, `description`) plus Markdown, with optional `scripts/`, `references/` and `assets/` ([specification](https://agentskills.io/specification)). The spec defines the **format**, not an install path. Discovery is the client’s job.

| Client | Global | Project | Notes |
|---|---|---|---|
| **Claude Code** | `~/.claude/skills/<name>/SKILL.md` | `.claude/skills/<name>/SKILL.md` | Personal vs project skills ([docs](https://code.claude.com/docs/en/skills)) |
| **opencode** | `~/.config/opencode/skills/<name>/SKILL.md` | `.opencode/skills/<name>/SKILL.md` | Native paths; project wins on ID collision ([docs](https://opencode.ai/docs/skills/)) |
| **opencode compatibility** | `~/.claude/skills`, `~/.agents/skills` | `.claude/skills`, `.agents/skills` | Read for compatibility, not the native opencode path |

`C:\Users\MSI\.agents\skills` is therefore **not a Claude Code standard location**. It *is* an opencode compatibility location. On this machine (2026-12-07):

- `C:\Users\MSI\.agents\skills` has **38 skill directories**; none is a pptx/presentation skill.
- `C:\Users\MSI\.claude\skills` does not exist.
- `C:\Users\MSI\.config\opencode\skills` contains only `roblox-game`.

So there is no existing PowerPoint skill to reuse. Installing one is a real choice, not a configuration toggle.

### Install the official skill (opencode, global)

```powershell
$src = Join-Path $env:TEMP "anthropic-skills"
git clone --depth 1 https://github.com/anthropics/skills.git $src
$dest = Join-Path $HOME ".config\opencode\skills"
New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item -Recurse (Join-Path $src "skills\pptx") (Join-Path $dest "pptx")
```

For a project-local copy (higher precedence, committed if the team agrees):

```powershell
New-Item -ItemType Directory -Force ".opencode\skills" | Out-Null
Copy-Item -Recurse (Join-Path $src "skills\pptx") ".opencode\skills\pptx"
```

If you are reinstalling, remove the old `pptx` directory first; `Copy-Item` nests the source when the destination already exists.

**Installed on this machine:** `~/.config/opencode/skills/pptx` at `c82f95b` (the repo head above), and the `slides` dependency group is now in `pyproject.toml` (`uv sync --group corpus --group slides`). Both `slide_text.py` and `office/validate.py` were smoke-tested against a generated 16:9 deck. The deck itself is tracked in #48.

### Install the official skill (Claude Code)

From the repository [README](https://github.com/anthropics/skills#claude-code):

```text
/plugin marketplace add anthropics/skills
/plugin install document-skills@anthropic-agent-skills
```

Or copy the `skills/pptx` directory into `~/.claude/skills/pptx`.

Pin the commit in the install note. At the time of writing, the skill file is `e4bb5d960d87126ff3b3a8af1a104b7db67560ba` (2026-11-16); the repo head is `c82f95bc9d46711013adb11f692bcd915f559ce0` (2026-12-04). Do not install from an unpinned `main` and expect the same scripts six months later.

## Community skills: what is real, what is stale, what is the wrong genre

Star counts and last-push dates are from the GitHub API on 2026-12-07.

| Skill | What it is | Evidence | Verdict |
|---|---|---|---|
| [`Gabberflast/academic-pptx-skill`](https://github.com/Gabberflast/academic-pptx-skill) | Content/structure rules for academic decks: action titles, one exhibit, ~40 words, citations, white background | 1,816★, MIT, last push 2026-07-14 | **Use as a checklist, not a dependency.** Rules are sound; references to `pptxgenjs.md`/`editing.md` are stale, and the frontmatter says “Proprietary” while [`LICENSE`](https://github.com/Gabberflast/academic-pptx-skill/blob/main/LICENSE) is MIT |
| [`zouchenzhen/thesis-defense-pptx-skill`](https://github.com/zouchenzhen/thesis-defense-pptx-skill) | Windows + PowerPoint COM, template-preserving, editable defense PPTX, visual overflow checks, 12–16 slides | 287★, Apache-2.0, last push 2026-11-09 | **Borrow the QA pattern, not the skill.** It assumes a thesis PDF/LaTeX and a university template; this repo has neither. Its COM export/overflow scripts are the best Windows-specific idea in the list |
| [`Noi1r/beamer-skill`](https://github.com/Noi1r/beamer-skill) | Full Beamer lifecycle: create, compile, review, TikZ audit | 384★, MIT, last push 2026-08-12 | **Not applicable.** Beamer is PDF-only; the deliverable is PPTX |
| [`minorun365/minorun-marp-skill`](https://github.com/minorun365/minorun-marp-skill) | Marp slide workflow in Japanese: story, timing, figures, inspection | 435★, Apache-2.0, last push 2026-11-29 | **Not applicable.** Marp’s PPTX is image-based, and the skill’s content is Japanese |
| [`obra/superpowers`](https://github.com/obra/superpowers) | Agentic skills framework | 334,418★, MIT, last push 2026-12-07 | **No slide skill.** Its tree has no `ppt`/`slide`/`presentation` paths; installing it would not help this deck |
| [`ComposioHQ/awesome-claude-skills`](https://github.com/ComposioHQ/awesome-claude-skills) | Curated list | 81,204★, no license, last push 2026-09-18 | **It points to the official `pptx` skill**; there is no separate presentation skill to evaluate |

Adjacent, not a skill: [`hugohe3/ppt-master`](https://github.com/hugohe3/ppt-master) (83,035★, MIT, active 2026-12-07) generates native decks from documents. It is a document-to-deck generator, not a slide-quality skill; it was not evaluated hands-on and is not part of this recommendation.

### The `academic-pptx` verdict in detail

It gets the important things right:

- **Action titles**: every content slide title is a complete sentence stating the takeaway; the “ghost deck” test reads only titles.
- **Exhibit discipline**: one exhibit per slide; annotate the finding; figure left, interpretation right; rebuild figures at presentation resolution.
- **Text discipline**: ~40 words per slide, 3–5 bullets, 20 pt body floor, 24–28 pt titles.
- **Citations**: cite on the slide; full references before the appendix.
- **Architecture**: conclusion stays up during Q&A; no “Thank you” slide.

But it is not installable as-is against the current official skill: its Quick Reference sends the reader to `pptxgenjs.md` and `editing.md`, which no longer exist in the official skill’s current layout. Treat the Markdown as a checklist and copy the rules you need. Do not wire it into the agent as an executable skill and expect the cross-references to resolve.

## opencode configuration

No configuration is needed for a skill placed in `.opencode/skills/` or `~/.config/opencode/skills/`; opencode discovers it. Extra locations can be added with the `skills` array in `opencode.json` ([docs](https://opencode.ai/docs/skills/)):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "skills": ["./slides/skills", "~/shared/opencode-skills"]
}
```

A project skill that encodes the “no fabricated GA numbers” rule is worth more than a generic presentation skill. A minimal example:

```markdown
---
name: defense-deck
description: Build, validate, and visually QA the RAG+GA defense deck.
---

# Defense deck

1. Read `docs/research/presentation-tooling.md`.
2. Build: `uv run python slides/build_deck.py`.
3. Content QA: `uv run python .opencode/skills/pptx/scripts/slide_text.py slides/defense.pptx`.
4. Package QA: `uv run python .opencode/skills/pptx/scripts/office/validate.py slides/defense.pptx`.
5. Never invent GA numbers. Read `runs/ga-*/manifest.json`; if it does not exist, label the slide as pending.
```

This is intentionally narrow. It does not try to be a design skill; it points at the rules and the artifacts.

## Recommended toolchain: an in-repo `python-pptx` builder

### Setup

The project venv is Python 3.13.18 and currently has **no** `python-pptx` or `matplotlib`. The system Python 3.11 has `python-pptx 1.0.2` and `matplotlib 3.10.6`, but the deck must build in the repo environment. Add a `slides` dependency group:

```powershell
uv add --group slides python-pptx matplotlib pillow defusedxml lxml
```

`python-pptx` 1.0.2 requires Python ≥3.8 and depends on Pillow, XlsxWriter, lxml and typing-extensions ([PyPI](https://pypi.org/project/python-pptx/)). `defusedxml` and `lxml` are for the official skill’s QA scripts. If the team never runs those scripts, `python-pptx` + `matplotlib` is enough. The PyPI classifiers stop at Python 3.12; the package is pure Python, so 3.13 should work, but verify `import pptx` first. If it fails, build with `uv run --python 3.11` or the system interpreter.

Optional, only if using the official skill’s create path (not recommended):

```powershell
npm install pptxgenjs
```

Optional, only for the skill’s thumbnail/convert scripts:

- LibreOffice with `soffice` on `PATH`. It is **not installed** here. Use PowerPoint’s PDF export instead.

The QA commands below assume a project-local copy at `.opencode/skills/pptx`. If you installed the skill globally, replace that prefix with `~/.config/opencode/skills/pptx`.

### Proposed file layout

```text
slides/
  build_deck.py        # source of truth: content + layout
  theme.py             # colors, type scale, grid, helpers
  figures.py           # reads runs/ + eval/ -> PNG figures
  assets/
    pipeline.png       # architecture diagram (matplotlib or drawn shapes)
    equations/         # 600 DPI equation PNGs
    demo/              # 3 screenshots + optional demo.mp4 + poster.jpg
  defense.pptx         # build artifact; commit the final submission copy
  renders/             # QA images; add to .gitignore
```

`data/` and `runs/` are gitignored, so the builder must read them when present and fail with a clear message when they are not. Do not commit raw run records; commit the figures and the final deck.

### Build and QA commands

```powershell
# Build
uv run python slides/build_deck.py --out slides/defense.pptx

# Regenerate figures from the measured run
uv run python slides/figures.py `
  --embedding-run runs/embedding-bench/frozen-dev/2026-12-07 `
  --out slides/assets

# Content QA (titles, text, tables, notes)
uv run python .opencode/skills/pptx/scripts/slide_text.py slides/defense.pptx

# Package/schema QA
uv run python .opencode/skills/pptx/scripts/office/validate.py slides/defense.pptx

# Visual QA: open in PowerPoint, File > Export > Create PDF, then:
New-Item -ItemType Directory -Force slides/renders | Out-Null
pdftoppm -jpeg -r 150 slides/defense.pdf slides/renders/slide
```

Inspect **every** rendered slide. The official skill’s first visual check is text overflow; then overlaps, gaps <0.3 in, margins <0.5 in, title positions that drift, and leftover placeholders. `validate.py` is necessary but not sufficient: the skill itself warns that a pass is not proof PowerPoint will not repair the file, so open it in PowerPoint before submission.

On Windows, the PowerPoint export step can be automated with COM; the `thesis-defense` skill’s `export_pptx_png.ps1` and `inspect_pptx_overflow.ps1` are examples. The manual export is sufficient for 15 slides and avoids adding another script.

### Builder architecture

Keep the builder boring:

- **`theme.py`** holds the palette, type scale, margins and helper functions: `add_title`, `add_body`, `add_figure`, `add_table`, `add_equation`, `add_footer`, `add_notes`.
- **`figures.py`** is deterministic: reads JSON, writes PNG at 300 DPI, uses the same colors and fonts as the deck. No network, no random seeds except fixed ones.
- **`build_deck.py`** is a list of slide functions. Each function asserts its text length and line count where possible. At the end, assert `12 <= len(prs.slides) <= 18`.
- **`assets/`** holds only files the deck needs. Keep the final `.pptx` under ~20 MB; a 30–60 s 720p MP4 is a few MB, screenshots are smaller.
- **Speaker notes** are written in the same slide function: claim, evidence, transition. No full script.

`python-pptx` has several sharp edges that the builder must handle explicitly:

| Edge | What to do |
|---|---|
| No equation API | Render LaTeX to PNG at 600 DPI; place with `add_picture`; put the symbol definitions in a text box below |
| No slide duplication | Build each slide from a blank layout; use the official skill’s `add_slide.py` only for last-mile OOXML edits |
| `text_frame.text = "..."` collapses formatting | Set `run.text` on individual runs; style each run |
| `add_picture` cannot read SVG/EMF | Export PNG (300 DPI) from matplotlib or PowerPoint |
| No public table-cell border API | Use fills, whitespace and a header tint; avoid vertical rules; do not hand-patch XML for borders |
| No font embedding | Use Arial/Consolas; they ship with Office and render on the defense machine |
| No auto text-fit measurement | Leave ~10% slack; set `word_wrap=True`, `auto_size=NONE`; verify in PowerPoint |
| `add_movie` is experimental | Specify size, `mime_type="video/mp4"`, and a poster frame; test on the actual PowerPoint 2016 machine |

## Technical notes that decide quality

### Equations

For 2–3 equations, do not fight `python-pptx`. Render with MiKTeX:

```latex
\documentclass[12pt]{article}
\usepackage[margin=2pt]{geometry}
\usepackage{amsmath}
\pagestyle{empty}
\begin{document}
$\displaystyle
\begin{aligned}
\mathrm{fitness}(g)
&= \frac{1}{|Q|}\sum_{q\in Q}\mathrm{nDCG@10}(q;g)\\
&\quad -0.01\cdot\frac{1}{|Q|}\sum_{q\in Q}
\frac{\mathrm{tokens}(q;g)}{1000}
\end{aligned}$
\end{document}
```

```powershell
latex -interaction=nonstopmode eq.tex
dvipng -D 600 -T tight -bg Transparent eq.dvi -o eq.png
```

Both `latex` and `dvipng` are available here via MiKTeX. Use the same preamble for every equation so the type is consistent; put “where …” definitions in 16–18 pt body text, not inside the image. Add alt text to the picture. If LaTeX fails, matplotlib mathtext is the fallback; it supports a subset, enough for nDCG and the fitness formula.

Do **not** typeset an equation as Arial text with `^` and `/`. It reads as a code snippet, not a formula.

### Figures

- 300 DPI PNG, sized to the final slide dimensions; no SVG/EMF.
- Arial labels at 10–12 pt in the final image (not 8 pt); one idea per chart.
- No top/right spines, no 3D, no pie charts, no gradient fills, no drop shadows.
- Direct-label the series; annotate the finding with one callout (“+7.2 pp”, “n = 533”).
- Use the Okabe–Ito palette for categorical series: `#0072B2`, `#E69F00`, `#009E73`, `#CC79A7`, `#56B4E9`, `#D55E00`, `#F0E442`, `#000000` ([J\*Fly](https://jfly.uni-koeln.de/color/), [Wong 2011](https://www.nature.com/articles/nmeth.1618)). Pair color with line style or direct labels; color alone is not an encoding.
- Put the source, split and n in the caption: “Generated dev, n = 533; frozen run 2026-12-07; 26,923 passages (PostgreSQL partial).”

### Tables

- Native PPTX tables, not screenshots, for 3–5 rows.
- Header bold, one tinted header row, no vertical rules, no banding. Use whitespace instead of borders.
- 18–20 pt cell text; 12–14 pt source line below.
- Highlight one cell with an amber tint **and** bold text, not color alone.
- Do not put a 20-row table on a main slide; move it to backup.

### Media and demo fallback

- `add_movie(mp4, left, top, width, height, poster_frame_image=..., mime_type="video/mp4")`.
- 30–60 s, 1280×720 or 1920×1080, H.264/AAC MP4. `ffmpeg` is not installed; Windows Game Bar or PowerPoint’s screen recording can produce MP4.
- Test the file on the **defense machine**, not just the build machine. PowerPoint 2016’s codec support is the risk.
- The primary fallback is three full-resolution screenshots; the MP4 is a bonus. If the MP4 does not play, the screenshots still carry the beat.
- Caption the video for accessibility, or provide a text transcript in the speaker notes.

### Fonts

Use **Arial** for titles and body, **Consolas** for code. Arial is on the official skill’s safe list; Consolas is not on that list, but it ships with Office/Windows and is stable for short code lines. If Consolas is missing, use Courier New, which is on the safe list. Do not use Aptos (unreliable across Office versions) or a downloaded font (no embedding in `python-pptx`). If the school template mandates a font, use it and add 10% size slack; verify on the defense machine.

## Design rules for an academic, non-slop deck

### What the sources actually say

| Source | Rule taken |
|---|---|
| [PLOS Comput Biol, Naegle 2021](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009554) | One idea per slide; **1 minute per slide** (20-minute talk ≈ 20 slides); high contrast; sans serif; large text; backup screenshots for video; avoid animations |
| [Patterson, “How to Give a Bad Talk”](https://people.eecs.berkeley.edu/~pattrsn/talks/BadTalk.pdf) | The inverse checklist: don’t be unreadable, don’t use small fonts, don’t read, don’t skip practice. “Commandment X is most important.” |
| [MIT CommKit](https://mitcommlab.mit.edu/eecs/commkit/slideshow/) | The slide title is the takeaway; the audience should follow the story by reading titles |
| [IEEE SA guidelines](https://standards.ieee.org/wp-content/uploads/2024/01/2024-eipatd-presentation-guidelines.pdf) | 16:9; titles ≥36 pt; body ≥28 pt (24 pt case-by-case); ≤6 main points; 30 min → max 25 slides, 20 ideal; English |
| [WCAG 2.2, 1.4.3](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html) | 4.5:1 for normal text; 3:1 for large text (≥18 pt or 14 pt bold) |
| [ACM SIGACCESS guide](https://www.sigaccess.org/welcome-to-sigaccess/resources/accessible-presentation-guide/) | High contrast; colorblind-safe; use more than color; describe visuals; caption video; large sans serif |
| [Assertion–Evidence](https://www.assertion-evidence.com/research-papers.html) | A sentence headline stating the message + visual evidence; studies report better comprehension/recall than topic-phrase + bullets |
| [Tufte, *Visual Display*](https://openlibrary.org/works/OL2824012W) | Remove chartjunk; maximize data-ink; no decoration that does not carry information |
| [Official `pptx` skill](https://github.com/anthropics/skills/blob/main/skills/pptx/SKILL.md#avoid-common-mistakes) | No accent lines under titles; no decorative color bars/stripes; no cream backgrounds; safe fonts; visual overflow check |
| [`academic-pptx`](https://github.com/Gabberflast/academic-pptx-skill) | Action titles; one exhibit; ~40 words; 20 pt body floor; citations; conclusion stays during Q&A |

### House rules (checkable)

| Rule | Concrete check |
|---|---|
| **One idea per slide** | The title states one claim; if the slide needs “and”, split it |
| **Action title** | Every content title is a complete sentence with a verb and a number/claim; no “Results”, “Method”, “Background” |
| **Ghost-deck test** | Read only the titles: they must form the argument, in order, without the body |
| **One exhibit** | One chart, table, diagram, equation or screenshot; not two unrelated exhibits |
| **Text budget** | ≤40 words in the body; 3–5 bullets; ≤6 elements total; if it doesn’t fit at 22 pt, cut words |
| **Type scale** | Title 32–36 pt bold; body 22–24 pt; captions 12–14 pt; footer 10–11 pt. Absolute floor 28/20; for a large room use IEEE’s 36/28 |
| **Contrast** | Body text ≥4.5:1 on white; large text ≥3:1 (we target 4.5:1 for all text). Verify with a contrast checker, not by eye |
| **Color** | Navy + amber + gray; color never the only encoding; check with a colorblind simulator; Okabe–Ito for charts |
| **No decoration** | No stock icons, clip art, emoji, gradients, shadows, accent bars, title underlines, progress bars or decorative rules |
| **No animation** | No entrance/exit effects, no auto-advance, no spinning transitions. The demo is the only motion |
| **Citations** | Every external claim/figure has a source line on the slide; n and split on every result |
| **Notation** | Define each symbol once; same symbol for the same quantity everywhere; units on every number |
| **Backup** | Demo screenshots, full tables and GA config are after the conclusion; the conclusion stays up during Q&A |
| **Rehearsal** | Timed run at 10 and 15 minutes; no reading; the demo is rehearsed offline |

### The look

- **Canvas:** 13.333 × 7.5 in (16:9).
- **Background:** white `#FFFFFF` for content; section dividers `#111827` with white text; no cream/beige.
- **Palette:** ink `#111827` (17.7:1 on white), navy `#1F4E79` (8.7:1), amber `#B45309` (5.0:1), muted `#4B5563` (7.6:1), hairline `#D1D5DB` for table rules only. All text colors pass 4.5:1 on white. Navy is a deliberate technical/institutional choice paired with amber, not the default Office blue; if the school template specifies a palette, use it and keep the contrast and one-accent rules.
- **Type:** Arial. Title 36 pt bold navy, body 24 pt ink, caption 12–14 pt muted, footer 10 pt muted. Code in Consolas 14–16 pt.
- **Grid:** 0.75 in margins; title baseline at 0.45 in; content top at 1.55 in; footer at 7.05 in; 0.3–0.5 in between blocks. Do not fill every inch.
- **Title slide:** white; title 40–44 pt; subtitle 20 pt; authors 16 pt; date 14 pt; no logo unless the school requires it. No decorative rule.
- **Section dividers:** 2–3 maximum; dark background; 40 pt white title; one sentence of orientation; no icons.
- **Results slides:** assertion title; one figure 8.5 × 4.6 in; one annotated finding; source line; no bullet list repeating the chart.
- **Tables:** 3–5 rows; header tint; no vertical rules; one highlighted cell with bold + tint.
- **Footer:** section name left, slide number right, 10 pt muted. No progress bar.
- **Equations:** centered, 28–32 pt visual size; one equation per slide; definitions below; 600 DPI PNG or native OMML.
- **Code:** Consolas 14–16 pt; 5–8 lines maximum; highlight one line with an amber tint; never a full script.

### The “slop” test

A slide is slop if a viewer can remove the decoration and lose nothing. The official skill names the two most reliable tells: **accent lines under titles** and **decorative color bars/stripes**. Add these:

- a stock icon that restates the title;
- a gradient or drop shadow on a box;
- a full-width header/footer bar;
- a “team” slide with circular avatars;
- a “Thank you” slide after the conclusion;
- three bullets that each restate the title;
- a chart with a legend, gridlines, 3D perspective and no annotation;
- a fake number or an unlabeled placeholder.

The academic override is simple: **the exhibit is the visual**. A diagram, a table, an equation, a screenshot or a well-set sentence is enough. Do not add an icon to satisfy “every slide needs a visual”.

## What the repo can claim today

This matters more than the toolchain: the deck must not invent GA results. The repo state on 2026-12-07:

| Area | Status | Evidence |
|---|---|---|
| Corpus | Committed manifest: **31,939 passages** (Docker 13,134; Python 8,546; PostgreSQL 7,122; Git 3,137). Windows build: **26,923** (PostgreSQL partial, 2,107; Docker 13,133) | `corpus/manifest.json`, `docs/setup/embeddings.md` |
| Generated questions | **885** frozen (663 dev / 222 test); model `openai/gpt-oss-120b`; pass rate 0.9393; **audit: null** | `eval/generation-manifest.json` |
| Human questions | **150** (100 dev / 50 test) | `eval/questions.jsonl` |
| Prompt/tokenizer | Implemented | `src/ragopt/prompt.py`, `src/ragopt/tokenizer.py` |
| Embedding pilot | Measured: BGE vs MiniLM; generated dev n = 533; human dev n = 100 | `runs/embedding-bench/frozen-dev/2026-12-07/` |
| Index/eval CLI | Stubs that exit “not implemented” | `README.md` |
| GA | **Not implemented; no `runs/ga-*`** | `src/ragopt/` contains only `prompt.py`, `tokenizer.py`, CLI stubs |
| Live demo | **Not implemented** | `src/ragopt/cli/` |
| Deck | Not built | this document |

### May claim today

- The **evaluation protocol** is specified reproducibly: frozen splits, hashes, a single scalar fitness, and run-record requirements.
- **BGE-small is the better of the two tested embeddings for this corpus** in the pilot: +7.2 pp nDCG@10 on generated dev (0.738 vs 0.666) and +10.7 pp on human dev (0.700 vs 0.593), at a token cost worth ~0.003 nDCG ([`docs/setup/embeddings.md`](../setup/embeddings.md)).
- The committed corpus manifest contains **31,939 target passages**; the Windows build has **26,923**; the question pipeline produced **885 generated questions**, with the caveats above.

### May not claim today

- “The GA improves nDCG by X.” There is no GA run.
- A convergence curve, a final genome, an ablation, or a test score.
- “The generated questions were audited.” The manifest says `audit: null`.
- Absolute four-corpus numbers. The measured run is 26,923 passages, not 31,939.
- Demo performance. The demo was not run during this research.

### If the GA runs land before the defense

Fill slides 11–12 from `runs/ga-<id>/manifest.json` and the per-genome results. Report **K**, seeds, budget, the test n, the Wilson CI and the dev–test gap. If the gap is ≥5 pp, call it overfit rather than reporting the dev number (per [`eval-metrics-and-reproducibility.md`](eval-metrics-and-reproducibility.md) §A.9). Do not cherry-pick the best generation; show the best and mean fitness per generation.

### If they do not

Do **not** show a fake curve. Replace slides 11–12 with:

- “The GA protocol is frozen before the first run” (population, generations, seeds, budget, K, stopping rule);
- “What we can claim today is the pilot” (the embedding result and the evaluation infrastructure).

A missing result is a smaller penalty than a fabricated one. A defense that says “the GA is designed, the pilot is measured, and here is the protocol” is defensible; a fake convergence plot is not.

## Slide skeleton, mapped to repo artifacts

15 main slides + 3 backup = 18. Times are for the 15-minute plan; the 10-minute column is the cut. “Gate” means the slide depends on a run that does not exist yet.

| # | Action title (the claim) | Exhibit / content | Artifact(s) | 15 min | 10 min |
|---|---|---|---|---|---|
| 1 | **Optimizing RAG with a genetic algorithm** | Title, team, course, date; subtitle: “A pinned local pipeline, a frozen evaluation, and an honest test” | `README.md`, `GLOSSARY.md` | 0:15 | 0:10 |
| 2 | **RAG quality is a pipeline problem, not a model swap** | 5 knobs feeding one score; 2 bullets on why hand-tuning is costly | `README.md`, `docs/setup/embeddings.md` | 0:50 | 0:35 |
| 3 | **The baseline is pinned and local; the retrieval stage is measured** | Pipeline diagram: corpus → 512-token passages → BGE → FAISS → top-k → prompt → Qwen3; mark the measured stage | `config/models.toml`, `docs/setup/embeddings.md`, `docs/setup/hardware.md` | 0:50 | 0:35 |
| 4 | **The knobs interact, so exhaustive tuning is the wrong tool** | Schematic “grid vs GA” search; 3 reasons: discrete/mixed, non-differentiable, noisy but cheap fitness | `GLOSSARY.md`, `eval-metrics-and-reproducibility.md` §A.10 | 0:40 | 0:35 |
| 5 | **The genome varies chunking and retrieval; prompt and decoding stay frozen** | Gene table with a “cost class” column: cheap (k, mode, rerank) vs expensive (chunk size/overlap) | `GLOSSARY.md`, `eval-metrics-and-reproducibility.md` | 0:55 | 0:45 |
| 6 | **Fitness rewards ranking quality and punishes context bloat** | The fitness equation + 4 guardrails (k ≤ 10, recall@5 floor, token cap, frozen λ) | `eval-metrics-and-reproducibility.md` §A.10 | 1:00 | 0:50 |
| 7 | **The GA loop is standard; the evaluation discipline is not** | Loop diagram; seeds, elitism, logging, “test once” | future `src/ragopt/ga/`, `runs/ga-*` | 0:40 | — |
| 8 | **The evaluation set was frozen and hashed before tuning** | Split table: 663 generated dev / 222 test; 100 human dev / 50 test; 31,939 target vs 26,923 built | `corpus/manifest.json`, `eval/generation-manifest.json`, `eval/questions.jsonl` | 1:00 | 1:00 |
| 9 | **We touch the test split once, because selection bias dominates** | K vs optimism table (K=500 null simulation: 0.809 dev vs 0.701 test); Wilson CI for n=150 and n=50 | `eval-metrics-and-reproducibility.md` §A.9 | 0:55 | — |
| 10 | **BGE-small wins the embedding pilot by 7–11 nDCG points** | Two-group bar chart: generated dev n=533, human dev n=100; annotate +7.2 / +10.7 pp; token cost | `runs/embedding-bench/frozen-dev/2026-12-07/`, `docs/setup/embeddings.md` | 1:10 | 1:00 |
| 11 | **The GA must beat the baseline on dev and survive the dev→test gap** | Convergence + final-vs-baseline table (gate) | future `runs/ga-*`; `eval-metrics-and-reproducibility.md` §B | 1:10 | 1:00 |
| 12 | **A gain that costs more context is not a gain** | Ablation: nDCG vs retrieved tokens; which gene mattered (gate) | future `runs/ga-*` | 1:00 | 0:50 |
| 13 | **Live demo: one question, three things to watch** | 3-step checklist: retrieval, token budget, citation; one screenshot | `README.md`; `slides/assets/demo/` | 1:30 | 1:20 |
| 14 | **The threats are known, disclosed, and bounded** | 5-row table: partial PostgreSQL, audit null, seed variance, test n=50, demo model ≠ iteration model | `docs/setup/embeddings.md`, `eval-metrics-and-reproducibility.md` | 0:45 | 0:35 |
| 15 | **Conclusion: the evaluation protocol is reproducible; the GA is the next claim** | 3 claims + 1 limitation; no “Thank you” | this document + artifacts | 0:45 | 0:40 |
| 16 | **Backup: per-domain results and the full metric table** | 8-row per-domain table; batch/thread sweep | `runs/embedding-bench/frozen-dev/2026-12-07/`, `docs/setup/embeddings.md` | — | — |
| 17 | **Backup: demo screenshots and the recorded run** | 3 screenshots + optional 45–60 s MP4 + poster | `slides/assets/demo/` | — | — |
| 18 | **Backup: GA configuration, seeds, and run manifest** | Population, generations, seeds, K, budget, manifest path | future `runs/ga-*` | — | — |

The 15-minute plan sums to **13:25**, leaving ~1:35 for transitions and buffer. The 10-minute cut sums to **9:55**: drop slide 7 (fold one line into slide 6), compress 8+9 into one 1:00 table, and keep 12 at 0:50. That cut has only a 5-second buffer; rehearse it to 9:30. If the course counts backup slides, the total is still 16–18, inside the 12–18 range.

### Notes on the main slides

- **Slide 2** is the only “why this matters” slide. Keep it to one claim: the choices interact, so tuning one knob at a time is misleading.
- **Slide 3** is a diagram, not a bullet list. Draw six boxes and five arrows; label the model pins. Do not put the whole `config/models.toml` on the slide.
- **Slide 5** is where the project’s biggest design decision lives: if chunk size/overlap are genes, the GA needs re-chunking and re-embedding, which changes the budget. The slide must show the actual frozen schema, not a hopeful one. If chunking is fixed, say so and scope the claim to retrieval-only genes.
- **Slide 6** uses the exact fitness formula from the eval doc, not a paraphrase. The guardrails are part of the method, not footnotes.
- **Slide 8** is a table, not a paragraph. The audience needs the split sizes and the partial-corpus caveat before any result.
- **Slide 9** is the “we are not fooling ourselves” slide. The K=500 null simulation is the single most persuasive statistic in the deck.
- **Slide 10** is the only measured result that exists today. It should be the visual centerpiece of the first half.
- **Slides 11–12** are gated. If the GA is not run, use the protocol variant; do not decorate a blank chart.
- **Slide 13** is a performance, not a screenshot tour. The slide has three things to watch; the demo has 90 seconds.
- **Slide 14** pre-empts the questions the jury will ask. Put the partial PostgreSQL and `audit: null` on the slide before they are asked.
- **Slide 15** stays up during Q&A. No “Thank you” slide after it.

### If the talk is 10 minutes

Use slides **1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15** (13 main) and the three backups. Compress 8+9 into one table; fold the GA loop into the fitness slide. The demo gets 1:20, not 1:30. Rehearse the cut once; do not improvise it live.

## The live demo beat and its fallback

### The slide

Title: **“Live demo: one question, three things to watch.”**

Content:

1. **Retrieval** — the gold passage (or the best available passage) appears in the top-k; point to it.
2. **Budget** — the prompt stays under 2,000 retrieved tokens; point to the count.
3. **Citation** — the answer cites its sources (passage IDs or titles); point to the citation.

This is a retrieval/citation demo, not a generation benchmark. Use a **human dev question** from `eval/questions.jsonl`, not a test question. Record its ID in the speaker notes. If it is a Git/Docker/Python question, say why it is representative before you run it. The demo uses the **4B demo model**, not the 1.7B iteration model; label that on the slide or say it.

### The 90-second script

1. **0:00–0:15** — “This is the pipeline from slide 3, running locally. I’m asking one dev question; watch retrieval, budget and citation.”
2. **0:15–0:45** — Run the question. Show the top-k passages and point to the gold passage and its rank; if it is missing, say so.
3. **0:45–1:15** — Show the prompt/token count from the renderer or logs. “This is under the 2,000-token guard; the answer has room to breathe.”
4. **1:15–1:30** — Show the answer and citations. “The answer cites its sources; that is the evidence chain.”

Do not debug live. If it fails after ~20 seconds, switch to the fallback.

### The fallback

Keep the fallback in the backup block as slide 17. If the demo fails, jump to it with PowerPoint’s slide-number jump (type `17` + Enter) or `Ctrl+S` → All Slides; after the fallback, jump back to slide 14. If the demo works, continue to slide 14. Rehearse both jumps; fumbling one is worse than the fallback itself.

It contains:

- three full-resolution screenshots: question, retrieval, answer/citation;
- a 45–60 s MP4 with a poster frame, embedded with `add_movie`;
- a one-line caption per screenshot, so the beat works without narration;
- a text transcript in the speaker notes.

### Demo checklist

- [ ] Ollama is running; the 4B model is pulled and warm; `ollama ps` shows it.
- [ ] The index is built and the CLI/web UI starts from `localhost`.
- [ ] The exact question is typed in the speaker notes; it is a dev question.
- [ ] Wi-Fi can be off; the demo is fully local.
- [ ] Notifications off; sleep off; power plugged in.
- [ ] The projector is 16:9; the UI is at 125–150% zoom; the back row can read it.
- [ ] The fallback screenshots and MP4 are in the `.pptx`, not in a folder.
- [ ] The MP4 plays on the defense machine (not just the build machine).
- [ ] The “switch to fallback” trigger is 20 seconds; the presenter does not debug.

## Risks, confidence, and gaps

### High confidence

- The official `pptx` skill’s contents, license, scripts and dependency list: read from the repository at the current head (the skill file was last updated in `e4bb5d9`).
- The Agent Skills format and the install/discovery paths: read from the spec and the two clients’ docs.
- `python-pptx`’s equation gap and `add_movie` limitations: read from the issue tracker and API docs.
- Marp/Slidev/Quarto/Beamer output behavior: read from their own docs.
- The repo’s measured embedding numbers and corpus/question counts: read from the run record and manifests on this machine.
- The local environment: Python 3.13.18 (repo) vs 3.11.3 (system), `python-pptx 1.0.2`/`matplotlib 3.10.6` in the system Python only, Node 24.22.0, no `pptxgenjs`, no LibreOffice, PowerPoint 2016 x86, MiKTeX `latex`/`dvipng`/`pdftoppm`.

### Medium confidence

- PowerPoint 2016 will play the embedded H.264 MP4 on the defense machine. It should; test it.
- Arial/Consolas render identically enough across the three laptops. They ship with Office; verify on the demo machine.
- The `python-pptx` builder can hit the exact grid without text overflow. It can, with 10% slack and visual QA; this is engineering, not a guarantee.
- The GA will be implemented and run before the defense. The repo currently says otherwise.

### Low confidence / unverified

- Community skill quality beyond source inspection. `academic-pptx` is a checklist, not a tested dependency; `thesis-defense-pptx` was not run.
- Quarto’s PPTX output on this repo’s data. Quarto/Pandoc are not installed; the assessment is from docs.
- The actual defense projector, room brightness and audio. Rehearse in the room if possible.
- The exact GA effect size. There is no run; any number would be invented.

### Gaps

- No hands-on build of the deck was done for this document; the estimate of 400–700 lines is an engineering judgment.
- No GA run record exists; the outline’s slides 11–12 are gated.
- No LibreOffice, so the official skill’s thumbnail/convert path was not exercised; the PowerPoint export path is the adaptation.
- No Quarto install, so the runner-up was not rendered.
- No visual comparison of `python-pptx` vs Quarto output; the recommendation is based on control, math, media and environment fit, not a blind test.

## Submission checklist

- [ ] 12–18 slides total; 15 main + 3 backup for the 15-minute plan.
- [ ] 16:9; Arial/Consolas; titles 32–36 pt, body 22–24 pt, captions 12–14 pt.
- [ ] Every content slide has an action title; the ghost deck reads as an argument.
- [ ] ≤40 words per slide; ≤6 elements; one exhibit.
- [ ] Body text ≥4.5:1 on white; large text ≥3:1 (we target 4.5:1 for all text); colorblind check done.
- [ ] No accent bars, title underlines, stock icons, gradients, shadows or animations.
- [ ] Every figure has a source line, n and split; every number traces to a run manifest.
- [ ] No invented GA numbers; gated slides are labeled or replaced with the protocol.
- [ ] Demo rehearsed offline; fallback screenshots/MP4 are inside the `.pptx`; 20-second trigger.
- [ ] Speaker notes contain the claim, evidence and transition; timed at 10 and 15 minutes.
- [ ] `slide_text.py`, `validate.py`, and a full visual pass at 150 DPI; every slide inspected.
- [ ] Opens in PowerPoint 2016 without a repair prompt; exported PDF is only for QA, not submission.

## Sources

### Tooling and skills

| Source | What it supports |
|---|---|
| [anthropics/skills `pptx`](https://github.com/anthropics/skills/tree/main/skills/pptx) | Official skill location, scripts, create/edit/read/QA paths |
| [`skills/pptx/SKILL.md`](https://github.com/anthropics/skills/blob/main/skills/pptx/SKILL.md) | pptxgenjs create path, footguns, safe fonts, Avoid list, visual QA |
| [`skills/pptx/LICENSE.txt`](https://github.com/anthropics/skills/blob/main/skills/pptx/LICENSE.txt) | Apache-2.0 per-skill license |
| [Agent Skills specification](https://agentskills.io/specification) | Format: directory + `SKILL.md`; no mandated install path |
| [opencode Skills](https://opencode.ai/docs/skills/) | Native/compat discovery paths, precedence, `skills` array, frontmatter |
| [Claude Code Skills](https://code.claude.com/docs/en/skills) | `~/.claude/skills` and `.claude/skills` locations |
| [python-pptx docs](https://python-pptx.readthedocs.io/en/latest/) | Native PPTX creation, charts, notes |
| [`add_movie` API](https://python-pptx.readthedocs.io/en/latest/api/shapes.html#pptx.shapes.shapetree.SlideShapes.add_movie) | Experimental movie embedding, size/MIME/poster requirements |
| [python-pptx #126](https://github.com/scanny/python-pptx/issues/126) | No equation/OMML API; open since 2014 |
| [python-pptx #1108](https://github.com/scanny/python-pptx/pull/1108) | Math PR closed unmerged |
| [Quarto PowerPoint](https://quarto.org/docs/presentations/powerpoint.html) | `format: pptx`, incremental lists, columns, notes, `reference-doc`, backgrounds |
| [Pandoc manual: math](https://pandoc.org/MANUAL.html#math-rendering) | Docx/PowerPoint math rendered as OMML |
| [Marp CLI](https://github.com/marp-team/marp-cli) | `--pptx` pre-rendered images; experimental editable mode; browser/LibreOffice requirements |
| [Slidev exporting](https://sli.dev/guide/exporting) | `pptx` images; editable mode rasterizes KaTeX/SVG/Mermaid/icons/videos; Playwright |
| [CTAN beamer](https://ctan.org/pkg/beamer) | LaTeX presentation class; PDF/PostScript output |

### Community skills

| Source | What it supports |
|---|---|
| [academic-pptx-skill](https://github.com/Gabberflast/academic-pptx-skill) | Action titles, one exhibit, ~40 words, 20 pt floor, citations; MIT [LICENSE](https://github.com/Gabberflast/academic-pptx-skill/blob/main/LICENSE) |
| [thesis-defense-pptx-skill](https://github.com/zouchenzhen/thesis-defense-pptx-skill) | Windows + PowerPoint COM, template preservation, 12–16 slides, visual overflow checks |
| [beamer-skill](https://github.com/Noi1r/beamer-skill) | Beamer lifecycle; not applicable to PPTX |
| [minorun-marp-skill](https://github.com/minorun365/minorun-marp-skill) | Marp workflow; Japanese; not applicable |
| [superpowers](https://github.com/obra/superpowers) | No slide/pptx skill in its tree |
| [awesome-claude-skills](https://github.com/ComposioHQ/awesome-claude-skills) | Points to the official `pptx` skill |
| [ppt-master](https://github.com/hugohe3/ppt-master) | Adjacent document-to-deck generator; not evaluated hands-on |

### Design and evaluation

| Source | What it supports |
|---|---|
| [PLOS Comput Biol, Naegle 2021](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009554) | 1 idea/slide, 1 min/slide, contrast, sans serif, backup screenshots, no animations |
| [Patterson, “How to Give a Bad Talk”](https://people.eecs.berkeley.edu/~pattrsn/talks/BadTalk.pdf) | Inverse checklist; practice is the most important commandment |
| [MIT CommKit](https://mitcommlab.mit.edu/eecs/commkit/slideshow/) | Title = takeaway; ghost-deck structure |
| [IEEE SA presentation guidelines](https://standards.ieee.org/wp-content/uploads/2024/01/2024-eipatd-presentation-guidelines.pdf) | 16:9, 36/28 pt, ≤6 points, 20–25 slides for 30 min, English |
| [WCAG 2.2 contrast](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html) | 4.5:1 normal, 3:1 large (18 pt / 14 pt bold) |
| [ACM SIGACCESS guide](https://www.sigaccess.org/welcome-to-sigaccess/resources/accessible-presentation-guide/) | High contrast, colorblind-safe, more than color, describe visuals, caption video |
| [Okabe–Ito Color Universal Design](https://jfly.uni-koeln.de/color/) | Colorblind-safe palette and redundant coding |
| [Wong 2011, Nature Methods](https://www.nature.com/articles/nmeth.1618) | Color-blindness prevalence and palette guidance |
| [Assertion–Evidence research](https://www.assertion-evidence.com/research-papers.html) | Sentence headline + visual evidence; comprehension/recall evidence |
| [Tufte, *The Visual Display of Quantitative Information*](https://openlibrary.org/works/OL2824012W) | Chartjunk, data-ink |
| [Wilson interval, Brown et al. 2001](https://projecteuclid.org/journals/statistical-science/volume-16/issue-2/Interval-Estimation-for-a-Binomial-Proportion/10.1214/ss/1009213286.full) | Wilson CI for small n |
| [Cawley & Talbot 2010](https://www.jmlr.org/papers/v11/cawley10a.html) | Selection bias/overfitting in model selection |
| [`eval-metrics-and-reproducibility.md`](eval-metrics-and-reproducibility.md) | Fitness, protocol, winner’s curse simulation, Wilson numbers, dev–test rule |
| [`docs/setup/embeddings.md`](../setup/embeddings.md) | BGE vs MiniLM measurements, corpus composition, partial PostgreSQL caveat |
| [`corpus/manifest.json`](../../corpus/manifest.json) | Passage counts and source pins |
| [`eval/generation-manifest.json`](../../eval/generation-manifest.json) | 885 generated questions, splits, model, `audit: null` |
| [`eval/questions.jsonl`](../../eval/questions.jsonl) | 150 human questions, 100/50 split |
| [`config/models.toml`](../../config/models.toml) | Model pins |
| [`docs/setup/hardware.md`](../setup/hardware.md) | Three-laptop fleet, iteration vs demo model, 4096 ctx |
| [`GLOSSARY.md`](../../GLOSSARY.md) | Genome, dev/test, iteration/demo model definitions |

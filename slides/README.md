# Defense deck

`defense.pptx` is generated, not hand-edited. It has 15 main slides and 3 backup
slides, 16:9, using the `paper` look from `.opencode/skills/deck-styles`.

## Build

```bash
uv run python slides/build_deck.py              # write defense.pptx
uv run python slides/build_deck.py --refresh    # also regenerate figures
uv run python slides/build_deck.py --look paper
```

The build prints the ghost deck (titles only) and warns when a slide exceeds
40 body words.

## Provenance

- `slides/data.py` loads the official GA run from
  `runs/ga/2026-12-08T04-30-46-958461Z/manifest.json` and fails if a number
  transcribed from `docs/setup/embeddings.md`,
  `docs/research/eval-metrics-and-reproducibility.md` or
  `docs/setup/hardware.md` no longer appears in that source.
- `slides/figures.py` regenerates the three charts and the fitness equation
  from committed data. The equation uses `latex` + `dvipng`; matplotlib
  mathtext is the fallback.
- `defense.pdf` and `renders/` are QA artifacts and are not committed.

## Demo fallback

If `slides/assets/demo/{question,retrieval,answer}.png` exist, slide 17 shows
them. Otherwise it shows the measured #24 M2 timing table and says the
screenshots are captured at rehearsal (#55), rather than inventing UI images.
An optional `slides/assets/demo/demo.mp4` is embedded when present.

## QA

```bash
uv run python "$HOME/.config/opencode/skills/pptx/scripts/slide_text.py" slides/defense.pptx
uv run python "$HOME/.config/opencode/skills/pptx/scripts/office/validate.py" slides/defense.pptx
```

Then export to PDF in PowerPoint, render with `pdftoppm -jpeg -r 150`, and
inspect every slide for overflow, overlap and margins.

The 15-minute plan sums to 13:25. The 10-minute cut is defined in
`docs/research/presentation-tooling.md`: use slides 1–6, 8, 10–15, compress
8+9 into one table, and give the demo 1:20.

# Defense deck

Open `defense.html` in a modern browser. There is no build step and no Python dependency.

## Presenting

- `→`, `PageDown` or `Space` advances; `←` or `PageUp` goes back.
- `Home` and `End` jump to the first and last slide.
- The bottom toolbar has previous, next and full-screen buttons.
- Deep links work, for example `defense.html#slide-13`.
- The deck requests Manrope from Google Fonts. Offline it falls back to Arial and the content still works.

## Files

- `defense.html` — the 19-slide presentation.
- `curve.png` — the learning curve used on slide 13.

## Interactive slides

- Slide 4: dense/BM25 fusion alpha slider.
- Slide 7: crossover and mutation stepper.
- Slide 9: seeded GA simulation, labelled as an illustration.
- Slide 11: generated-dev / human-dev result toggle.
- Slide 15: finalist table with per-genome details.

The result tables, finalist numbers and `curve.png` use the official 20-generation run (`2026-12-08T04-30-46-958461Z`). The GA simulation demonstrates the loop; it is not a rerun of the recorded experiment.

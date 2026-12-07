---
name: deck-styles
description: Choose and apply a non-slop academic look to the RAG+GA defense deck. Use when picking a visual style, when a slide feels generic or "AI-generated", or when adapting a reference deck into slides/.
---

# Deck styles

Three academic looks distilled from real talks and published guidance, plus the references
they came from. Pick **one**, keep it for the whole deck. Mixing looks is the fastest way to
look assembled rather than designed.

## Use this when

- Choosing how the deck should look before writing `slides/theme.py`.
- A slide feels "AI" and you need the exact tell, not a vague objection.
- Someone says "can we make it look like *that* talk".
- Reviewing someone else's slides before a rehearsal.

## Flow

1. Open two or three exemplars from `references/visual-library.md`. Judge them in the room
   you will present in, not on a laptop screen.
2. Take the closest look from `references/style-recipes.md` and use its tokens verbatim.
3. Map every slide to a treatment in the table below before writing any content.
4. Run the slop audit at the end. Every time.

## The three looks

| | **Paper talk** | **Systems lecture** | **Formal defense** |
|---|---|---|---|
| Reads as | a conference talk | a strong course lecture | a thesis defense |
| Type | Arial, navy accent | Arial, crimson + teal | Cambria or Times, navy |
| Density | very low, one exhibit | medium, diagrams and code | medium, text-forward |
| Charts | Okabe–Ito, one annotation | one accent vs gray baseline | muted, serif labels |
| Best for | a jury that rewards clarity | a technical jury and a live demo | a conservative department |
| Avoid if | the jury expects formality | the room is dark or the projector is weak | you need to show dense code |

`Print` is a fourth, grayscale variant of Paper talk: use it for handouts, and as the final
projector check on any of the other three.

## Rules that hold in every look

1. **The exhibit is the visual.** A diagram, table, equation or screenshot is enough. A stock
   icon that restates the title is worse than whitespace.
2. **The title states the claim,** in a sentence with a verb. "Results" is not a title.
3. **One idea per slide.** If the title needs "and", split the slide.
4. **Whitespace is a design element.** Do not fill the canvas because it is empty.
5. **No decoration.** No bars, stripes, underlines under titles, gradients, shadows, rounded
   cards, emoji, stock photos or clip art.
6. **Colour carries meaning or nothing.** If removing colour loses no information, the colour
   was decoration.
7. **Numbers carry provenance.** Every figure gets split, n and a source line. See
   `docs/research/eval-metrics-and-reproducibility.md` for what may be claimed.
8. **No animation.** The only motion in the talk is the live demo.
9. **Office-safe fonts only.** Arial, Calibri, Cambria, Times New Roman, Consolas, Courier New,
   Bookman Old Style, Century Schoolbook. `python-pptx` cannot embed fonts, so anything else is
   a gamble on the defense machine.
10. **The ghost deck reads.** Read only the titles, in order. They should make the argument
    without the bodies.

## Slide map

| Slide type | Treatment | Look that does it best |
|---|---|---|
| Title | title, subtitle, authors, date; no logo unless required; no rule | Formal defense, Paper talk |
| Motivation / problem | one claim + one diagram; no bullet wall | Paper talk |
| Pipeline / architecture | drawn boxes and arrows, labels only, model pins in a smaller line | Systems lecture |
| Genome / method table | native table, 4–6 rows, one highlighted row, no vertical rules | Systems lecture |
| Fitness equation | one equation, 28–32 pt visual size, definitions below in body text | Formal defense |
| Evaluation protocol | a split table, not a paragraph; show the caveat | Formal defense |
| Results chart | one chart, direct labels, one annotated number, source line | Paper talk |
| Ablation | two series at most; the baseline in gray | Systems lecture |
| Live demo | three things to watch, numbered; screenshots as backup | Systems lecture |
| Threats to validity | 4–5 row table; name the weakness before the jury does | Formal defense |
| Conclusion | three claims + one limitation; stays up during Q&A | any; no "Thank you" slide |
| Backup | full tables, screenshots, config; never in the main flow | any |

## Slop audit

Run this on the rendered slides, not the source.

- [ ] Delete one element from the slide. If nothing is lost, it was slop.
- [ ] Cover the body text. Does the title still tell the audience what to conclude?
- [ ] Cover the title. Does the body still support the same claim?
- [ ] Convert to grayscale. Is anything still distinguishable only by colour?
- [ ] Squint from 3 m. Can you read the title and see the one exhibit?
- [ ] Count the words. Over 40 in the body means cut, not shrink.
- [ ] Check the fonts on the presentation machine, not your laptop.
- [ ] Look for the tells: accent line under a title, coloured bar, icon per bullet,
      gradient, drop shadow, "Thank you" slide, three rounded cards with icons, a chart with
      a legend and gridlines and no annotation.

## Files

- `references/visual-library.md` — the references, what to take from each, what to ignore.
- `references/style-recipes.md` — exact tokens for each look: palette with contrast ratios,
  type scale, grid, chart and table rules.

## Provenance

Links checked 2026-12-08. The design rules are sourced in
`docs/research/presentation-tooling.md`; the empirical claims there (1 minute per slide, 36/28 pt,
4.5:1 contrast, assertion-evidence recall) carry their own links.

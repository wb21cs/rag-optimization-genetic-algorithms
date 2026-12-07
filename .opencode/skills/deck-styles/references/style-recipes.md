# Style recipes

Four looks. Tokens are exact: use these hex values and sizes, not "something like this".
Contrast ratios are measured against the stated background (WCAG 2.2 formula). Every text
colour here clears 4.5:1.

Rules that never change between looks: no decoration, one exhibit, sentence titles, ≤40 words,
no animation, Office-safe fonts only.

---

## A. Paper talk

The default. Closest to a well-made conference talk and to Metropolis's "minimise noise".

**Choose it when:** the room is unknown, the jury is mixed, or you want the results to be the
loudest thing on the slide.

| Token | Value | Contrast |
|---|---|---|
| Background | `#FFFFFF` | — |
| Ink (body) | `#111827` | 17.7:1 |
| Muted (captions, footer) | `#4B5563` | 7.6:1 |
| Accent (titles, key strokes) | `#1F4E79` | 8.7:1 |
| Highlight (one number, one cell) | `#B45309` | 5.0:1 |
| Hairline (table rules only) | `#D1D5DB` | 1.5:1 — never text |
| Section divider | bg `#111827`, text `#FFFFFF` | 17.7:1 |

- **Fonts:** Arial everywhere; Consolas for code.
- **Type:** title 32–36 pt bold; body 22–24 pt; caption 12–14 pt; footer 10 pt.
- **Grid:** 13.333 × 7.5 in; 0.75 in margins; title baseline 0.45 in; content top 1.55 in;
  footer 7.05 in; 0.3–0.5 in between blocks.
- **Charts:** Okabe–Ito eight-colour set; direct labels; one annotated finding; no legend when
  two series can be labelled in place.
- **Tables:** native table, header bold on `#EEF2F7`, no vertical rules, one cell highlighted
  with `#B45309` tint **and** bold.
- **Refuses:** any bar, rule, icon, gradient, shadow or progress bar.

---

## B. Systems lecture

Denser and more technical. For the method, the pipeline diagram and the demo.

**Choose it when:** the jury will ask about implementation detail, or the deck has code and
diagrams that need room.

| Token | Value | Contrast |
|---|---|---|
| Background | `#FFFFFF` | — |
| Ink | `#0F172A` | 17.9:1 |
| Muted | `#475569` | 7.6:1 |
| Accent (titles, "ours") | `#991B1B` | 8.3:1 |
| Second accent (annotations) | `#0F766E` | 5.5:1 |
| Baseline series in charts | `#6B7280` | 4.8:1 |
| Hairline | `#CBD5E1` | 1.6:1 — rules only |

- **Fonts:** Arial; Consolas for code.
- **Type:** title 30–34 pt bold; body 20–22 pt; code 13–15 pt; caption 12 pt.
- **Grid:** same canvas; content top 1.4 in; two-column split at 6.4 in is allowed
  (diagram + prose, code + explanation).
- **Charts:** the new thing in accent, the baseline in gray; annotate the delta on the chart.
- **Code:** 5–8 lines, one line highlighted with a `#FEF3C7` tint; never a full script.
- **Refuses:** the full-width coloured header band this style invites — that band is decoration.

---

## C. Formal defense

Serif and institutional. It reads as a thesis defense rather than a tech meetup.

**Choose it when:** the department is conservative, the rubric mentions "academic form", or the
jury is older than the tooling.

| Token | Value | Contrast |
|---|---|---|
| Background | `#FFFFFF` | — |
| Ink | `#1A1A1A` | 17.4:1 |
| Muted | `#525252` | 7.8:1 |
| Accent | `#1F3864` | 11.6:1 |
| Highlight | `#B45309` | 5.0:1 |
| Hairline | `#BFBFBF` | 1.9:1 — rules only |

- **Fonts:** Cambria (title and body); Times New Roman as the fallback if Cambria is missing;
  Consolas for code.
- **Type:** title 32–36 pt bold; body 22–24 pt; caption 12 pt. Serif needs the extra point.
- **Sections:** text-only divider slides, no coloured panel. Number them if the deck is long.
- **Charts:** muted series plus one accent; serif labels at 12 pt; the chart still gets an
  annotation.
- **Tables:** serif, bold header, horizontal rules only, one highlighted cell.
- **Refuses:** faux-parchment backgrounds, crests, watermarks, italic throughout.

---

## D. Print

Not a separate design: the grayscale proof of any of the others.

| Token | Value | Contrast |
|---|---|---|
| Ink | `#000000` | 21:1 |
| Secondary | `#525252` | 7.8:1 |
| Rule | `#767676` | 4.5:1 |
| Fill | `#D9D9D9` | — |

- **Charts:** line style + marker shape + direct label; no colour-only encoding.
- **Tables:** bold header, horizontal rules only, no tint.
- **Use it when:** the deck will be printed, the projector is weak, or as the final check.
  If the deck still works in grayscale, colour was never carrying the argument.

---

## Choosing between them

| Situation | Look |
|---|---|
| Unknown room, mixed jury | A |
| Technical jury, code and diagrams, live demo | B |
| Conservative department, printed rubric | C |
| Handout, bad projector, colour-blind safety belt | A or B, checked in D |

Do not run two content looks in one deck. Section dividers may be dark in A and B; everything
else stays on white.

## Switching look later

Keep the tokens in one module (`slides/theme.py` as a dict keyed by look name) so a change is
one line in the builder, not a week of manual edits. If the look changes after figures are
made, regenerate the figures — a stale figure palette is more visible than a stale title.

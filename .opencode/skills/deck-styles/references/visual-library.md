# Visual library

References behind `deck-styles`. Each entry says what to take and what to leave, because most
of these are good at one thing and dated or noisy at another.

**How to use a reference:** copy the grid, the type hierarchy and the restraint. Never copy a
decoration. Take one thing per reference and write down which one, or the deck becomes a
collage.

---

## Talk craft — how the thing is built

| Reference | What it is | Take | Ignore |
|---|---|---|---|
| [Simon Peyton Jones, *How to Give a Great Research Talk*](https://simon.peytonjones.org/great-research-talk/) · [slides PDF](https://simon.peytonjones.org/assets/pdfs/giving-a-talk.pdf) | The standard advice talk for CS researchers | A talk is not a paper read aloud: one idea, motivated, with examples. Structure the argument before the slides | His delivery is his own; do not copy mannerisms |
| [Patrick Winston, *How to Speak* (MIT OCW)](https://ocw.mit.edu/courses/res-tll-005-how-to-speak-january-iap-2018/) | MIT's famous lecture on lecturing | Rehearse out loud; repeat the key idea; never read slides; end deliberately | Blackboard-era specifics |
| [David Patterson, *How to Give a Bad Talk*](https://people.eecs.berkeley.edu/~pattrsn/talks/BadTalk.pdf) | The inverse checklist, from Berkeley | Read it the night before a rehearsal and tick off every sin you are about to commit | The 1980s slide examples |
| [Michael Alley, Assertion–Evidence](https://www.assertion-evidence.com/) · [model talks](https://www.assertion-evidence.com/research_models.html) | Research-backed alternative to topic-headline + bullets; real example decks you can open | Sentence titles and one visual per slide; the model talks show the density that actually works | The site's own template styling is plain — take the method, not the skin |
| [Naegle, *Ten simple rules for effective presentation slides*, PLOS Comput Biol 2021](https://doi.org/10.1371/journal.pcbi.1009554) | Peer-reviewed, citable slide rules | One idea per slide; roughly one minute per slide; high contrast; no animations | Nothing major; it is the most directly applicable source here |
| [Tufte, *The Cognitive Style of PowerPoint*](https://www.edwardtufte.com/notebook/powerpoint-does-rocket-science-and-better-techniques-for-technical-reports/) | The essay-length critique | Data-ink: remove anything that does not carry information; the medium's defaults push toward bullet lists and low resolution | The polemic; PowerPoint can be used well |

## Slide systems — what a look can be

| Reference | What it is | Take | Ignore |
|---|---|---|---|
| [Metropolis Beamer theme](https://github.com/matze/mtheme) | A minimal academic theme, widely used in CS | Its stated principle: *minimise noise and maximise space for content*; the only flourish is an optional progress bar | The progress bar itself — it is decoration on a 15-minute talk |
| [Overleaf beamer gallery](https://www.overleaf.com/latex/templates/tagged/beamer) | Dozens of academic templates side by side | Browse to calibrate what "academic" looks like across fields, then strip the gimmicks | Anything with a sidebar, a logo band, a gradient or a coloured header bar |
| [CMU 15-445/645 lecture slides](https://15445.courses.cs.cmu.edu/fall2024/schedule.html) | Real systems-course decks, lecture by lecture | The treatment of diagrams, code and tables on white, with a stable title position | The density: these are reference decks, not a defense pace |
| [IEEE author presentation guidelines](https://standards.ieee.org/wp-content/uploads/2024/01/2024-eipatd-presentation-guidelines.pdf) | Conference-room requirements | 16:9, titles ≥36 pt, body ≥28 pt in a large room, ≤6 main points | Its slide count for 30 minutes; ours is 10–15 |
| [WCAG 2.2, contrast minimum](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html) | Accessibility standard | 4.5:1 for body text, 3:1 for large text; check with a meter, not by eye | Nothing |

## Figures and colour — the part that reads as "expert"

| Reference | What it is | Take | Ignore |
|---|---|---|---|
| [Okabe–Ito, Color Universal Design](https://jfly.uni-koeln.de/color/) | Colour-blind-safe categorical palette | The eight-colour set; pair colour with a second encoding (line style, direct labels) | Nothing |
| [ColorBrewer](https://colorbrewer2.org/) | Palettes by data type and colour-blind safety | Sequential vs categorical choices; copy the hex values | Nothing, but do not theme the site's whole palette onto the deck |
| [Rougier et al., *Ten Simple Rules for Better Figures*, PLOS Comput Biol 2014](https://doi.org/10.1371/journal.pcbi.1003833) | Peer-reviewed figure rules | Remove chartjunk, label directly, annotate the finding, size for the medium | Nothing |
| [Nature formatting guide](https://www.nature.com/nature/for-authors/formatting-guide) | Journal figure specifications | Line weights, font sizes and resolution that survive reproduction; a good standard for 300 DPI PNGs | Journal-specific column widths |
| [Distill](https://distill.pub/) | Scientific articles with exemplary annotated figures | How to annotate a figure so it argues, not just displays | Web interactivity; a slide is static |

## Archives — where to find decks to imitate

| Reference | What it is | Take | Ignore |
|---|---|---|---|
| [SlidesLive](https://slideslive.com/neurips) | Recorded conference talks with slides | Watch two keynotes at 1.5× for structure and pacing, not for visuals | Slide styles of individual authors; many are bad |
| Course archives (CMU, MIT OCW, Berkeley) | Full lecture decks, free | Consistency across a whole deck — the thing a defense is judged on | Density and inside jokes |

---

## The three references that matter most for this deck

If the team reads nothing else:

1. **Assertion–Evidence** for the title and the exhibit.
2. **Metropolis** for the restraint.
3. **Okabe–Ito + Ten Simple Rules for Better Figures** for the one results chart.

Everything else is supporting evidence.

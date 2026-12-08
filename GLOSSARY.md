# Glossary

Domain terms for the RAG optimization project. Definitions only; implementation
details belong in code or ADRs. @wb21cs arbitrates wording.

## Genome

The subset of a pipeline config that the genetic algorithm varies, represented
so it can be mutated and crossed over. The first run varies retrieval choices
only; prompt construction and decoding settings are fixed for this effort.

## Pipeline config

The complete set of choices that define one RAG pipeline: chunking, retrieval,
prompt construction and decoding settings.

## Prompt template

The fixed system and user text used to render retrieved passages into a
generation prompt. Versioned and hashed; not a genome gene.

## Corpus

A versioned collection of source documents from one project, such as the Python
or Docker documentation.

## Section

A heading-delimited part of one corpus document, identified by
`<corpus>/<path>#<heading-slug>`. Gold labels name a section, never a passage ID.

## Passage

The unit of text that is indexed and retrieved. A passage belongs to exactly one
corpus and one section, has a stable identifier, and carries the character range
that locates it in the normalized document.

## Gold label

The pair of section ID and support span that marks where a question's answer
lives. It is chunking-independent.

## Support span

The `[start, end)` character range in the normalized document that holds the
shortest phrase answering a question. A retrieved passage is relevant when it is
in the gold section and its range overlaps this span.

## Index

A retrieval structure built from a corpus's passages, mapping a query to ranked
passages.

## Candidate depth

The number of top passages each retriever contributes before fusion. It bounds
the candidate pool; it is not the number of passages sent to the language
model.

## Fusion weight (`alpha`)

The dense retriever's weight when the dense and lexical rankings are combined.
`alpha = 1` is dense only, `alpha = 0` is lexical only, and values between mix
the two rankings.

## Genome cache

A stored evaluation result for a genome that has already been scored, reused
instead of scoring the same genome again.

## Run record

The durable record of one evaluation run: a manifest describing the run and the
per-genome results produced during it.

## Dev split

The questions tagged `split: dev` in the human or generated evaluation set. The
screening split is generated dev; the selection split is human dev.

## Screening split

The generated dev questions the genetic algorithm sees. Fitness is computed here
during the search.

## Selection split

The human dev questions used to re-score the top finalists. Never used inside the
genetic algorithm loop.

## Test split

The questions tagged `split: test` in the human or generated evaluation set. The
human test split is scored once on the winner.

## Generated test split

The generated test questions scored once on the winner to measure the
generated-vs-human gap. Never used for selection.

## Finalist

A genome that passed the screening guard and is re-scored on the selection split,
competing for the single winner.

## Iteration model

The small language model used for every genetic-algorithm iteration on every
machine, so that scores are comparable across the fleet.

## Demo model

The larger language model used for the final demonstration. Its numbers are not
used for genetic-algorithm iteration.

## Digest

The content hash Ollama reports for a pulled model. It identifies the exact model
blob, unlike a mutable tag.

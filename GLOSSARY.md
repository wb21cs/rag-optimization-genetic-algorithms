# Glossary

Domain terms for the RAG optimization project. Definitions only; implementation
details belong in code or ADRs. @wb21cs arbitrates wording.

## Genome

The subset of a pipeline config that the genetic algorithm varies — chunking and
retrieval choices — represented so it can be mutated and crossed over. Prompt
construction and decoding settings are fixed for this effort.

## Pipeline config

The complete set of choices that define one RAG pipeline: chunking, retrieval,
prompt construction and decoding settings.

## Prompt template

The fixed system and user text used to render retrieved passages into a
generation prompt. Versioned and hashed; not a genome gene.

## Corpus

A versioned collection of source documents from one project, such as the Python
or Docker documentation.

## Passage

The unit of text that is indexed and retrieved. A passage belongs to exactly one
corpus and has a stable identifier.

## Index

A retrieval structure built from a corpus's passages, mapping a query to ranked
passages.

## Run record

The durable record of one evaluation run: a manifest describing the run and the
per-genome results produced during it.

## Dev split

The labelled questions the genetic algorithm is allowed to see. Fitness is
computed on this split.

## Test split

The held-out labelled questions used once, after selection, to report the final
genome's score.

## Iteration model

The small language model used for every genetic-algorithm iteration on every
machine, so that scores are comparable across the fleet.

## Demo model

The larger language model used for the final demonstration. Its numbers are not
used for genetic-algorithm iteration.

## Digest

The content hash Ollama reports for a pulled model. It identifies the exact model
blob, unlike a mutable tag.

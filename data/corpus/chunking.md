# Chunking

Long documents are split into smaller passages — chunks — before they are
embedded and indexed. Chunking matters because both retrieval quality and the
context you can fit into a language model depend on the size of the unit you
store. Chunks that are too large dilute the embedding with several topics; chunks
that are too small lose the surrounding context needed to make sense of a
sentence.

A common strategy is a sliding window of a fixed number of tokens with some
overlap between consecutive windows. The overlap prevents a relevant sentence
from being cut in half at a chunk boundary and lost. This project uses a
word-approximate window of 180 tokens with 40 tokens of overlap.

More elaborate schemes split on structure — markdown headings, sentences, or
semantic boundaries — but a windowed splitter with overlap is a strong,
dependency-free baseline that is hard to beat for short notes.

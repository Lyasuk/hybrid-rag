# Reciprocal Rank Fusion

Reciprocal Rank Fusion (RRF) is a simple, robust way to merge several ranked
result lists into one. For each list, a document at rank `r` (counting from
zero) contributes `1 / (k + r + 1)` to its combined score; the documents are
then re-sorted by the summed score. The constant `k`, commonly set to 60, damps
the influence of low ranks so that no single list can dominate.

The key property is that RRF only looks at the *position* of a document in each
list, never the raw scores. This sidesteps the awkward problem of calibrating a
cosine similarity against a BM25 score, which live on completely different
scales. No tuning, no normalisation, no learned weights are required.

That robustness is why RRF is the default fusion step in this hybrid retriever:
it blends the pgvector dense ranking and the BM25 lexical ranking into a single
ordering that is usually better than either input alone.

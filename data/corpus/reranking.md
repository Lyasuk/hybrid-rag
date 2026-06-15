# Cross-encoder reranking

First-stage retrieval (dense, lexical, or fused) is optimised for recall: pull a
few dozen plausible candidates cheaply. A reranker then maximises precision at
the very top by re-scoring each candidate against the query.

The crucial difference is architectural. A bi-encoder embeds the query and the
document *separately*, so their representations never interact — that is what
makes it fast and cacheable. A cross-encoder instead feeds the query and the
document through the model *together*, letting every query token attend to every
document token. That joint attention is far more accurate at judging relevance,
but it cannot be precomputed, so you only ever run it on a short candidate list.

A typical pipeline retrieves the top 20–100 with hybrid search, then reranks
down to the top 3–5 with a cross-encoder such as a MiniLM MS-MARCO model. This
project wires that in as an optional stage behind the `RERANK` flag.

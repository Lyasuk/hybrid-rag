# Retrieval-augmented generation

Retrieval-augmented generation (RAG) grounds a language model in an external
corpus instead of relying only on its parametric memory. At query time the
system retrieves relevant passages, places them in the prompt as context, and
asks the model to answer using that context. This reduces hallucination, lets
the model cite its sources, and makes knowledge updatable without retraining —
you just re-index.

A RAG system is only as good as its retriever: if the relevant passage is never
fetched, no amount of prompting will recover the answer. That is why retrieval
quality, chunking and fusion get so much attention. Grounding is enforced at the
prompt level by instructing the model to answer strictly from the supplied
context and to say so when the context is insufficient.

Good RAG also returns citations pointing back to the source chunks, so a human
can verify every claim against the original document.

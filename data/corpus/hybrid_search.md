# Hybrid search

Hybrid search runs two retrievers over the same corpus and combines their
results: a dense retriever based on embeddings and a lexical retriever such as
BM25. The motivation is that the two methods have complementary blind spots.
Dense retrieval understands meaning but can miss exact rare terms; lexical
retrieval nails exact terms but is deaf to paraphrase. Together they recover
relevant passages that either one alone would drop.

The pipeline in this project is: embed the query and pull the top candidates
from pgvector by cosine distance; independently score the same query with BM25;
fuse the two ranked lists with Reciprocal Rank Fusion; optionally re-score the
survivors with a cross-encoder reranker for extra precision at the top.

Empirically, fusing the two rankings raises recall and answer groundedness over
a dense-only baseline, which is why hybrid retrieval has become the default
architecture for serious retrieval-augmented generation systems.

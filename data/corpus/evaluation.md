# Evaluating retrieval

You cannot improve what you do not measure, so retrieval is evaluated offline
against a set of queries with known relevant documents (qrels). Three metrics
recur:

- **Recall@k** — the fraction of queries whose relevant document appears in the
  top *k* results. It answers "did we fetch it at all?"
- **MRR** (Mean Reciprocal Rank) — the average of `1/rank` of the first relevant
  result. It rewards putting the right answer near the top, not just somewhere.
- **nDCG** — a graded measure that discounts relevance by position, used when
  documents have multiple relevance levels.

Recall@k can saturate on a small corpus, so MRR is the more sensitive signal
when comparing methods that all "find" the answer but order it differently. The
honest way to claim a retriever is better is to show the numbers move on a held
-out query set, which is exactly what the `eval` harness in this repo does.

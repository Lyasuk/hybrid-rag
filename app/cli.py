"""Command-line interface: index / search / ask.

    python -m app.cli index
    python -m app.cli search "what is reciprocal rank fusion?"
    python -m app.cli ask    "how does hybrid search beat dense-only?"
"""
from __future__ import annotations

import argparse
import json

from .index import build_index
from .llm import answer as llm_answer
from .retrieval import hybrid_search


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid RAG (pgvector + BM25 + RRF)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index", help="(re)build the index from the corpus")

    p_search = sub.add_parser("search", help="hybrid retrieve")
    p_search.add_argument("query")
    p_search.add_argument("-k", "--top-k", type=int, default=None)

    p_ask = sub.add_parser("ask", help="retrieve + LLM answer with citations")
    p_ask.add_argument("query")
    p_ask.add_argument("-k", "--top-k", type=int, default=None)

    args = parser.parse_args()

    if args.cmd == "index":
        print(json.dumps(build_index(), indent=2))
    elif args.cmd == "search":
        for r in hybrid_search(args.query, top_k=args.top_k):
            head = r["content"][:140].replace("\n", " ")
            print(
                f"[{r['doc_id']}#{r['chunk_no']}] "
                f"(dense={r['dense_rank']}, bm25={r['bm25_rank']})  {head}…"
            )
    elif args.cmd == "ask":
        res = hybrid_search(args.query, top_k=args.top_k)
        print(json.dumps(llm_answer(args.query, res), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

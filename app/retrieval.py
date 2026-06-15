"""Hybrid retrieval: dense (pgvector) + lexical (BM25), fused with RRF.

Dense recall and lexical recall fail in different ways — dense catches
paraphrase/synonymy, BM25 catches exact terms, rare tokens and IDs. Reciprocal
Rank Fusion combines the two ranked lists without needing the scores to be on
the same scale, which is why it is the workhorse of production hybrid search.
"""
from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

from rank_bm25 import BM25Okapi

from .config import settings
from .db import connect
from .embeddings import embed_query

_TOKEN = re.compile(r"[a-z0-9]+")


def _tok(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


# ---------------------------------------------------------------- dense (pgvector)
def to_vector_literal(vec: list[float]) -> str:
    """Render a float list as a pgvector text literal: ``[0.1,0.2,...]``."""
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def dense_search(query: str, k: int) -> list[int]:
    """Return chunk ids ranked by cosine similarity, best first."""
    qv = embed_query(query)
    conn = connect()
    rows = conn.execute(
        "SELECT id FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s",
        (to_vector_literal(qv), k),
    ).fetchall()
    return [r[0] for r in rows]


# ------------------------------------------------------------------ lexical (BM25)
@lru_cache(maxsize=1)
def _bm25_index():
    """Build an in-memory BM25 index over all chunks (rebuilt on re-index)."""
    conn = connect()
    rows = conn.execute("SELECT id, content FROM chunks ORDER BY id").fetchall()
    ids = [r[0] for r in rows]
    corpus = [_tok(r[1]) for r in rows]
    return ids, BM25Okapi(corpus) if corpus else None


def reset_bm25_cache() -> None:
    _bm25_index.cache_clear()


def bm25_search(query: str, k: int) -> list[int]:
    ids, bm25 = _bm25_index()
    if bm25 is None:
        return []
    scores = bm25.get_scores(_tok(query))
    order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)[:k]
    return [ids[i] for i in order]


# ------------------------------------------------------------------------- fusion
def rrf_fuse(rankings: list[list[int]], k: int = 60, top: int = 5) -> list[int]:
    """Reciprocal Rank Fusion. `k` damps the contribution of low ranks."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] += 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda d: scores[d], reverse=True)[:top]


# -------------------------------------------------------------------- public API
def hybrid_search(
    query: str,
    top_k: int | None = None,
    candidate_k: int | None = None,
) -> list[dict]:
    top_k = top_k or settings.top_k
    candidate_k = candidate_k or settings.candidate_k

    dense_ids = dense_search(query, candidate_k)
    bm25_ids = bm25_search(query, candidate_k)
    fused = rrf_fuse([dense_ids, bm25_ids], k=settings.rrf_k, top=top_k)

    if not fused:
        return []

    conn = connect()
    rows = conn.execute(
        "SELECT id, doc_id, chunk_no, content FROM chunks WHERE id = ANY(%s)",
        (fused,),
    ).fetchall()
    by_id = {r[0]: r for r in rows}

    dense_rank = {d: i for i, d in enumerate(dense_ids)}
    bm25_rank = {d: i for i, d in enumerate(bm25_ids)}

    results = []
    for doc_id in fused:  # preserve fused order
        row = by_id.get(doc_id)
        if row is None:
            continue
        results.append(
            {
                "id": row[0],
                "doc_id": row[1],
                "chunk_no": row[2],
                "content": row[3],
                "dense_rank": dense_rank.get(doc_id),
                "bm25_rank": bm25_rank.get(doc_id),
            }
        )

    if settings.rerank:
        from .rerank import rerank

        results = rerank(query, results)
    return results

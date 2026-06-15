"""Optional cross-encoder reranking (off by default).

RRF gives a strong first-stage ordering; a cross-encoder then re-scores each
(query, chunk) pair jointly for precision at the very top. It is a second model
download, so it stays opt-in via `RERANK=true`. Uses fastembed's ONNX
cross-encoder — still no torch.
"""
from __future__ import annotations

from functools import lru_cache

from .config import settings


@lru_cache(maxsize=1)
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=settings.rerank_model)


def rerank(query: str, results: list[dict]) -> list[dict]:
    if not results:
        return results
    scores = list(_reranker().rerank(query, [r["content"] for r in results]))
    for r, s in zip(results, scores):
        r["rerank_score"] = float(s)
    return sorted(results, key=lambda r: r["rerank_score"], reverse=True)

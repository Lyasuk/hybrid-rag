"""Local dense embeddings via fastembed (ONNX runtime).

fastembed is deliberately chosen over sentence-transformers: it runs the
BGE-small model through ONNX on CPU with no torch dependency, which keeps the
Docker image small and cold-start fast. No API key, no GPU, runs anywhere.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Iterable

from fastembed import TextEmbedding

from .config import settings


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    # Downloaded once on first use and cached on disk.
    return TextEmbedding(model_name=settings.embed_model)


def embed_texts(texts: Iterable[str]) -> list[list[float]]:
    """Embed passages for indexing."""
    return [vec.tolist() for vec in _model().embed(list(texts))]


def embed_query(text: str) -> list[float]:
    """Embed a query.

    BGE-family models are trained with an asymmetric query instruction prefix;
    fastembed's ``query_embed`` applies it, which materially improves retrieval
    versus encoding the query like a passage.
    """
    return next(iter(_model().query_embed([text]))).tolist()

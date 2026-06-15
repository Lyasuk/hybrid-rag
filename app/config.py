"""Central configuration, driven entirely by environment variables.

Every knob has a sensible default so the project runs out of the box with
`docker compose up`. Nothing here requires an API key — only the optional
LLM answer step (`/ask`) does.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _bool(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # storage
    database_url: str = os.environ.get(
        "DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag"
    )
    # embeddings (local, ONNX via fastembed — no torch, no API key)
    embed_model: str = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    embed_dim: int = _int("EMBED_DIM", 384)

    # corpus + chunking
    corpus_dir: str = os.environ.get("CORPUS_DIR", "data/corpus")
    chunk_tokens: int = _int("CHUNK_TOKENS", 180)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 40)

    # retrieval
    top_k: int = _int("TOP_K", 5)
    candidate_k: int = _int("CANDIDATE_K", 20)
    rrf_k: int = _int("RRF_K", 60)

    # optional cross-encoder reranking (off by default — second model download)
    rerank: bool = _bool("RERANK", False)
    rerank_model: str = os.environ.get("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")

    # optional LLM answer synthesis for /ask
    llm_provider: str = os.environ.get("LLM_PROVIDER", "none")  # anthropic | openai | none
    llm_model: str = os.environ.get("LLM_MODEL", "claude-3-5-haiku-latest")
    anthropic_api_key: str = os.environ.get("ANTHROPIC_API_KEY", "")
    openai_api_key: str = os.environ.get("OPENAI_API_KEY", "")
    openai_base_url: str = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")


settings = Settings()

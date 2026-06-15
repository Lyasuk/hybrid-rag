"""FastAPI surface: /health, /index, /search, /ask."""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from .config import settings
from .index import build_index
from .llm import answer as llm_answer
from .retrieval import hybrid_search

app = FastAPI(title="Hybrid RAG", version="0.1.0")


class Query(BaseModel):
    query: str
    top_k: int | None = None


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "embed_model": settings.embed_model,
        "rerank": settings.rerank,
        "llm_provider": settings.llm_provider,
    }


@app.post("/index")
def index() -> dict:
    return build_index()


@app.post("/search")
def search(q: Query) -> dict:
    return {"query": q.query, "results": hybrid_search(q.query, top_k=q.top_k)}


@app.post("/ask")
def ask(q: Query) -> dict:
    results = hybrid_search(q.query, top_k=q.top_k)
    return {"query": q.query, **llm_answer(q.query, results)}

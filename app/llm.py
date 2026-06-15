"""Optional grounded answer synthesis for /ask.

Provider-agnostic via raw HTTP (httpx) — no heavy vendor SDK. Retrieval works
with zero keys; only this answer step needs one. If no key is configured the
endpoint degrades gracefully and returns the retrieved context, so a reviewer
can run everything except the final LLM call with no setup at all.
"""
from __future__ import annotations

import httpx

from .config import settings

SYSTEM = (
    "You are a retrieval-augmented assistant. Answer the question using ONLY the "
    "provided context. Cite the sources you use inline as [doc_id]. If the context "
    "does not contain the answer, say so plainly instead of guessing."
)


def _format_context(results: list[dict]) -> str:
    return "\n\n".join(
        f"[{r['doc_id']}#{r['chunk_no']}] {r['content']}" for r in results
    )


def _has_key() -> bool:
    p = settings.llm_provider.lower()
    if p == "anthropic":
        return bool(settings.anthropic_api_key)
    if p == "openai":
        return bool(settings.openai_api_key)
    return False


def answer(query: str, results: list[dict]) -> dict:
    citations = [{"doc_id": r["doc_id"], "chunk_no": r["chunk_no"]} for r in results]

    if not _has_key():
        return {
            "answer": None,
            "note": (
                "No LLM key configured (set LLM_PROVIDER + the matching API key). "
                "Returning retrieved context only."
            ),
            "citations": citations,
            "context": results,
        }

    prompt = f"Context:\n{_format_context(results)}\n\nQuestion: {query}"
    provider = settings.llm_provider.lower()
    text = _anthropic(prompt) if provider == "anthropic" else _openai(prompt)
    return {"answer": text, "citations": citations}


def _anthropic(prompt: str) -> str:
    r = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": settings.llm_model,
            "max_tokens": 1024,
            "system": SYSTEM,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=60,
    )
    r.raise_for_status()
    return "".join(b["text"] for b in r.json()["content"] if b.get("type") == "text")


def _openai(prompt: str) -> str:
    r = httpx.post(
        f"{settings.openai_base_url}/chat/completions",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={
            "model": settings.llm_model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

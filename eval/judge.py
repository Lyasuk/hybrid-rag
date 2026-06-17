"""LLM-as-judge for RAG answer quality: faithfulness + relevance.

Deliberately judged by a DIFFERENT model from the one that wrote the answer
(cross-model judging avoids a model grading its own work). Provider/model come
from JUDGE_PROVIDER / JUDGE_MODEL (default: Groq Llama-3.3-70B, free + reliable
JSON). The judge itself is validated against a small human-labelled set — see
`eval/judge_calibration.yaml` and the agreement number `eval_generation` prints.
"""
from __future__ import annotations

import json
import os
import re

import httpx

_PROMPT = """You are a strict retrieval-augmented-generation evaluator.
Given a QUESTION, the retrieved CONTEXT, and an ANSWER, judge:
- faithful: 1 if every factual claim in the ANSWER is supported by the CONTEXT,
  OR the ANSWER correctly states that the context does not contain the answer; else 0.
- relevant: 1 if the ANSWER addresses the QUESTION; else 0.
Reply with ONLY a JSON object: {{"faithful": 0 or 1, "relevant": 0 or 1, "reason": "<short>"}}

QUESTION: {q}

CONTEXT:
{ctx}

ANSWER: {a}"""


def _parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"faithful": None, "relevant": None, "reason": "unparseable"}
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return {"faithful": None, "relevant": None, "reason": "bad json"}


def _call_once(prompt: str) -> str:
    provider = os.environ.get("JUDGE_PROVIDER", "groq").lower()
    if provider == "anthropic":
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""),
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": os.environ.get("JUDGE_MODEL", "claude-haiku-4-5-20251001"),
                "max_tokens": 300,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60,
        )
        r.raise_for_status()
        return "".join(b["text"] for b in r.json()["content"] if b.get("type") == "text")

    base = "https://api.groq.com/openai/v1" if provider == "groq" else os.environ.get(
        "OPENAI_BASE_URL", "https://api.openai.com/v1"
    )
    key = os.environ.get("GROQ_API_KEY" if provider == "groq" else "OPENAI_API_KEY", "")
    r = httpx.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": os.environ.get("JUDGE_MODEL", "llama-3.3-70b-versatile"),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 500,
            "response_format": {"type": "json_object"},  # force clean JSON, suppress reasoning preamble
        },
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def _call(prompt: str) -> str:
    """Call the judge with backoff on rate limits (free tiers throttle aggressively)."""
    import time

    for attempt in range(5):
        try:
            return _call_once(prompt)
        except httpx.HTTPStatusError as e:
            if e.response is not None and e.response.status_code == 429 and attempt < 4:
                time.sleep(4 * (attempt + 1))
                continue
            raise
    raise RuntimeError("unreachable")


def judge(question: str, context: str, answer: str) -> dict:
    """Return {faithful: 0/1, relevant: 0/1, reason}."""
    return _parse(_call(_PROMPT.format(q=question, ctx=context[:4000], a=answer)))

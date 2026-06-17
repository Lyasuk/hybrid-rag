"""Generation-quality eval for the /ask path: faithfulness, answer relevance, and
inline-citation validity — judged by a cross-model LLM-as-judge whose own
reliability is reported as judge-vs-human agreement on a labelled set.

Run after `python -m app.cli index`, with an answer key (LLM_PROVIDER +
ANTHROPIC_API_KEY) and a judge key (GROQ_API_KEY):

    python -m eval.eval_generation
"""
from __future__ import annotations

import os
import pathlib
import re

import yaml

from app.llm import answer as generate_answer
from app.retrieval import hybrid_search
from eval.judge import judge

GEN = pathlib.Path(__file__).with_name("gen_questions.yaml")
CAL = pathlib.Path(__file__).with_name("judge_calibration.yaml")
_CITE = re.compile(r"\[([a-z0-9_]+)(?:#\d+)?\]")


def _ctx(results: list[dict]) -> str:
    return "\n\n".join(f"[{r['doc_id']}#{r['chunk_no']}] {r['content']}" for r in results)


def run_generation() -> None:
    items = yaml.safe_load(GEN.read_text(encoding="utf-8"))
    agg = {"faithful": 0, "relevant": 0, "cite_ok": 0, "n": 0}
    answerable = {"faithful": 0, "n": 0}
    refused = {"faithful": 0, "n": 0}

    for it in items:
        q = it["query"]
        results = hybrid_search(q)
        out = generate_answer(q, results)
        ans = out.get("answer") or "(no answer — retrieval only)"
        v = judge(q, _ctx(results), ans)
        f, r = int(bool(v.get("faithful"))), int(bool(v.get("relevant")))
        retrieved = {x["doc_id"] for x in results}
        cited = set(_CITE.findall(ans))
        cite_ok = int(not cited or cited <= retrieved)
        agg["faithful"] += f
        agg["relevant"] += r
        agg["cite_ok"] += cite_ok
        agg["n"] += 1
        (answerable if it.get("answerable", True) else refused)["faithful"] += f
        (answerable if it.get("answerable", True) else refused)["n"] += 1
        print(f"faith={f} rel={r} cite={cite_ok}  {q[:50]}")

    n = agg["n"] or 1
    judge_model = os.environ.get("JUDGE_MODEL", "llama-3.3-70b-versatile")
    print(f"\nGENERATION  (n={agg['n']}, answers by Claude Haiku, judged by {judge_model})")
    print(f"  faithfulness        {agg['faithful'] / n:.2f}")
    print(f"  answer relevance    {agg['relevant'] / n:.2f}")
    print(f"  citation validity   {agg['cite_ok'] / n:.2f}")
    if answerable["n"]:
        print(f"  faithful | answerable     {answerable['faithful'] / answerable['n']:.2f}  (n={answerable['n']})")
    if refused["n"]:
        print(f"  faithful | unanswerable   {refused['faithful'] / refused['n']:.2f}  "
              f"(n={refused['n']} — credit = correctly refused, no hallucination)")


def run_calibration() -> None:
    items = yaml.safe_load(CAL.read_text(encoding="utf-8"))
    agree = n = 0
    for it in items:
        v = judge(it["query"], it["context"], it["answer"])
        if v.get("faithful") is None:
            continue
        agree += int(int(bool(v["faithful"])) == it["human_faithful"])
        n += 1
    if n:
        print(f"\nJUDGE CALIBRATION  (n={n}): judge-vs-human faithfulness agreement = {agree / n:.2f}")


if __name__ == "__main__":
    run_generation()
    run_calibration()

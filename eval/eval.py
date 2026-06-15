"""Compare dense-only vs BM25-only vs hybrid (RRF) on a tiny labelled set.

Reports Recall@k and MRR for each method so the benefit of fusion is measurable,
not just asserted. Run after `python -m app.cli index`:

    python -m eval.eval
"""
from __future__ import annotations

import pathlib

import yaml

from app.config import settings
from app.db import connect
from app.retrieval import bm25_search, dense_search, rrf_fuse

QRELS = pathlib.Path(__file__).with_name("qrels.yaml")

RECALL_K = 3   # recall@3 — strict enough to differentiate on a small corpus
RANK_DEPTH = 10  # depth over which MRR is computed


def _id_to_doc() -> dict[int, str]:
    rows = connect().execute("SELECT id, doc_id FROM chunks").fetchall()
    return {r[0]: r[1] for r in rows}


def _docs_in_order(ids: list[int], id2doc: dict[int, str], k: int) -> list[str]:
    out: list[str] = []
    for i in ids:
        d = id2doc.get(i)
        if d and d not in out:
            out.append(d)
        if len(out) >= k:
            break
    return out


def _rr(ranked_docs: list[str], relevant: str) -> float:
    for rank, doc in enumerate(ranked_docs, start=1):
        if doc == relevant:
            return 1.0 / rank
    return 0.0


METHODS = ("dense", "bm25", "hybrid")


def _blank():
    return {m: {"hits": 0, "rr": 0.0, "n": 0} for m in METHODS}


def _print_table(title: str, agg: dict) -> None:
    print(f"\n{title}")
    print(f"{'method':<8} {'recall@%d' % RECALL_K:>9} {'MRR':>7}")
    print("-" * 26)
    for m in METHODS:
        n = agg[m]["n"] or 1
        print(f"{m:<8} {agg[m]['hits'] / n:>9.3f} {agg[m]['rr'] / n:>7.3f}")


def main() -> None:
    qrels = yaml.safe_load(QRELS.read_text(encoding="utf-8"))
    id2doc = _id_to_doc()
    cand = settings.candidate_k

    overall = _blank()
    by_kind: dict[str, dict] = {}

    for item in qrels:
        q, rel, kind = item["query"], item["relevant"], item.get("kind", "all")
        by_kind.setdefault(kind, _blank())

        ranked = {
            "dense": _docs_in_order(dense_search(q, cand), id2doc, RANK_DEPTH),
            "bm25": _docs_in_order(bm25_search(q, cand), id2doc, RANK_DEPTH),
        }
        fused = rrf_fuse([dense_search(q, cand), bm25_search(q, cand)],
                         k=settings.rrf_k, top=cand)
        ranked["hybrid"] = _docs_in_order(fused, id2doc, RANK_DEPTH)

        for m, docs in ranked.items():
            for bucket in (overall[m], by_kind[kind][m]):
                bucket["hits"] += int(rel in docs[:RECALL_K])
                bucket["rr"] += _rr(docs, rel)
                bucket["n"] += 1

    _print_table(f"OVERALL  ({len(qrels)} queries, Recall@{RECALL_K} / MRR)", overall)
    for kind, agg in by_kind.items():
        _print_table(f"kind = {kind}  ({agg['dense']['n']} queries)", agg)
    print()


if __name__ == "__main__":
    main()

# Hybrid RAG — pgvector dense + BM25 lexical, fused with RRF

A small, honest, **runnable** retrieval-augmented-generation service that does
hybrid search the way production systems actually do it: a dense vector
retriever (**pgvector** + local embeddings) and a lexical retriever (**BM25**)
run in parallel, their rankings are merged with **Reciprocal Rank Fusion**, an
optional cross-encoder reranks the top, and an LLM writes a grounded answer with
inline citations.

No GPU, no hosted vector DB, no API key required for retrieval. `docker compose
up` and it works.

```
          ┌── dense: pgvector HNSW (cosine) ──┐
query ──►─┤                                    ├─► RRF fusion ─► [rerank] ─► LLM answer (cited)
          └── lexical: BM25 (rank-bm25) ──────┘
```

## Why hybrid

Dense and lexical retrieval fail in *opposite* ways. Embeddings understand
paraphrase and synonymy but blur exact rare tokens; BM25 nails identifiers,
error codes and proper nouns but is deaf to paraphrase. Fusing the two recovers
documents that either alone would miss. RRF does the fusing using only rank
*positions*, so it never has to reconcile a cosine score with a BM25 score —
they live on different scales. See [`eval/`](eval/) for the measured lift.

## Quickstart

### Docker (one command)

```bash
docker compose up --build         # starts pgvector + API, builds the index
curl -s localhost:8000/health
curl -s localhost:8000/search -H 'content-type: application/json' \
     -d '{"query":"how do I run the model without a GPU"}' | jq
```

### Local (no Docker)

Needs a Postgres with the `vector` extension reachable at `DATABASE_URL`.

```bash
pip install -r requirements.txt
python -m app.cli index
python -m app.cli search "what do the k1 and b parameters control"
make test            # unit tests (pure logic, no DB)
make eval            # dense vs bm25 vs hybrid: Recall@k / MRR
```

To get a synthesised answer with citations, point `/ask` at an LLM:

```bash
export LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=sk-ant-...
python -m app.cli ask "why combine a dense retriever with a lexical one?"
```

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | model + config sanity check |
| `/index`  | POST | (re)build the index from `data/corpus/` |
| `/search` | POST | hybrid retrieve — returns chunks + per-retriever ranks |
| `/ask`    | POST | retrieve + grounded LLM answer with citations |

`/search` returns each retriever's rank for every hit, so you can *see* what
dense found, what BM25 found, and how fusion combined them:

```json
{"results": [
  {"doc_id": "bm25", "chunk_no": 0, "dense_rank": 3, "bm25_rank": 0, "content": "..."}
]}
```

## How it works

- **Embeddings** — `BAAI/bge-small-en-v1.5` (384-d) via **fastembed** (ONNX, no
  torch). One small model, CPU-friendly, cached on first use.
- **Dense** — stored in a `vector(384)` column with an **HNSW** cosine index;
  retrieval is a single `ORDER BY embedding <=> $query` in Postgres.
- **Lexical** — **BM25Okapi** over the same chunks (true BM25, not `ts_rank`).
- **Fusion** — **RRF** with `k=60`.
- **Rerank** *(optional, `RERANK=true`)* — an ONNX cross-encoder re-scores the
  fused top-k for precision.
- **Answer** *(optional)* — provider-agnostic (`anthropic`/`openai`) over raw
  HTTP; grounded, cited, and degrades gracefully to "context only" with no key.

## Evaluation

`make eval` scores three retrievers on a small labelled set
([`eval/qrels.yaml`](eval/qrels.yaml)) mixing paraphrase queries (favour dense)
and exact-term queries (favour BM25):

<!-- EVAL_TABLE -->

The point isn't the absolute numbers on a toy corpus — it's that **hybrid is ≥
the better of the two single methods on every query type**, which is exactly the
property you want when real queries are a mix of both.

### Generation quality (faithfulness)

Retrieval metrics don't tell you whether the *answer* is grounded. A second
harness ([`eval/eval_generation.py`](eval/eval_generation.py)) scores the `/ask`
path with a **cross-model LLM-as-judge** — answers written by Claude Haiku, judged
by a *different* model (Groq Llama/Qwen) so nothing grades its own work — over a
set that mixes answerable questions with deliberately **unanswerable** ones (the
hallucination test):

| metric | score | n |
|---|---|---|
| faithfulness — every claim supported by the retrieved context | **1.00** | 12 |
| answer relevance | 1.00 | 12 |
| inline-citation validity | 1.00 | 12 |
| faithful on **unanswerable** queries (credit = correctly refused, no hallucination) | **1.00** | 4 |
| **judge ↔ human agreement** (the judge is itself validated) | **1.00** | 8 |

Crucially the judge is **not taken on trust**: it is checked against a small
hand-labelled set ([`eval/judge_calibration.yaml`](eval/judge_calibration.yaml))
and that agreement number is reported next to the scores. On this set the system
stayed faithful on every question — including correctly refusing all four
off-topic ones instead of inventing an answer.

```bash
python -m eval.eval_generation   # needs the index built + LLM_PROVIDER / keys
```

*Small, clear-cut set (n=12): the signal is the **method** — faithfulness, a
refusal/hallucination test, and a calibrated judge — not the headline 1.00.*

## Design notes & honest scope

- **In-memory BM25** keeps the demo dependency-light. At scale the lexical side
  belongs in Postgres FTS (`tsvector`/`ts_rank_cd`) or a dedicated engine —
  the `retrieval` module isolates it behind one function so the swap is local.
- **HNSW** is built eagerly; for large corpora you would tune `m` /
  `ef_construction` and consider IVFFlat for faster builds.
- Chunking is a word-approximate sliding window — deliberately simple; a
  sentence/structure-aware splitter is the obvious next step.
- Retrieval is **keyless and fully testable**; only answer synthesis calls out.

## Layout

```
app/        config · db(pgvector) · embeddings · chunking · index · retrieval · rerank · llm · api · cli
data/corpus markdown corpus (self-documenting: each doc explains one concept)
eval/       retrieval harness (Recall@k/MRR) + generation harness (faithfulness, LLM-as-judge)
tests/      pure-logic unit tests (RRF, chunking)
```

## License

MIT © Vladyslav Liaskovych

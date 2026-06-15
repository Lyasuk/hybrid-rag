"""Build the index: read the markdown corpus, chunk, embed, store in pgvector."""
from __future__ import annotations

import pathlib

from .chunking import chunk_text
from .config import settings
from .db import connect, init_schema
from .embeddings import embed_texts
from .retrieval import reset_bm25_cache, to_vector_literal


def build_index(corpus_dir: str | None = None) -> dict:
    corpus_dir = corpus_dir or settings.corpus_dir
    docs = sorted(pathlib.Path(corpus_dir).glob("*.md"))

    conn = connect()
    init_schema(conn, reset=True)

    n_chunks = 0
    for doc in docs:
        chunks = chunk_text(doc.read_text(encoding="utf-8"))
        if not chunks:
            continue
        vectors = embed_texts(chunks)
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (doc_id, chunk_no, content, embedding) "
                "VALUES (%s, %s, %s, %s::vector)",
                [
                    (doc.stem, j, chunk, to_vector_literal(vec))
                    for j, (chunk, vec) in enumerate(zip(chunks, vectors))
                ],
            )
        n_chunks += len(chunks)

    reset_bm25_cache()  # in-memory BM25 must be rebuilt from the new rows
    return {"docs": len(docs), "chunks": n_chunks, "corpus_dir": corpus_dir}

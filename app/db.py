"""Postgres + pgvector access.

A single small table holds chunks and their dense embeddings. Dense retrieval
is delegated to pgvector's HNSW index (cosine distance). Lexical retrieval
(BM25) lives in :mod:`app.retrieval`; the two are fused with RRF.
"""
from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

from .config import settings


def connect() -> psycopg.Connection:
    """Open an autocommit connection with the pgvector type adapter registered."""
    conn = psycopg.connect(settings.database_url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection, *, reset: bool = False) -> None:
    if reset:
        conn.execute("DROP TABLE IF EXISTS chunks")
    # embed_dim comes from config (an int) — safe to interpolate into DDL.
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id        bigserial PRIMARY KEY,
            doc_id    text   NOT NULL,
            chunk_no  int    NOT NULL,
            content   text   NOT NULL,
            embedding vector({settings.embed_dim})
        )
        """
    )
    # HNSW cosine index for approximate-nearest-neighbour dense search.
    conn.execute(
        "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
        "ON chunks USING hnsw (embedding vector_cosine_ops)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_doc_id ON chunks (doc_id)")

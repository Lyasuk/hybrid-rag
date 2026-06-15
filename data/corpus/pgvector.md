# pgvector

pgvector is an open-source extension that adds a native `vector` column type to
PostgreSQL, turning an ordinary relational database into a vector store. You can
keep embeddings next to your normal rows and run similarity search with plain
SQL, which avoids standing up a separate vector database.

It supports three distance operators: `<->` for L2 (Euclidean), `<#>` for
negative inner product, and `<=>` for cosine distance. For approximate nearest
neighbour search at scale it offers two index types: IVFFlat, which clusters
vectors into lists, and HNSW, a graph index that usually gives better recall for
a given latency. A typical cosine HNSW index is created with
`CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops)`.

Because everything lives in Postgres you get transactions, joins, and metadata
filtering for free — you can combine a vector search with a `WHERE` clause on
ordinary columns in a single query.

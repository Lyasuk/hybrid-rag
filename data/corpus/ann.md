# Exact kNN vs approximate nearest neighbour

Finding the closest vectors to a query can be done exactly — compute the
distance to every stored vector and keep the smallest. This brute-force kNN is
correct but scales linearly with the number of vectors, which becomes too slow
once the collection grows to millions.

Approximate nearest neighbour (ANN) indexes trade a little recall for a large
speed-up. They organise vectors so the search only visits a small fraction of
the collection. HNSW builds a multi-layer proximity graph and greedily walks it;
its `ef_search` parameter trades recall against latency at query time. IVFFlat
partitions vectors into lists with k-means and probes only the nearest few,
controlled by the `probes` parameter.

The right operating point is workload-specific: tune the index parameters until
recall is acceptable at your latency budget, then measure on real queries. ANN
is what makes vector search practical at scale; exact kNN remains useful for
small collections and for measuring the recall an ANN index gives up.

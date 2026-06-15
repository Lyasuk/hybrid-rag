# Dense embeddings

A text embedding model maps a span of text to a fixed-length vector so that
semantically similar passages land close together in vector space. Retrieval
then becomes a nearest-neighbour lookup under a distance such as cosine.

This project uses BAAI's `bge-small-en-v1.5`, a 384-dimensional model that is
small enough to run on CPU yet competitive on retrieval benchmarks. It is served
through fastembed, which runs the model with ONNX Runtime and therefore needs no
PyTorch — keeping the image light and start-up fast.

Dense retrieval shines on paraphrase and synonymy: a query like "how do I make
the model run without a GPU" can match a passage about "CPU inference" even with
no shared words. The trade-off is that embeddings compress meaning lossily and
can miss exact rare tokens, which is the gap lexical BM25 fills.

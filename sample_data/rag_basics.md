# RAG basics

Retrieval-augmented generation (RAG) searches a collection for relevant passages, then provides those passages as context to a language model. A RAG system has an ingestion path and a question-answering path.

Chunking splits long documents into smaller passages. Overlap can preserve a sentence across a boundary, while too much overlap duplicates context. Embeddings are numeric representations that help find passages with similar meaning. The local learning lab uses a deterministic feature-hash embedding, which is useful for experiments but is not a pretrained semantic model.

Keyword search can be strong for exact names, IDs, and error messages. Semantic search can help when a question uses different wording. Hybrid retrieval combines both signals. Top-k is the number of passages returned. A reranker can reorder candidates but adds latency and cost.

RAG does not guarantee truth. Retrieval can miss evidence, context can conflict, and a language model can make unsupported claims. Inspect source passages, validate citations, and say when evidence is insufficient.

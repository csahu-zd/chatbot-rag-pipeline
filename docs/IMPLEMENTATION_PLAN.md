# GenAI Learning Lab implementation plan

## Current architecture

FastAPI exposes the learning UI and API. Document text, chunks, metadata, history, and evaluation runs live in SQLite. Milvus stores embedding vectors; numeric vector IDs map search results back to chunk rows in SQLite. Configured embedding and chat providers remain replaceable behind their adapters.

## Implemented flow

- Ingest TXT/Markdown, with optional PDF/DOCX parsers; normalize and chunk text.
- Embed chunks, store vectors in model/dimension-specific Milvus collections, and persist text/metadata/IDs in SQLite.
- Preserve existing SQLite document/chunk records and re-index documents to populate Milvus; legacy FAISS files remain available as rollback data.
- Add, list, inspect, re-index, and delete documents while updating corresponding Milvus vector IDs.
- Search semantic, keyword, and hybrid modes, with metadata filters and lexical reranking.
- Answer through the configured chat provider, return source chunks and debug details, record query history.
- Run labeled retrieval metrics and the bounded MCP agent workflow.
- Compare plain-Python RAG with the LangChain endpoint and optional LangGraph example.

## Current machine setup

The project supports Python 3.11 and 3.12. The default local setup uses Qwen3 1.7B chat and all-MiniLM-L6-v2 embeddings on CPU. Milvus runs as a separate Docker service. SQLite data is in data/lab.sqlite3; Milvus data persists in its Docker volume. Back up both systems.

## Known limitations and follow-up work

- Milvus returns top-k semantic candidates; hybrid search also considers lexical SQLite candidates. Tune Milvus indexes and candidate counts against retrieval metrics.
- SQLite and Milvus are separate persistence systems. The code coordinates their updates, but backups must include both and recovery should be practiced.
- Re-index all documents after changing embedding providers/models. Search rejects mixed embedding models rather than comparing incompatible vectors.
- Local Qwen inference can be slow on an i5 CPU. Milvus does not make model generation faster.
- The lexical reranker is token overlap, not a learned cross-encoder. Retrieval scores are not calibrated confidence.
- Citation IDs are constrained to retrieved sources, but citation correctness/claim entailment is not guaranteed.
- Production authentication, per-document access control, background jobs, streaming, retries, timeouts, and workload limits remain out of scope.
- LLM-based generation evaluation is not run by the default evaluation endpoint; its ranking metrics need user-supplied relevance labels.

This is a local learning application, not a secure multi-user product. Consult README.md, ARCHITECTURE.md, and MILVUS_GUIDE.md for the current workflow and data lifecycle.

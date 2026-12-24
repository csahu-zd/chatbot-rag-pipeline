# Learning path

1. Run the offline service and inspect `/docs` and `/health`.
2. Start Milvus using MILVUS_GUIDE.md, then upload `sample_data/rag_basics.md`; inspect chunks and the SQLite-to-Milvus vector ID mapping.
3. Call /vectors/status, then compare semantic, keyword, and hybrid ranking. MiniLM creates vectors; Milvus searches them; SQLite supplies text and metadata.
4. Ask supported and unsupported questions; inspect prompt and sources.
5. Supply the uploaded document ID to the evaluation endpoint and compare retrieval metrics.
6. Read LLM fundamentals and prompt experiments before configuring a paid chat provider.
7. Try the calculator and `document stats: <document_id>` in `/agents/run`; inspect the MCP tool steps and `/mcp` endpoint, then study optional LangGraph.
8. Review production limits before exposing the service to other users.

Be prepared to explain where retrieval ends and generation begins, why embeddings must match, what precision and recall measure, why similarity is not confidence, how prompt injection can arrive through retrieved text, and why async I/O does not accelerate model inference.


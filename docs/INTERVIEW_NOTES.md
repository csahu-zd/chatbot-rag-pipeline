# Interview preparation: GenAI Learning Lab

Use this guide to explain the system as an end-to-end GenAI learning platform, rather than as a collection of API endpoints. Be precise about which parts are real model integrations and which parts are deterministic teaching baselines.

## Project positioning

GenAI Learning Lab is a local-first learning application for document RAG and bounded agent workflows. It exposes ingestion, chunking, embeddings, vector retrieval, evidence prompting, generation, retrieval evaluation, and MCP tools through FastAPI, Swagger, and a small browser UI. SQLite stores document data and metadata; Milvus stores vectors and returns numeric IDs that map back to SQLite chunks.

## 45-second project pitch

> I built a local-first GenAI Learning Lab to make the RAG pipeline inspectable. Users upload documents; FastAPI extracts and chunks the text, an embedding provider creates vectors, SQLite stores document and chunk records, and Milvus searches the vectors. At query time, the API retrieves source chunks, assembles a bounded prompt, and calls the configured chat model. The response includes sources and diagnostic timings. The project also includes retrieval evaluation and a bounded MCP tool workflow. The UI and Swagger expose the same API. The local default uses MiniLM embeddings and Qwen3 1.7B chat; Milvus stores vectors while SQLite remains the source of truth for text and metadata.
## Two-minute architecture walkthrough

Draw two paths: **indexing** and **question answering**.

```mermaid
flowchart LR
  F[TXT / Markdown upload] --> P[Parse and normalize]
  P --> C[Chunk and attach metadata]
  C --> E[Configured embedding provider]
  E --> F[(Milvus vectors)]
  C --> DB[(SQLite: documents, chunks, metadata, vector IDs)]
  F --> R[Semantic / keyword / hybrid ranking]
  DB --> R
  Q[Question] --> QE[Embed query]
  DB --> R[Semantic / keyword / hybrid ranking]
  QE --> R
  R --> RR[Optional token-overlap reranker]
  RR --> CTX[Threshold and context budget]
  CTX --> A[Configured chat provider]
  A --> RES[Answer, source chunks, timings, history]
```

Suggested explanation:

1. **Ingestion:** the upload route limits input size, extracts supported text, normalizes whitespace, rejects empty content, chunks using configurable character size/overlap or paragraph packing, and fingerprints content to avoid duplicate ingestion.
2. **Persistence:** SQLite stores documents, text chunks, metadata, and vector IDs. Milvus stores vectors in model/dimension-specific collections. The application maps Milvus results to readable SQLite chunk IDs; back up both stores.
3. **Retrieval:** query and document text use the same configured embedding model. The default is 384-dimensional MiniLM; Milvus returns semantic top-k candidates. SQLite provides chunk text and keyword overlap for hybrid scoring. A lightweight token-overlap reranker can reorder candidates.
4. **Answer:** the RAG function applies a score threshold and character-based context budget, labels passages in the prompt, and abstains when evidence is insufficient. The default local setup calls Qwen3 1.7B through Transformers; the mock path is deterministic. Chat and embedding settings are independent.
5. **Learning and operations:** evaluation compares retrieved document IDs to user-provided labels and persists run config/results. History records questions and source IDs. The UI and Swagger call the same API routes. Tests exercise the offline path without API credentials.

## Stack: what it does and why it fits

| Technology | Role in this project | Interview explanation |
| --- | --- | --- |
| Python 3.11 | Application language | Familiar backend language with a broad AI ecosystem. |
| FastAPI | HTTP API and browser UI host | Typed endpoint definitions, validation, generated OpenAPI/Swagger, and simple service composition. |
| Pydantic | Request and answer validation | Rejects invalid modes, top-k, and malformed request fields at the boundary; structured answer fields are validated. |
| SQLite | Documents, chunks, metadata, vector IDs, history, evaluation runs | Relational source of truth; vectors are stored in Milvus. |
| MiniLM embedding model | 384-dimensional local vectors | Produces learned sentence embeddings; re-index documents whenever the embedding model changes. |
| Local Hugging Face adapters | Qwen3 1.7B chat and all-MiniLM-L6-v2 embeddings | Runs the configured open-weight models through Transformers on CPU; hosted providers and Ollama remain alternatives. |
| Vanilla HTML/CSS/JS | Learning frontend | No frontend build system; calls the same API routes and shows request/response plus backend explanation. |
| pytest / Ruff | Verification and style | Tests cover API flow, chunking, persistence/search, metrics, prompts, abstention, and safe tools; lint catches common issues. |
| Docker / Compose | Optional packaging | Provides a repeatable container and persistent data volume; local Python remains the simplest learning setup. |
| LangGraph example | Optional framework comparison | A small two-node graph illustrates state and edges; it is not the default agent runtime. |

## Explain the core GenAI concepts

### Why RAG?

RAG retrieves relevant external passages and places them in a model prompt, so answers can use a changeable or private corpus without retraining the model. It does not guarantee truth: parsing, chunking, retrieval, context selection, generation, and citation can each fail. This project exposes those steps for diagnosis.

### Why chunk documents?

Whole documents may exceed the model context and provide imprecise matches. Chunks create smaller retrieval units. Overlap can preserve a sentence that crosses a boundary, but excess overlap creates duplicate results and wastes context. This implementation uses characters, not model tokens, which is simple but only approximate.

### What are embeddings here?

The local default uses sentence-transformers/all-MiniLM-L6-v2 to create 384-dimensional learned vectors. Milvus stores and searches them; SQLite stores chunk text, metadata, and numeric vector IDs. A feature-hash embedder remains available for deterministic offline tests. Model IDs and dimensions are recorded; re-index all documents after changing embedding providers or models.

### Why multiple retrieval modes?

Keyword overlap can win for exact identifiers, names, and error codes. Semantic embeddings can find paraphrases when the embedding model is good. Hybrid retrieval combines signals. The current toy semantic score is not well calibrated; comparing modes is educational, not a quality benchmark. The reranker is lexical overlap, not a learned cross-encoder.

### What does the evaluation mean?

The evaluation endpoint uses labels supplied by the caller and computes Precision@k, Recall@k, MRR, and NDCG from retrieved document IDs. It evaluates retrieval ranking, not the correctness or faithfulness of generated language. Lexical proxies exist in the metrics module for teaching; they are not LLM-judge metrics. A credible production evaluation needs a frozen representative dataset, reliable relevance labels, per-question error inspection, and possibly a carefully evaluated judge.

### What makes the agent bounded?

The simple Python workflow routes to document search, document details, clarification, or basic arithmetic. Arithmetic is parsed as a restricted AST; it does not call `eval` or execute arbitrary code. There is no shell or arbitrary filesystem tool. The optional LangGraph example illustrates nodes and edges, but production-grade timeouts, retries, checkpoints, and token budgets are still future work.

## Tradeoffs worth discussing

### Why keep SQLite alongside Milvus?

SQLite provides document text, metadata, history, and stable chunk records; Milvus provides server-side vector search. Keeping their roles separate makes the lifecycle visible. The application must keep numeric vector IDs synchronized with SQLite chunks and back up both stores.

### Why a deterministic mock/local path?

It makes tests repeatable, avoids API keys and cost, and separates retrieval logic from provider behavior. The tradeoff is limited language quality. Live model tests should be separate from default CI and must record model, prompt version, and usage.

### Why not use LangChain everywhere?

The regular /rag/query flow uses plain Python so each RAG step stays visible. The optional /rag/langchain-query endpoint composes retrieval, prompt preparation, and generation with LangChain against the same SQLite/Milvus data and configured provider. LangGraph remains a separate bounded workflow example.

### Why show prompt and source chunks?

RAG quality is hard to debug from the final answer alone. Seeing retrieved passages, scores, context, provider, and timings helps locate whether failure came from ingestion, retrieval, prompt assembly, or generation. Debug prompt output is for local development; sensitive deployments should disable it and add authorization.

## Likely interview questions and answer outlines

**Walk me through one question from API request to answer.**

Pydantic validates the request; the query is embedded with the same local model used at index time; Milvus returns semantic candidates and scores; SQLite resolves IDs to chunks and calculates keyword/hybrid signals; optional reranking runs; low-scoring evidence is filtered and context is capped; the configured chat provider answers (the mock mode is deterministic); the response includes sources, structured fields, timings, and a request ID; history is persisted.

**How do you know the answer is grounded?**

The prompt contains retrieved passages with chunk IDs and says to treat them as untrusted evidence; the response includes the retrieved source records and can abstain. This is a learning safeguard, not proof of entailment. The current OpenAI response does not parse and verify model citations against each claim; I would add citation validation and claim-level faithfulness evaluation before making a strong guarantee.

**Does a high similarity score mean the answer is reliable?**

No. Similarity is a model- and corpus-dependent ranking signal, not calibrated confidence. I combine inspection with labeled retrieval metrics and abstention thresholds, and would calibrate thresholds on representative data.

**How would you improve retrieval quality?**

First inspect parsing and chunks, then compare a strong embedding model, BM25 plus semantic hybrid retrieval, metadata filters, and a learned reranker. Evaluate on a frozen question/relevance dataset with Recall@k, MRR, and NDCG, and manually inspect misses. Keep cost and latency in the experiment.

**What happens when a document changes?**

The current flow fingerprints content to detect duplicates and provides re-index/delete operations. For updates, I would make replacement atomic: parse and stage new chunks, commit their vectors and metadata together, then remove old chunks. I would also include an idempotency key and version/updated-at metadata.

**How would this scale?**

Move large document parsing/indexing to a job queue, use a persistent ANN/vector store, batch embeddings, add connection pooling and access-control metadata, and store uploads in object storage. Keep ingestion idempotent. Measure concurrency, retrieval latency, model TTFT, total generation, and cost before choosing infrastructure.

**What is the main security concern in RAG?**

Retrieved documents are untrusted input and may contain prompt injection. Tool permissions must be constrained independently of prompt instructions; authorize document access before retrieval; validate tool inputs/outputs; avoid exposing secrets in prompts or logs; and do not return debug context to unauthorized users.

**Why does async not make the model faster?**

Async can let the server handle other I/O while a request waits on a remote provider, improving throughput under concurrency. It does not reduce the provider’s inference computation or single-request generation time.

**How do you test without paid model APIs?**

Use deterministic hash embeddings and mock responses for offline tests. Exercise parsing, chunking, persistence, ranking, metrics, prompt construction, abstention, tool safety, validation, and API integration. Mark live provider tests separately and never treat a mock result as live model evaluation.

## Limitations: say these clearly

- Local embeddings default to MiniLM; the feature-hash provider remains an offline test option.
- Milvus performs server-side top-k search; the collection's index and metric configuration determine its retrieval behavior.
- The configured local default uses Qwen for generated answers; mock mode remains deterministic and is not an LLM.
- The optional Ollama adapter requires its service and model files. Local Hugging Face inference downloads model files on first use and may be slow on CPU.
- Reranking is token overlap. RAGAS and Langfuse adapters, streaming, background jobs, and a learned reranker are not implemented.
- The UI is a lightweight learning client, not a production frontend. The shared API-key option is not full authentication or per-document authorization.
- Agent retries, hard tool timeouts, checkpoint persistence, and production budgets are incomplete.

Calling out these boundaries demonstrates engineering judgment. Do not present planned capabilities as implemented features.

## Demo sequence for an interview

1. Open the learning UI and show the backend health indicator.
2. Start Milvus and upload `sample_data/rag_basics.md`; explain extraction, configurable chunks, SQLite text/metadata, Milvus vectors, and the re-index migration from old FAISS data.
3. Compare keyword and hybrid retrieval; open the result JSON and explain score limitations.
4. Compare /rag/query and /rag/langchain-query with the same question; inspect retrieved source chunks, model name, and prompt.
5. Run evaluation with the uploaded document ID; explain the labels and one metric, including its limitations.
6. Run `12 / 3` through the agent and show that only a restricted arithmetic parser handles it.
7. Close by explaining the upgrade path to trained embeddings, ANN, citation evaluation, auth/ACLs, and reliable background processing.

Swagger is at `/docs`; the learning UI is at `/`. Automated verification currently uses `python -m pytest -q` and `ruff check app tests examples`.

## Resume bullet (accurate version)

Built a local-first GenAI learning application with FastAPI, SQLite metadata storage, Milvus vector search, configurable document chunking, hybrid retrieval, grounded chat generation, retrieval evaluation, and bounded MCP tools; added a learning UI and LangChain comparison endpoint.







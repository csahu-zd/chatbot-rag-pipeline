# Glossary

| Term | Simple definition | Why it matters / where used | Related |
| --- | --- | --- | --- |
| LLM | Model that predicts language tokens. | Generates responses; mock path stands in locally. | inference, token |
| Token / tokenizer | Text unit / tool that maps text to token IDs. | Context and cost depend on tokens. | context window |
| Context window | Input plus output capacity for one model call. | Limits evidence that fits. | chunk, prompt |
| Prompt / system prompt | Model input / high-level behavior instruction. | Controls answer task and grounding. | template, injection |
| Inference | Running a trained model. | The generation phase. | pretraining |
| Temperature | Sampling randomness control. | Reproducibility vs variation. | top-p |
| Embedding / vector | Numeric representation of text / ordered numeric values. | Enables similarity ranking in `app/embeddings`. | cosine, vector store |
| Cosine similarity | Dot product of normalized vectors. | Score used in local semantic retrieval. | Euclidean distance |
| Chunk / overlap | Text unit indexed / repeated boundary text. | Controls evidence granularity and redundancy. | metadata |
| Metadata | Descriptive fields attached to docs/chunks. | Filtering, citations, and provenance. | vector database |
| Vector database | Stores vectors and searches nearest neighbors. | SQLite stores chunk text and metadata; Milvus stores and searches vectors. | ANN, HNSW |
| ANN / HNSW | Approximate nearest-neighbor search / graph-based index. | Milvus performs top-k vector search; index type and parameters belong to the Milvus collection. | vector store |
| Semantic search | Search by vector similarity. | Finds paraphrases if embeddings support them. | embedding |
| BM25 | Probabilistic keyword ranking method. | Strong for exact words; this lab uses simpler overlap. | hybrid search |
| Hybrid search | Combines semantic and lexical retrieval. | Balances paraphrases and exact terms. | reranking |
| Top-k / reranker | Return first k hits / reorder candidates. | Controls context and ranking quality. | retrieval |
| Context precision / recall | Fraction of context useful / fraction of needed evidence found. | Diagnoses evidence quality. | evaluation |
| Precision@k / Recall@k | Relevant fraction among top k / relevant coverage among top k. | Offline metrics in evaluation module. | MRR, NDCG |
| MRR / NDCG | First-hit reciprocal rank / discounted ranked relevance. | Ranking metrics. | precision@k |
| RAG / RAGAS | Retrieval-augmented generation / optional evaluation library. | Ground answers in indexed sources; optional adapter dependency. | faithfulness |
| Faithfulness / answer relevancy | Claims supported by evidence / answer addresses query. | Generation quality dimensions; may need judge. | grounding |
| Hallucination / grounding | Unsupported plausible claim / tying output to evidence. | Core RAG failure and defense concern. | faithfulness |
| Fine-tuning / LoRA | Update model behavior / low-rank efficient update. | Alternative to prompt/RAG for behavior adaptation. | quantization |
| Quantization | Lower-precision model weight representation. | Can reduce memory with quality trade-offs. | inference |
| Tool/function calling | Structured request to invoke an application tool. | Agent uses safe search/calculator. | agent |
| Agent / state / orchestration | Tool-using loop / current workflow data / control of steps. | Bounded workflow module. | graph, node |
| Graph / node / edge | Workflow model / operation / transition. | LangGraph optional learning. | checkpoint |
| Checkpoint / human-in-the-loop | Saved workflow state / human review pause. | Resume or approve sensitive actions. | agent |
| MCP | Standard protocol for connecting AI applications to tools/context. | `/agents/run` calls the local MCP tools; external clients connect at `/mcp`. | tool calling |
| Multimodal AI / diffusion model | Model handling multiple media / iterative generative model often used for images. | Advanced topics beyond text RAG. | LLM |
| Guardrails / prompt injection | Input/output constraints / malicious instructions in content. | Validate tools and treat retrieved docs as untrusted. | grounding |
| Evaluation dataset / LLM judge | Labeled question set / model grading outputs. | Reproducible evaluation; judge is optional and fallible. | RAGAS |
| Tracing / span | End-to-end request record / timed operation segment. | Diagnose latency and pipeline failures. | TTFT |
| TTFT / latency / throughput | Time to first token / elapsed time / work per time. | Operations measurements. | batching |
| Batching / caching | Group requests / reuse prior results. | Can improve throughput or reduce repeated work. | rate limit |
| Rate limit / idempotency | Call quota / repeated request has safe same effect. | Provider resilience and job handling. | retries |
| Structured output | Response constrained to a schema. | Validate machine-consumed answers. | Pydantic |

Advanced: HNSW, RAGAS judge metrics, LoRA, quantization, MCP, multimodal models, and LangGraph. Learn the plain pipeline first.


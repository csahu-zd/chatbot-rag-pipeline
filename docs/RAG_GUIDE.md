# RAG guide

Retrieval-augmented generation (RAG) finds relevant passages from a private or changing knowledge source and gives them to a language model as evidence. The default local flow is extracted text -> chunks -> MiniLM vectors -> Milvus search -> SQLite text/metadata lookup -> evidence prompt -> configured Qwen chat. A deterministic mock answer and feature-hash embedder remain available for offline tests.

```mermaid
flowchart LR
  File --> Parse[Extract and normalize]
  Parse --> Chunk[Chunk with metadata]
  Chunk --> Embed[Create vectors]
  Embed --> Milvus[(Milvus vectors)]
  Chunk --> SQLite[(SQLite text, metadata, vector IDs)]
  Question --> Retrieve[Semantic / keyword / hybrid]
  Milvus --> Retrieve
  SQLite --> Retrieve
  Retrieve --> Prompt[Evidence context]
  Prompt --> Answer[Answer and source references]
```

## Ingestion and chunking

`app/ingestion/loader.py` extracts TXT and Markdown directly; PDF and DOCX need the optional `documents` extra. Scanned PDFs need OCR and are not handled by plain text extraction. Empty text is rejected by the upload route. A SHA-256 fingerprint prevents duplicate document content from being indexed twice. Deletion removes document rows and their chunks.

`fixed_chunks` counts characters, not model tokens. Character counts are simple and reproducible, but languages, code, and punctuation tokenize differently. `paragraph_chunks` packs paragraph boundaries and splits only oversized paragraphs. Upload form fields configure chunk size, overlap, and strategy; reindex preserves that configuration. Overlap can retain a sentence split at a boundary, but too much overlap repeats evidence and consumes context. Compare configurations by running the same labeled retrieval questions and measuring recall and precision.

## Embeddings and storage

An embedding maps text to a vector; cosine similarity compares vector direction. The default local model is sentence-transformers/all-MiniLM-L6-v2 (384 dimensions). Milvus performs server-side top-k search; SQLite retains each chunk and its numeric vector ID. Feature hashing remains a deterministic test/offline option. OpenAI and hosted Hugging Face embedding adapters are optional. Query and document vectors must use the same model and dimensions; re-index the corpus after changing provider/model.

For normalized vectors, cosine similarity is the dot product. Euclidean distance is sqrt(sum((a-b)^2)); normalization changes how distance relates to direction. Milvus stores vectors under numeric IDs and returns top-k similarity scores. SQLite maps those IDs to chunk text and metadata and stores document, history, and evaluation records. See MILVUS_GUIDE.md for upload, re-index, delete, migration, and recovery behavior.
## Retrieval choices

- **Semantic:** ranks vector similarity from the configured embedding model. MiniLM can find many paraphrases, but inspect results for your data.
- **Keyword:** measures query-token overlap. Exact identifiers, names, and error codes often favor keywords.
- **Hybrid:** combines Milvus semantic candidates with query-token candidates ranked from SQLite text. The equal weighting is a teaching baseline, not a universal setting.
- **Reranking:** the optional `TokenOverlapReranker` reorders a small candidate set by query-token coverage. A learned cross-encoder can use deeper query/passage interaction but adds latency and cost; this local implementation is deliberately lightweight.
- **Top-k and threshold:** top-k controls context size. A score threshold can reject weak matches, but raw similarity is not a calibrated probability and thresholds do not transfer between models.

## Grounding and failure analysis

The prompt labels retrieved text as untrusted evidence and tells the configured chat model not to follow instructions inside it. Development responses expose prompt and chunk scores; production should turn debug off and enforce document access controls before retrieval. With the default local configuration, Qwen generates the answer from retrieved context. The deterministic sentence selector remains the mock/offline fallback. Returned source records are evidence candidates, not proof that every model claim is entailed.

Failure diagnosis: no passage in the index points to parsing/ingestion; relevant text split across boundaries points to chunking; semantically similar passages ranked poorly points to embedding/retrieval; distractors at the top point to retrieval/reranking; missing or oversized evidence points to context construction; unsupported claims point to generation or weak grounding; a wrong citation points to attribution validation; a metric that rewards the wrong passage points to evaluation labels/metric design. Conflicting sources require surfacing both and applying a documented recency/authority rule; this baseline does not resolve conflicts automatically.

## Prompting and safety

Keep instructions separate from retrieved passages, quote source identifiers, limit context to a token budget, and validate structured output rather than trusting a model's JSON. Prompt injection can appear inside a document; delimiters and instruction hierarchy reduce risk but do not replace authorization and tool constraints. The debug prompt omits credentials by design. A future provider adapter should record model, prompt version, latency, and token usage without logging secrets or document text by default.

## Next extensions

Next extensions include a learned cross-encoder reranker, Milvus index tuning for larger collections, stronger citation/faithfulness evaluation, and production access controls. Measure retrieval recall and latency before changing search parameters.





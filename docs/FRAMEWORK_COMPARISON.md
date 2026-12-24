# Direct calls, plain Python, LangChain, and LangGraph

Direct provider SDK calls expose the request and response formats with little abstraction. Plain Python RAG adds explicit parsing, chunking, retrieval, prompt construction, and answer validation; this lab's local flow is inspectable and has no hidden chain. LangChain provides model, retriever, prompt, and parser integrations, reducing adapter code but adding versions and abstraction behavior to debug. LangGraph models stateful control flow as nodes and edges, especially useful for bounded multi-step workflows; it is unnecessary for a single fixed function.

Conceptual direct SDK pseudocode (requires a configured provider and is not run by the offline app):

```python
response = client.chat.completions.create(model="...", messages=[{"role": "user", "content": prompt}])
text = response.choices[0].message.content
```

Plain Python in this project: `store.search(...)` returns ranked passages, `answer_question(...)` constructs evidence context and a deterministic mock answer. `examples/langgraph_workflow.py` passes query, hits, and answer through explicit state nodes. LangChain is an optional comparison dependency; the same store/search operation could be wrapped by a retriever, but the core app intentionally does not depend on it. Framework abstractions do not remove the need to inspect the actual prompt, retrieved content, model settings, and tool results.

| Approach | Readability | Flexibility | Complexity | Observability |
| --- | --- | --- | --- | --- |
| Direct SDK | Clear request/response | High, provider-specific | Low | Explicit usage/latency |
| Plain Python | Best for learning each step | High | Grows with integrations | Easy to add explicit events |
| LangChain | Concise composition | Broad integrations | More abstraction/version surface | Inspect callbacks/traces and rendered prompt |
| LangGraph | Clear stateful branching | Strong for loops/checkpoints | Highest for simple tasks | State transitions are inspectable |

Debug any approach by recording a trace ID, prompt template version, retrieved chunk IDs and scores, model/provider settings, timing, retries, errors, and token usage when available. Avoid logging credentials or sensitive document text. Start without a framework when a few ordinary functions suffice.

## Runnable LangChain example

`examples/langchain_rag.py` composes this project's Milvus-backed search, SQLite chunk lookup, prompt template, and configured chat provider with LangChain `RunnableLambda` steps. Run it after starting Milvus, uploading documents, and configuring a real chat provider:

```powershell
python -m pip install -e '.[langchain]'
python -m examples.langchain_rag --question "Ask something covered by your uploaded documents"
```

The output shows the answer, retrieved chunk IDs, and rendered prompt. This comparison intentionally reuses the project's retrieval and provider instead of creating a separate index or model setup. The default `/rag/query` endpoint still uses the plain-Python path, so both approaches can be compared against the same documents. With `LLM_PROVIDER=mock`, the example explains that no LLM is configured; choose a supported real provider for generated answers.

## LangChain in the running API

The optional `POST /rag/langchain-query` endpoint and the LangChain button in the browser UI run retrieval, evidence preparation, prompt rendering, and generation as LangChain runnables. They reuse the same SQLite records, Milvus vectors, active embedding provider, and configured chat provider as `POST /rag/query`. This makes the framework's role visible while keeping the existing endpoint available for a direct comparison. Install the `.[langchain]` extra before starting the API. A live chat provider is required for a generated answer; `LLM_PROVIDER=mock` is not an LLM.

## LangGraph in the running API

The **Ask with LangGraph** section in the browser calls `POST /rag/langgraph-query`. It runs a typed-state graph with a `classify` node and conditional routing: arithmetic goes to `calculator`, document questions go through `retrieve` then `compose`, and generic help or blank input goes to `clarify`. The response includes executed node names, answer, citation IDs, and source passages. Each node is a normal Python function, so follow `build_question_graph` in `app/generation/langgraph_rag.py` while comparing the visible trace.

Install both optional framework extras together with `python -m pip install -e '.[langchain,langgraph]'`. The LangChain extra targets the 1.x API so its LangChain Core dependency is compatible with LangGraph. Restart Uvicorn after installation. Try a document question, `12 / 3`, and `help`; compare the route trace and citations with `/rag/query` and `/rag/langchain-query`.

## Use the LangChain API from start to finish

1. Start the app from the project environment: `python -m uvicorn app.main:app --reload`.
2. Open `http://127.0.0.1:8000/health` and confirm `llm_provider` is a real configured provider (for this machine, `hf_local` with Qwen3 1.7B) and embeddings use MiniLM. `mock` produces no model-generated answer.
3. Open `http://127.0.0.1:8000/docs` or the browser UI at `/`. Upload a TXT/Markdown document and keep its document ID.
4. Call `POST /retrieval/search` with a question from that document. Inspect the returned chunks and scores. Improve the query or chunking if the relevant passages are missing.
5. Call `POST /rag/query`, then `POST /rag/langchain-query` with the same question, `top_k`, and mode. Compare answers, sources, `debug.llm_model`, and the visible prompt. Both endpoints use the same configured LLM and indexed evidence; the latter composes the steps with LangChain.
6. If the response says it does not know, first check `sources` and score threshold; LangChain cannot answer from passages the retriever did not return. If `llm_invoked` is false or provider is `mock`, configure a real provider and restart.
7. Use `POST /evaluation/run` with known relevant document IDs to measure retrieval quality over several questions. Better retrieval is the key prerequisite for reliable grounded answers.

Install the optional dependency in the same virtual environment used to start Uvicorn: `python -m pip install -e '.[langchain]'`. Restart the server after installation. LangChain adds framework overhead, but does not load a second model; the configured chat provider still performs generation.


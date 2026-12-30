# GenAI Learning Lab

A hands-on, local-first course built as a small FastAPI application. The default flow runs Hugging Face open-weight chat and embedding models on the machine. SQLite stores documents and metadata; Milvus stores and searches embedding vectors.

## Setup and run locally

Requires Python 3.11 or 3.12. Install Python if needed (Windows): `winget install --id Python.Python.3.11 --exact`, then open a new terminal. Create and activate a venv:

```powershell
py -3.11 -m venv .venv  # if the Python launcher is installed
# Otherwise use the installed interpreter directly on Windows:
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pip install -e ".[documents]" # optional PDF and DOCX parsers
python -m pip install -e ".[openai]" # optional real chat and embeddings
python -m pip install -e ".[openai,huggingface]" # optional HF chat and embeddings
python -m pip install "torch>=2.6,<2.9" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[local-hf]"
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload
```

When `GEMINI_API_KEY` is configured and `LLM_PROVIDER=gemini_fallback`, chat tries Gemini first and falls back to the local `Qwen/Qwen3-1.7B` model if Gemini is unavailable or over quota. This sends each chat prompt and retrieved context to Google when the Gemini call succeeds. Gemini free-tier limits and eligibility vary by model and project; check the active limits in AI Studio. The fallback needs the local model files (about 4 GB) and several GB of RAM. Without a Gemini key, use `LLM_PROVIDER=hf_local` for Qwen-only chat. Embeddings remain local with `sentence-transformers/all-MiniLM-L6-v2`; changing chat providers does not require re-indexing. Milvus must be running before vector upload/search; follow [the Milvus setup guide](docs/MILVUS_GUIDE.md).

Optional web fallback uses the Brave Search API. Create a Brave Search API key and set `BRAVE_SEARCH_API_KEY` in `.env`; LangGraph will try local retrieval first and call the MCP `web_search` tool when local evidence is below the request's minimum score. `/agents/run` can call the same tool explicitly with `web search: your query`. These requests send the question to Brave.

Open `http://127.0.0.1:8000/docs` for Swagger UI and `/health` for liveness. Run tests with `python -m pytest -q`.

Milvus is the vector database. Start Docker Desktop, follow [the Milvus setup and migration guide](docs/MILVUS_GUIDE.md), and re-index existing documents after switching from FAISS.

## Development and production environments

Use separate, untracked env files, SQLite directories, and Milvus collection prefixes. Copy the templates, then replace the endpoint and key placeholders with credentials for the matching Zilliz cluster:

```powershell
Copy-Item .env.development.example .env.development
Copy-Item .env.production.example .env.production
```

Start development on port 8001:

```powershell
docker compose --env-file .env.development -p rag-lab-development up --build -d
```

Start production on port 8000:

```powershell
docker compose --env-file .env.production -p rag-lab-production up --build -d
```

The data directories and collection prefixes are separate. Do not copy production credentials into development or commit either real env file. Re-index documents independently in each environment. Use the same `-p` and `--env-file` values with `docker compose down` to stop that environment.

The lightweight learning frontend is at `http://127.0.0.1:8000/`. It guides you through upload, document inspection, retrieval comparison, RAG answers, evaluation, the bounded agent, and history. The top panel reports the active chat and embedding models and explains whether a query is using an LLM. Each action shows its HTTP request, a short backend-flow explanation, and the JSON response. Swagger remains available for learning and calling endpoints directly.

## Try the learning API

1. Upload `sample_data/rag_basics.md` with `POST /documents/upload`.
2. Compare `/retrieval/search` using `semantic`, `keyword`, or `hybrid` mode.
3. Ask supported and unsupported questions at `/rag/query`; inspect evidence, scores, and development prompt diagnostics.
4. Use `/evaluation/run` with question(s) and relevant uploaded document IDs; inspect persisted runs at `/evaluation/runs`.
5. Use the LangChain and LangGraph question sections in the frontend to compare the same indexed evidence. LangGraph also shows its classifier, conditional route, node trace, and citations. Install both optional integrations with `python -m pip install -e '.[langchain,langgraph]'` before starting the API.
6. Run `/agents/run`, then inspect prompt versions and the standalone examples.

Try `/agents/run` with `2 + 2` for the calculator, a normal question to search documents, `document stats: <document_id>` for document statistics, or `web search: your query` for Brave web search. The agent calls tools through MCP; the same tools are discoverable by external MCP clients at `http://127.0.0.1:8000/mcp` while the app is running.

SQLite is stored at `data/lab.sqlite3`; Milvus stores vectors in collections partitioned by embedding model and dimensions. SQLite stores documents, chunks, metadata, history, evaluation runs, and numeric vector IDs; Milvus stores vectors only. The local default uses Qwen3 1.7B for chat and all-MiniLM-L6-v2 for embeddings through Transformers. It needs no API token, cloud inference, Ollama service, or payment. Chat model files download on first use (about 4 GB); inference runs on CPU and can be slow. Restart after changing models and re-index documents whenever the embedding model changes. Old FAISS files are left untouched for rollback and are no longer read. The API returns HTTP 409 instead of comparing incompatible vector spaces.

Set `API_KEY` to require `X-API-Key` on application routes other than health. This shared-key example is not production identity management. Docker Desktop runs the Milvus service; the API itself can run directly with Uvicorn. For a containerized API, start Milvus first and then run `docker compose up --build`.

## What to learn

- Provider boundaries make integrations replaceable; mock/local paths keep learning reproducible.
- Chunk boundaries, embeddings, retrieval, prompt construction, and answer generation are separate failure points.
- Similarity is not confidence, and RAG does not guarantee factual answers.
- Offline retrieval metrics use labels; answer quality metrics may need references or a fallible LLM judge.

Read [the implementation plan](docs/IMPLEMENTATION_PLAN.md), [Milvus storage guide](docs/MILVUS_GUIDE.md), [architecture](docs/ARCHITECTURE.md), [learning path](docs/LEARNING_PATH.md), [RAG guide](docs/RAG_GUIDE.md), [evaluation guide](docs/EVALUATION_GUIDE.md), [LLM fundamentals](docs/LLM_FUNDAMENTALS.md), [agent guide](docs/AGENTIC_AI.md), [framework comparison](docs/FRAMEWORK_COMPARISON.md), [interview preparation guide](docs/INTERVIEW_NOTES.md), [glossary](docs/GLOSSARY.md), and [troubleshooting](docs/TROUBLESHOOTING.md).

## Current validation

On Python 3.11, `python -m pytest -q` exercises the application, MCP tools, Brave-search adapter, and LangGraph fallback; LangGraph-specific tests are skipped when the optional extra is not installed. Brave API calls are mocked in tests; set `BRAVE_SEARCH_API_KEY` to test live search. `ruff check app tests examples` passes. See the implementation plan for important features that remain incomplete.



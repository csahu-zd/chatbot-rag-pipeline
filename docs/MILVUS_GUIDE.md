# Milvus vector storage guide

SQLite remains the source of truth for documents, chunks, text, metadata, history, and evaluation runs. Milvus stores chunk vectors and performs nearest-neighbor search. Each Milvus primary key is a numeric `vector_id` stored beside the chunk in SQLite; API responses continue to expose readable chunk IDs such as `document-id:3`.

## Start Milvus on Windows

Start Docker Desktop and wait until its engine is running. From PowerShell in the repository root, download the official Milvus 3.0.8 standalone Compose file and start it:

```powershell
Invoke-WebRequest -Uri 'https://github.com/milvus-io/milvus/releases/download/v3.0.8/milvus-standalone-docker-compose.yaml' -OutFile 'milvus-standalone-compose.yaml'
docker compose -f milvus-standalone-compose.yaml up -d
docker compose -f milvus-standalone-compose.yaml ps
```

The upstream Compose file publishes ports on all host interfaces by default. For local development, edit published ports to bind to `127.0.0.1`, especially Milvus `19530`, before starting it. See the [official Milvus standalone Docker guide](https://milvus.io/docs/install_standalone-docker-compose.md) for the versioned file, checksums, and deployment details. Milvus WebUI is available at `http://127.0.0.1:9091/webui/` when its port is published.

## Connect the app

Install the project dependencies into the same environment used to run Uvicorn, then configure `.env`:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

```dotenv
DATABASE_PATH=data/lab-milvus-fresh.sqlite3
VECTOR_DB_BACKEND=milvus
MILVUS_URI=http://127.0.0.1:19530
MILVUS_TOKEN=root:Milvus
MILVUS_COLLECTION_PREFIX=genai_fresh
```

For a Zilliz Cloud cluster, use its HTTPS public endpoint for `MILVUS_URI` and your API key for `MILVUS_TOKEN`. Keep the credentials private. A new SQLite path plus a new collection prefix creates an isolated empty app dataset; it does not delete the previous SQLite file or Milvus collections. The app creates the new SQLite schema at startup and the Milvus collection on the first vector upload.

Start the app with that environment:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Check `GET /health` and `GET /vectors/status`; they report the selected backend and Milvus collection counts. If the local Milvus configuration has authentication disabled or uses different credentials, set `MILVUS_TOKEN` to the server's actual token or leave it empty.

## Migrate existing documents

FAISS vectors are not copied automatically to Milvus. Existing document text and chunks remain in SQLite, and the old `data/faiss/` files are left untouched as a rollback copy. After Milvus is healthy, use **Inspect documents -> Re-index** for each document. This regenerates vectors with the active embedding provider and writes them to Milvus. Search reports an actionable error if SQLite has chunks but Milvus has fewer vectors than expected.

Do not delete `data/faiss/` until all documents have been re-indexed and semantic, keyword, and hybrid searches have been checked. The application no longer reads FAISS indexes after the backend switch.

## Search behavior

Milvus returns semantic top-k candidates. Hybrid mode also ranks SQLite text by query-token overlap and unions those keyword candidates with the Milvus results before applying the existing equal-weight score. Keyword mode remains entirely in SQLite. Collections are separated by embedding model and vector dimension; changing the embedding model still requires re-indexing every document.

Stop Milvus without deleting its data with:

```powershell
docker compose -f milvus-standalone-compose.yaml down
```
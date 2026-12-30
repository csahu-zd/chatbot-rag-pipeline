"""FastAPI entry point for the GenAI Learning Lab."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from time import perf_counter
from uuid import uuid4
import logging
import hmac
import hashlib
import os
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from threading import Lock
from starlette.concurrency import run_in_threadpool
import asyncio

from app.core.config import get_settings
from app.db.store import SQLiteStore
from app.db.vector_index import VectorIndexError
from app.embeddings.factory import create_embedding_provider
from app.ingestion.chunking import (
    fixed_chunks,
    iter_fixed_chunks,
    iter_paragraph_chunks,
    paragraph_chunks,
)
from app.ingestion.loader import extract_text, validate_extracted_text
from app.generation.rag import answer_question
from app.evaluation.metrics import precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k
from app.agents.mcp_tools import build_agent_mcp_server
from app.agents.workflow import run_agent_via_mcp
from app.providers.factory import create_chat_provider
from app.providers.base import ProviderError
from app.providers.ollama_client import ollama_status
from app.retrieval.rerank import TokenOverlapReranker

settings = get_settings()
agent_mcp_server = None


@asynccontextmanager
async def app_lifespan(_app):
    if agent_mcp_server is None:
        yield
    else:
        async with agent_mcp_server.session_manager.run():
            yield


app = FastAPI(title=settings.app_name, debug=settings.debug, lifespan=app_lifespan)
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
# Use Uvicorn's configured console logger so INFO-level upload events appear in
# the same terminal where the developer starts the server.
logger = logging.getLogger("uvicorn.error")
_UPLOAD_PROGRESS: dict[str, dict] = {}
_UPLOAD_PROGRESS_LOCK = Lock()


def _set_upload_progress(
    upload_id: str,
    stage: str,
    progress: int,
    *,
    status: str = "running",
    details: dict | None = None,
    error: str | None = None,
) -> None:
    now = perf_counter()
    stage_changed = False
    current_details: dict = {}
    with _UPLOAD_PROGRESS_LOCK:
        entry = _UPLOAD_PROGRESS.get(upload_id)
        if entry is None:
            entry = {
                "upload_id": upload_id,
                "status": "running",
                "stage": stage,
                "progress": 0,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "stage_timings_ms": {},
                "details": {},
                "_started_perf": now,
                "_stage_started_perf": now,
            }
            _UPLOAD_PROGRESS[upload_id] = entry
            stage_changed = True
        elif entry["stage"] != stage:
            stage_changed = True
            entry["stage_timings_ms"][entry["stage"]] = round(
                (now - entry["_stage_started_perf"]) * 1000, 2
            )
            entry["_stage_started_perf"] = now
        if details:
            entry["details"].update(details)
        current_details = dict(entry["details"])
        entry.update(
            {
                "status": status,
                "stage": stage,
                "progress": max(0, min(100, int(progress))),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_ms": round((now - entry["_started_perf"]) * 1000, 2),
                "stage_elapsed_ms": round((now - entry["_stage_started_perf"]) * 1000, 2),
            }
        )
        if error:
            entry["error"] = error
        if status in {"complete", "failed"}:
            entry["stage_timings_ms"][stage] = entry["stage_elapsed_ms"]
        while len(_UPLOAD_PROGRESS) > 100:
            oldest_id = next(iter(_UPLOAD_PROGRESS))
            if oldest_id == upload_id and len(_UPLOAD_PROGRESS) > 1:
                oldest_id = next(iter(list(_UPLOAD_PROGRESS)[1:]))
            _UPLOAD_PROGRESS.pop(oldest_id, None)
    if stage_changed and status == "running":
        logger.info(
            "document_upload_stage_started upload_id=%s stage=%s progress=%s",
            upload_id,
            stage,
            progress,
            extra={"upload_id": upload_id, "stage": stage, "progress": progress},
        )
    if details and ("batches_completed" in details or "pages_processed" in details):
        is_page_update = "pages_processed" in details
        completed = details.get("pages_processed" if is_page_update else "batches_completed", 0)
        total = current_details.get("pages_total" if is_page_update else "batches_total", 0)
        if not is_page_update or completed == 1 or completed % 25 == 0 or completed == total:
            logger.info(
                "document_upload_progress upload_id=%s stage=%s pages=%s/%s chunks=%s/%s batches=%s/%s progress=%s details=%s",
                upload_id,
                stage,
                current_details.get("pages_processed", "-"),
                current_details.get("pages_total", "-"),
                current_details.get("chunks_embedded", "-"),
                current_details.get("chunks_total", "-"),
                current_details.get("batches_completed", "-"),
                current_details.get("batches_total", "-"),
                progress,
                details.get("message", ""),
                extra={
                    "upload_id": upload_id,
                    "stage": stage,
                    "completed": completed,
                    "total": total,
                    "progress": progress,
                    "log_message": details.get("message", ""),
                },
            )
    if status in {"complete", "failed"}:
        logger.info(
            "document_upload_%s upload_id=%s stage=%s progress=%s error=%s",
            status,
            upload_id,
            stage,
            progress,
            error or "",
            extra={
                "upload_id": upload_id,
                "stage": stage,
                "progress": progress,
                "error": error,
            },
        )


def _get_upload_progress(upload_id: str) -> dict | None:
    with _UPLOAD_PROGRESS_LOCK:
        entry = _UPLOAD_PROGRESS.get(upload_id)
        if entry is None:
            return None
        return {key: value for key, value in entry.items() if not key.startswith("_")}


store = SQLiteStore()
embeddings = create_embedding_provider(settings)
agent_mcp_server = build_agent_mcp_server(
    lambda question, top_k: store.search(embeddings.embed(question), question, top_k, "hybrid", embedding_model=embeddings.model_id),
    store.get_document,
)
mcp_asgi_app = agent_mcp_server.streamable_http_app()


@app.exception_handler(VectorIndexError)
async def vector_index_error(_request, exc: VectorIndexError):
    return JSONResponse(
        status_code=503,
        content={
            "detail": {
                "error": "vector_db_unavailable",
                "message": str(exc),
                "action": "Check the Milvus server connection and re-index documents using the active embedding model.",
            }
        },
    )

@app.middleware("http")
async def optional_api_key(request, call_next):
    """A shared-key learning example; production should use managed identity."""
    public_paths = {"/health", "/ollama/status", "/", "/static/index.html"}
    if settings.api_key and request.url.path not in public_paths and not request.url.path.startswith("/static/"):
        supplied = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(supplied, settings.api_key):
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key"})
    return await call_next(request)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: str = Field(default="hybrid", pattern="^(semantic|keyword|hybrid)$")
    rerank: bool = False
    metadata_filter: dict[str, str] | None = None
    min_score: float = Field(default=0.01, ge=-1.0, le=1.0)


class EvaluationQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    relevant_document_ids: list[str] = Field(min_length=1)


class EvaluationRequest(BaseModel):
    questions: list[EvaluationQuestion] = Field(min_length=1, max_length=100)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: str = Field(default="hybrid", pattern="^(semantic|keyword|hybrid)$")


@app.get("/", include_in_schema=False)
def learning_ui() -> FileResponse:
    """Serve the small first-party learning UI; all operations still use API routes."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", tags=["system"])
def health() -> dict:
    """A lightweight liveness endpoint; it does not call external services."""
    if settings.provider == "openai":
        llm_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    elif settings.provider == "gemini_fallback":
        llm_model = f"{os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite')} (fallback: {os.getenv('HF_LOCAL_CHAT_MODEL', 'Qwen/Qwen3-1.7B')})"
    elif settings.provider == "huggingface":
        llm_model = os.getenv("HF_CHAT_MODEL", "openai/gpt-oss-20b:fastest")
    elif settings.provider == "hf_local":
        llm_model = os.getenv("HF_LOCAL_CHAT_MODEL", "Qwen/Qwen3-1.7B")
    elif settings.provider == "ollama":
        llm_model = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:1.7b")
    else:
        llm_model = "deterministic-local"
    indexed_models = sorted(store.list_embedding_models())
    return {"status": "ok", "environment": settings.environment, "llm_provider": settings.provider, "llm_model": llm_model, "embedding_provider": settings.embedding_provider, "embedding_model": embeddings.model_id, "embedding_dimensions": embeddings.dimensions, "indexed_embedding_models": indexed_models, "reindex_required": bool(set(indexed_models) - {embeddings.model_id}), "vector_index": store.vector_index_status()}


@app.get("/vectors/status", tags=["system"])
def vector_index_status() -> dict:
    """Show the configured vector database and collection counts."""
    return {**store.vector_index_status(), "metadata_store": "sqlite"}

@app.get("/ollama/status", tags=["system"])
def local_model_status() -> dict:
    """Explain local Ollama readiness without generating text or embeddings."""
    if settings.provider != "ollama" and settings.embedding_provider != "ollama":
        return {"enabled": False, "reachable": None, "ready": True, "next_steps": []}
    chat_model = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:1.7b") if settings.provider == "ollama" else None
    embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text") if settings.embedding_provider == "ollama" else None
    return ollama_status(chat_model, embedding_model)


@app.post("/documents/upload", tags=["documents"], status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    chunk_size: int = Form(700, ge=50, le=10000),
    overlap: int = Form(100, ge=0, le=9999),
    chunking: str = Form("fixed", pattern="^(fixed|paragraph)$"),
    upload_id: str = Form(""),
) -> dict:
    upload_id = upload_id.strip() or str(uuid4())
    if len(upload_id) > 80:
        raise HTTPException(422, "upload_id must be at most 80 characters")
    if overlap >= chunk_size:
        raise HTTPException(422, "overlap must be smaller than chunk_size")

    content = await file.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(
            413,
            detail={
                "error": "file_too_large",
                "stage": "receiving",
                "message": "File exceeds the 10 MiB upload limit",
                "upload_id": upload_id,
            },
        )
    filename = file.filename or "upload"
    content_type = file.content_type
    file_hash = hashlib.sha256(content).hexdigest()
    existing_id = await run_in_threadpool(
        store.find_document_by_metadata_hash, "file_sha256", file_hash
    )
    if existing_id:
        raise HTTPException( 
            400,
            detail={
                "error": "duplicate_document",
                "message": "This PDF has already been uploaded, chunked, and embedded",
                "document_id": existing_id,
            },
        )

    preprocessed_text: str | None = None
    if Path(filename).suffix.lower() == ".pdf":
        try:
            preprocessed_text = await run_in_threadpool(extract_text, filename, content)
            validate_extracted_text(preprocessed_text)
        except ValueError as exc:
            raise HTTPException(
                400,
                detail={
                    "error": "text_extraction_failed",
                    "stage": "validation",
                    "message": str(exc),
                    "upload_id": upload_id,
                },
            ) from exc
        text_hash = hashlib.sha256(preprocessed_text.encode("utf-8")).hexdigest()
        existing_id = await run_in_threadpool(
            store.find_document_by_metadata_hash, "sha256", text_hash
        )
        if existing_id:
            raise HTTPException(
                400,
                detail={
                    "error": "duplicate_document_text",
                    "message": "Document text already exists and will not be chunked or embedded again",
                    "document_id": existing_id,
                },
            )

    _set_upload_progress(
        upload_id,
        "queued",
        2,
        details={"filename": filename, "bytes_received": len(content), "message": "Upload queued"},
    )
    logger.info(
        "document_upload_bytes_received upload_id=%s document_name=%s bytes_received=%s",
        upload_id,
        filename,
        len(content),
        extra={"upload_id": upload_id, "document_name": filename, "bytes_received": len(content)},
    )
    background_tasks.add_task(
        _process_document_upload,
        upload_id,
        filename,
        content_type,
        content,
        chunk_size,
        overlap,
        chunking,
        preprocessed_text,
    )
    return {"upload_id": upload_id, "status": "queued"}


async def _process_document_upload(
    upload_id: str,
    filename: str,
    content_type: str | None,
    content: bytes,
    chunk_size: int,
    overlap: int,
    chunking: str,
    preprocessed_text: str | None = None,
) -> dict:
    """Run an upload job and publish its progress and result."""
    started = perf_counter()
    stage = "extracting"
    try:
        file_hash = hashlib.sha256(content).hexdigest()
        existing_id = await run_in_threadpool(
            store.find_document_by_metadata_hash, "file_sha256", file_hash
        )
        if existing_id:
            chunks = await run_in_threadpool(store.get_document_chunk_count, existing_id)
            _set_upload_progress(
                upload_id,
                "complete",
                100,
                status="complete",
                details={
                    "document_id": existing_id,
                    "duplicate": True,
                    "chunks": chunks,
                    "message": "Duplicate PDF skipped; it has already been chunked and embedded",
                },
            )
            return {
                "upload_id": upload_id,
                "document_id": existing_id,
                "filename": filename,
                "chunks": chunks,
                "duplicate": True,
            }

        _set_upload_progress(
            upload_id, stage, 10, details={"message": "Extracting selectable text from file"}
        )
        def report_pdf_progress(page_progress: dict) -> None:
            page_number = page_progress["pages_processed"]
            page_count = page_progress["pages_total"]
            extraction_progress = 10 + round(15 * page_number / page_count)
            _set_upload_progress(upload_id, stage, extraction_progress, details=page_progress)

        try:
            if preprocessed_text is not None:
                text = preprocessed_text
            else:
                text = await run_in_threadpool(
                    extract_text, filename, content, report_pdf_progress
                )
                validate_extracted_text(text)
        except ValueError as exc:
            raise HTTPException(
                400,
                detail={
                    "error": "text_extraction_failed",
                    "stage": stage,
                    "message": str(exc),
                    "upload_id": upload_id,
                },
            ) from exc
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        existing_id = await run_in_threadpool(
            store.find_document_by_metadata_hash, "sha256", text_hash
        )
        if existing_id:
            chunks = await run_in_threadpool(store.get_document_chunk_count, existing_id)
            _set_upload_progress(
                upload_id,
                "complete",
                100,
                status="complete",
                details={
                    "document_id": existing_id,
                    "duplicate": True,
                    "chunks": chunks,
                    "message": "Duplicate document text skipped; chunking and embedding were not repeated",
                },
            )
            return {
                "upload_id": upload_id,
                "document_id": existing_id,
                "filename": filename,
                "chunks": chunks,
                "duplicate": True,
            }
        _set_upload_progress(
            upload_id,
            stage,
            25,
            details={"characters_extracted": len(text), "message": "Text extraction complete"},
        )

        stage = "chunking"
        _set_upload_progress(
            upload_id, stage, 30, details={"message": "Splitting extracted text into chunks"}
        )
        chunk_iterator = (
            iter_fixed_chunks(text, chunk_size, overlap)
            if chunking == "fixed"
            else iter_paragraph_chunks(text, chunk_size)
        )
        first_piece = next(chunk_iterator, None)
        if first_piece is None:
            raise HTTPException(
                400,
                detail={
                    "error": "no_chunks_created",
                    "stage": stage,
                    "message": "No chunks were created from the extracted text",
                    "upload_id": upload_id,
                },
            )
        batch_size = 128
        stride = chunk_size - overlap if chunking == "fixed" else chunk_size
        estimated_chunks = max(1, (len(text) + stride - 1) // stride)
        total_batches = max(1, (estimated_chunks + batch_size - 1) // batch_size)
        chunks_embedded = 0
        batches_completed = 0
        stage = "embedding"
        _set_upload_progress(
            upload_id,
            stage,
            38,
            details={
                "embedding_model": embeddings.model_id,
                "embedding_dimensions": embeddings.dimensions,
                "chunks_total": estimated_chunks,
                "chunks_embedded": chunks_embedded,
                "batches_total": total_batches,
                "batches_completed": batches_completed,
                "chunk_size": chunk_size,
                "overlap": overlap,
                "strategy": chunking,
                "message": "Embedding and indexing chunks in bounded batches",
            },
        )

        def all_pieces():
            yield first_piece
            yield from chunk_iterator

        def embedded_batches():
            nonlocal chunks_embedded, batches_completed, stage
            chunk_batch: list[str] = []
            for piece in all_pieces():
                chunk_batch.append(piece)
                if len(chunk_batch) < batch_size:
                    continue
                yield embed_and_pair(chunk_batch)
                chunk_batch = []
            if chunk_batch:
                yield embed_and_pair(chunk_batch)

        def embed_and_pair(chunk_batch: list[str]) -> list[tuple[str, list[float]]]:
            nonlocal chunks_embedded, batches_completed, stage
            stage = "embedding"
            vectors = embeddings.embed_many(chunk_batch)
            if len(vectors) != len(chunk_batch):
                raise RuntimeError(
                    "Embedding provider returned a different number of vectors than input chunks"
                )
            chunks_embedded += len(chunk_batch)
            batches_completed += 1
            progress = 40 + round(45 * min(chunks_embedded / estimated_chunks, 1))
            _set_upload_progress(
                upload_id,
                stage,
                progress,
                details={
                    "chunks_embedded": chunks_embedded,
                    "batches_completed": batches_completed,
                    "message": f"Embedded {chunks_embedded} chunks; indexing batch {batches_completed}",
                },
            )
            stage = "indexing"
            _set_upload_progress(
                upload_id,
                stage,
                progress,
                details={"message": f"Saving batch {batches_completed}"},
            )
            return list(zip(chunk_batch, vectors))

        metadata = {
            "content_type": content_type,
            "file_sha256": file_hash,
            "chunk_size": chunk_size,
            "chunk_overlap": overlap,
            "chunking": chunking,
            "embedding_model": embeddings.model_id,
            "embedding_dimensions": embeddings.dimensions,
        }
        doc_id = await run_in_threadpool(
            store.add_document_batched,
            filename,
            text,
            metadata,
            embedded_batches(),
        )
        if chunks_embedded == 0:
            chunks_embedded = await run_in_threadpool(
                store.get_document_chunk_count, doc_id
            )
            batches_completed = (chunks_embedded + batch_size - 1) // batch_size
        stage = "indexing"
        _set_upload_progress(
            upload_id,
            stage,
            90,
            details={
                "chunks_total": chunks_embedded,
                "batches_total": batches_completed,
                "batches_completed": batches_completed,
                "message": "All chunk batches are indexed",
            },
        )
        elapsed_ms = round((perf_counter() - started) * 1000, 2)
        _set_upload_progress(
            upload_id,
            "complete",
            100,
            status="complete",
            details={"document_id": doc_id, "message": "Upload and indexing complete"},
        )
        logger.info(
            "document_upload_summary upload_id=%s document_id=%s chunks=%s characters=%s total_ms=%s",
            upload_id,
            doc_id,
            chunks_embedded,
            len(text),
            elapsed_ms,
            extra={
                "upload_id": upload_id,
                "document_id": doc_id,
                "document_name": filename,
                "characters": len(text),
                "chunks": chunks_embedded,
                "embedding_model": embeddings.model_id,
                "embedding_dimensions": embeddings.dimensions,
                "total_ms": elapsed_ms,
            },
        )
        progress = _get_upload_progress(upload_id) or {}
        return {
            "upload_id": upload_id,
            "document_id": doc_id,
            "filename": filename,
            "characters": len(text),
            "chunks": chunks_embedded,
            "embedding_model": embeddings.model_id,
            "embedding_dimensions": embeddings.dimensions,
            "parse_ms": elapsed_ms,
            "total_ms": elapsed_ms,
            "stage_timings_ms": progress.get("stage_timings_ms", {}),
        }
    except HTTPException as exc:
        detail = exc.detail
        message = detail.get("message", str(detail)) if isinstance(detail, dict) else str(detail)
        progress = _get_upload_progress(upload_id) or {}
        _set_upload_progress(
            upload_id,
            stage,
            progress.get("progress", 0),
            status="failed",
            error=message,
            details={"message": "Upload stopped at this stage"},
        )
        logger.warning(
            "document_upload_failed upload_id=%s stage=%s message=%s",
            upload_id,
            stage,
            message,
            extra={"upload_id": upload_id, "stage": stage},
        )
        return {}
    except ProviderError as exc:
        _set_upload_progress(
            upload_id,
            stage,
            (_get_upload_progress(upload_id) or {}).get("progress", 0),
            status="failed",
            error=str(exc),
        )
        return {}
    except VectorIndexError as exc:
        _set_upload_progress(
            upload_id,
            stage,
            (_get_upload_progress(upload_id) or {}).get("progress", 0),
            status="failed",
            error=str(exc),
        )
        return {}
    except Exception as exc:
        logger.error(
            "document_upload_failed upload_id=%s stage=%s error_type=%s message=%s",
            upload_id,
            stage,
            type(exc).__name__,
            str(exc)[:400],
            extra={"upload_id": upload_id, "stage": stage, "error_type": type(exc).__name__},
        )
        _set_upload_progress(
            upload_id,
            stage,
            (_get_upload_progress(upload_id) or {}).get("progress", 0),
            status="failed",
            error=f"{type(exc).__name__}: {str(exc)[:400]}",
        )
        return {}


@app.get("/documents/upload/{upload_id}/status", tags=["documents"])
def upload_status(upload_id: str) -> dict:
    """Return stage, progress, timings, and failure details for an upload."""
    progress = _get_upload_progress(upload_id)
    if progress is None:
        raise HTTPException(404, "Upload progress was not found or has expired")
    return progress

@app.get("/documents", tags=["documents"])
def list_documents() -> list[dict]:
    return store.list_documents()


@app.get("/documents/{document_id}", tags=["documents"])
def document_details(document_id: str) -> dict:
    result = store.get_document(document_id)
    if not result:
        raise HTTPException(404, "Document not found")
    return result


@app.delete("/documents/{document_id}", tags=["documents"])
def delete_document(document_id: str) -> dict[str, bool]:
    if not store.delete_document(document_id):
        raise HTTPException(404, "Document not found")
    return {"deleted": True}


@app.post("/documents/{document_id}/index", tags=["documents"])
def reindex_document(document_id: str) -> dict:
    doc = store.get_document(document_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    settings_for_doc = doc["metadata"]
    size = settings_for_doc.get("chunk_size", 700)
    overlap = settings_for_doc.get("chunk_overlap", 100)
    strategy = settings_for_doc.get("chunking", "fixed")
    pieces = fixed_chunks(doc["text"], size, overlap) if strategy == "fixed" else paragraph_chunks(doc["text"], size)
    try:
        vectors = embeddings.embed_many(pieces)
    except ProviderError as exc:
        raise HTTPException(502, str(exc)) from exc
    store.reindex_document(document_id, list(zip(pieces, vectors)), embeddings.model_id, embeddings.dimensions)
    return {"document_id": document_id, "chunks": len(pieces), "reindexed": True}


@app.post("/retrieval/search", tags=["retrieval"])
def search(request: QueryRequest) -> dict:
    started = perf_counter()
    ensure_embedding_compatibility()
    try:
        query_vector = embeddings.embed(request.question)
    except ProviderError as exc:
        raise HTTPException(502, str(exc)) from exc
    hits = store.search(query_vector, request.question, request.top_k, request.mode, request.metadata_filter, embeddings.model_id)
    if request.rerank:
        hits = TokenOverlapReranker().rerank(request.question, hits)
    return {"request_id": str(uuid4()), "mode": request.mode, "reranked": request.rerank, "embedding_model": embeddings.model_id, "embedding_dimensions": embeddings.dimensions, "results": hits, "retrieval_ms": round((perf_counter()-started)*1000, 2)}


@app.post("/rag/query", tags=["generation"])
def query(request: QueryRequest) -> dict:
    started = perf_counter()
    ensure_embedding_compatibility()
    embedding_started = perf_counter()
    try:
        query_vector = embeddings.embed(request.question)
    except ProviderError as exc:
        raise HTTPException(502, str(exc)) from exc
    embedding_ms = round((perf_counter()-embedding_started)*1000, 2)
    print(f"Embedding ms: {embedding_ms}")
    retrieval_started = perf_counter()
    hits = store.search(query_vector, request.question, request.top_k, request.mode, request.metadata_filter, embeddings.model_id)
    if request.rerank:
        hits = TokenOverlapReranker().rerank(request.question, hits)
    retrieval_ms = round((perf_counter()-retrieval_started)*1000, 2)
    print(f"Retrieval ms: {retrieval_ms}")
    generation_started = perf_counter()
    print(f"Generation ms: {generation_started}")
    try:
        provider = create_chat_provider(settings)
        result = answer_question(request.question, hits, min_score=request.min_score, provider=provider)
    except ProviderError as exc:
        raise HTTPException(502, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    generation_ms = round((perf_counter()-generation_started)*1000, 2)
    request_id = str(uuid4())
    store.record_history(request.question, result.answer, {"request_id": request_id, "source_ids": [hit["chunk_id"] for hit in result.sources]})
    total_ms = round((perf_counter()-started)*1000, 2)
    logger.info("rag_request_completed", extra={"request_id": request_id, "provider": settings.provider, "embedding_provider": embeddings.model_id, "retrieved_count": len(hits), "total_ms": total_ms})
    llm_model = provider.model if provider else "deterministic-local-sentence-selector"
    llm_invoked = bool(provider and result.sources)
    answer_mode = "llm" if llm_invoked else "no_evidence_abstention" if provider else "deterministic-local"
    return {"request_id": request_id, "answer": result.answer, "structured": result.structured.model_dump(), "sources": result.sources, "debug": {"prompt": result.prompt if settings.debug else None, "retrieved_count": len(hits), "llm_invoked": llm_invoked, "embedding_ms": embedding_ms, "retrieval_ms": retrieval_ms, "generation_ms": generation_ms, "total_ms": total_ms, "provider": settings.provider, "llm_model": llm_model, "embedding_provider": settings.embedding_provider, "embedding_model": embeddings.model_id, "embedding_dimensions": embeddings.dimensions, "answer_mode": answer_mode}}


@app.post("/rag/langchain-query", tags=["generation"])
def langchain_query(request: QueryRequest) -> dict:
    """Run the same RAG retrieval and configured chat model through LangChain runnables."""
    started = perf_counter()
    ensure_embedding_compatibility()
    measurements = {}

    def retrieve(inputs: dict) -> dict:
        embedding_started = perf_counter()
        try:
            query_vector = embeddings.embed(inputs["question"])
        except ProviderError:
            raise
        measurements["embedding_ms"] = round((perf_counter() - embedding_started) * 1000, 2)
        retrieval_started = perf_counter()
        hits = store.search(query_vector, inputs["question"], inputs["top_k"], inputs["mode"], request.metadata_filter, embeddings.model_id)
        if request.rerank:
            hits = TokenOverlapReranker().rerank(inputs["question"], hits)
        measurements["retrieval_ms"] = round((perf_counter() - retrieval_started) * 1000, 2)
        return {**inputs, "hits": hits, "min_score": request.min_score}

    try:
        from app.generation.langchain_rag import build_langchain_rag_chain
        provider = create_chat_provider(settings)
        result = build_langchain_rag_chain(retrieve, provider).invoke({
            "question": request.question, "top_k": request.top_k, "mode": request.mode,
        })
    except ProviderError as exc:
        raise HTTPException(502, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    generation_ms = max(0, round((perf_counter() - started) * 1000 - measurements.get("embedding_ms", 0) - measurements.get("retrieval_ms", 0), 2))
    request_id = str(uuid4())
    store.record_history(request.question, result["answer"], {"request_id": request_id, "source_ids": [hit["chunk_id"] for hit in result["sources"]], "framework": "langchain"})
    total_ms = round((perf_counter() - started) * 1000, 2)
    model = provider.model if provider else "none"
    return {
        "request_id": request_id,
        "answer": result["answer"],
        "structured": {"answer": result["answer"], "citation_ids": result["citation_ids"], "abstained": result["abstained"]},
        "sources": result["sources"],
        "debug": {
            "prompt": result["prompt"] if settings.debug else None,
            "retrieved_count": len(result["sources"]), "llm_invoked": bool(provider and result["sources"]),
            "embedding_ms": measurements.get("embedding_ms", 0), "retrieval_ms": measurements.get("retrieval_ms", 0),
            "generation_ms": generation_ms, "total_ms": total_ms, "provider": settings.provider,
            "llm_model": model, "embedding_provider": settings.embedding_provider,
            "embedding_model": embeddings.model_id, "embedding_dimensions": embeddings.dimensions,
            "answer_mode": (
                "langchain_llm"
                if provider and result["sources"]
                else "deterministic-local"
                if result["sources"]
                else "no_evidence_abstention"
            ),
        },
    }


@app.post("/rag/langgraph-query", tags=["generation"])
def langgraph_query(request: QueryRequest) -> dict:
    """Run question classification, retrieval, and grounded composition as a LangGraph."""
    started = perf_counter()
    measurements = {}

    def search(question: str) -> list[dict]:
        ensure_embedding_compatibility()
        embedding_started = perf_counter()
        query_vector = embeddings.embed(question)
        measurements["embedding_ms"] = round((perf_counter() - embedding_started) * 1000, 2)
        retrieval_started = perf_counter()
        hits = store.search(
            query_vector, question, request.top_k, request.mode,
            request.metadata_filter, embeddings.model_id,
        )
        if request.rerank:
            hits = TokenOverlapReranker().rerank(question, hits)
        measurements["retrieval_ms"] = round((perf_counter() - retrieval_started) * 1000, 2)
        return hits

    try:
        from app.generation.langgraph_rag import build_question_graph

        provider = create_chat_provider(settings)
        graph = build_question_graph(
            search, provider, request.min_score, agent_mcp_server
        )
        result = asyncio.run(
            graph.ainvoke({"question": request.question})
        )
    except ProviderError as exc:
        raise HTTPException(502, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    generation_ms = next(
        (step["duration_ms"] for step in result["steps"] if step["node"] == "compose"),
        0,
    )
    request_id = str(uuid4())
    store.record_history(
        request.question,
        result["answer"],
        {
            "request_id": request_id,
            "source_ids": [hit["chunk_id"] for hit in result["sources"]],
            "framework": "langgraph",
        },
    )
    return {
        "request_id": request_id,
        "answer": result["answer"],
        "structured": result["structured"],
        "sources": result["sources"],
        "steps": result["steps"],
        "debug": {
            "prompt": result.get("prompt") if settings.debug else None,
            "retrieved_count": len(result["sources"]),
            "llm_invoked": bool(provider and result["sources"]),
            "embedding_ms": measurements.get("embedding_ms", 0),
            "retrieval_ms": measurements.get("retrieval_ms", 0),
            "generation_ms": generation_ms,
            "total_ms": round((perf_counter() - started) * 1000, 2),
            "provider": settings.provider,
            "llm_model": provider.model if provider else "deterministic-local-sentence-selector",
            "embedding_model": embeddings.model_id,
            "answer_mode": "langgraph",
            "web_search_used": any(
                step["node"] == "web_search" for step in result["steps"]
            ),
        },
    }


@app.post("/evaluation/run", tags=["evaluation"])
def evaluate(request: EvaluationRequest) -> dict:
    ensure_embedding_compatibility()
    rows = []
    for item in request.questions:
        try:
            vector = embeddings.embed(item.question)
        except ProviderError as exc:
            raise HTTPException(502, str(exc)) from exc
        hits = store.search(vector, item.question, request.top_k, request.mode, embedding_model=embeddings.model_id)
        ranked = [hit["document_id"] for hit in hits]
        relevant = set(item.relevant_document_ids)
        rows.append({"question": item.question, "retrieved_document_ids": ranked, "relevant_document_ids": sorted(relevant), "metrics": {"precision_at_k": precision_at_k(ranked, relevant, request.top_k), "recall_at_k": recall_at_k(ranked, relevant, request.top_k), "mrr": reciprocal_rank(ranked, relevant), "ndcg_at_k": ndcg_at_k(ranked, relevant, request.top_k)}})
    names = ["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"]
    averages = {name: sum(row["metrics"][name] for row in rows) / len(rows) for name in names}
    config = {"top_k": request.top_k, "mode": request.mode, "question_count": len(rows)}
    result = {"config": config, "per_question": rows, "mean_metrics": averages}
    result["run_id"] = store.save_evaluation(config, result)
    return result


@app.get("/evaluation/runs", tags=["evaluation"])
def evaluation_runs() -> list[dict]:
    return store.list_evaluations()


@app.get("/history", tags=["system"])
def query_history(limit: int = 50) -> list[dict]:
    return store.list_history(max(1, min(limit, 200)))


@app.post("/agents/run", tags=["agents"])
async def agent(request: QueryRequest) -> dict:
    ensure_embedding_compatibility()
    try:
        state = await run_agent_via_mcp(
            request.question, agent_mcp_server, top_k=request.top_k
        )
    except ProviderError as exc:
        raise HTTPException(502, str(exc)) from exc
    return {"answer": state.answer, "steps": state.steps, "max_steps": state.max_steps}


def ensure_embedding_compatibility() -> None:
    """Never compare vectors from different embedding spaces or dimensions."""
    models = store.list_embedding_models()
    if models and models != {embeddings.model_id}:
        raise HTTPException(409, {"error": "embedding_model_mismatch", "indexed_models": sorted(models), "active_model": embeddings.model_id, "action": "Re-index all documents with the active embedding provider before searching."})


@app.get("/embeddings/status", tags=["system"])
def embedding_status() -> dict:
    return {"active_model": embeddings.model_id, "dimensions": embeddings.dimensions, "indexed_models": sorted(store.list_embedding_models()), "reindex_required": bool(store.list_embedding_models() - {embeddings.model_id})}


# Mount last so the MCP sub-application handles only paths not claimed by the API.
app.mount("/", mcp_asgi_app, name="mcp")







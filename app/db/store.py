"""SQLite metadata store plus Milvus vector search."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from itertools import chain
from typing import Any, Iterable, Iterator
from uuid import uuid4

from app.db.vector_index import VectorIndex, VectorIndexError, create_vector_index


_DEFAULT_MODEL = "hash-blake2b-v1:256"


class SQLiteStore:
    """SQLite owns records and text; Milvus owns vectors and nearest-neighbor search."""

    def __init__(self, path: str | None = None, vector_index: VectorIndex | None = None) -> None:
        configured_path = path or os.getenv("DATABASE_PATH", "data/lab.sqlite3")
        self.path = configured_path
        database_path = Path(configured_path)
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self.vector_index = vector_index or create_vector_index()
        self._initialize_schema()
        self._migrate_legacy_vectors()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _create_chunks_table(db: sqlite3.Connection) -> None:
        db.execute(
            """CREATE TABLE IF NOT EXISTS chunks(
                vector_id INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL UNIQUE,
                document_id TEXT NOT NULL,
                text TEXT NOT NULL,
                metadata TEXT NOT NULL,
                FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
            )"""
        )
        db.execute("CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks(document_id)")

    def _initialize_schema(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents(
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, text TEXT NOT NULL, metadata TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS history(
                    id TEXT PRIMARY KEY, question TEXT NOT NULL, answer TEXT NOT NULL, metadata TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evaluation_runs(
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, config TEXT NOT NULL, results TEXT NOT NULL
                );
                """
            )
            tables = {row["name"] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "chunks" in tables:
                columns = {row["name"] for row in db.execute("PRAGMA table_info(chunks)")}
                if "vector" in columns and "chunks_legacy" not in tables:
                    backup_path = Path(self.path).with_suffix(".pre-faiss.sqlite3")
                    if not backup_path.exists():
                        with sqlite3.connect(backup_path) as backup:
                            db.backup(backup)
                    db.execute("ALTER TABLE chunks RENAME TO chunks_legacy")
                elif "faiss_id" in columns and "vector_id" not in columns:
                    db.execute("ALTER TABLE chunks RENAME COLUMN faiss_id TO vector_id")
            self._create_chunks_table(db)

    def _migrate_legacy_vectors(self) -> None:
        """Move legacy SQLite JSON vectors into Milvus, then remove the old vector column."""
        with self._connect() as db:
            tables = {row["name"] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "chunks_legacy" not in tables:
                return
            legacy_rows = db.execute(
                """SELECT old.id,old.document_id,old.text,old.metadata,old.vector,
                          docs.metadata AS document_metadata
                   FROM chunks_legacy old JOIN documents docs ON docs.id=old.document_id
                   ORDER BY old.rowid"""
            ).fetchall()
            grouped: dict[tuple[str, int], tuple[list[int], list[list[float]]]] = {}
            for row in legacy_rows:
                chunk_metadata = json.loads(row["metadata"] or "{}")
                document_metadata = json.loads(row["document_metadata"] or "{}")
                model_id = chunk_metadata.get(
                    "embedding_model", document_metadata.get("embedding_model", _DEFAULT_MODEL)
                )
                vector = json.loads(row["vector"] or "[]")
                dimensions = int(
                    chunk_metadata.get("embedding_dimensions")
                    or document_metadata.get("embedding_dimensions")
                    or len(vector)
                )
                migrated_metadata = {
                    **chunk_metadata,
                    "embedding_model": model_id,
                    "embedding_dimensions": dimensions,
                }
                existing = db.execute("SELECT vector_id FROM chunks WHERE id=?", (row["id"],)).fetchone()
                if existing:
                    vector_id = int(existing["vector_id"])
                else:
                    cursor = db.execute(
                        "INSERT INTO chunks(id,document_id,text,metadata) VALUES(?,?,?,?)",
                        (row["id"], row["document_id"], row["text"], json.dumps(migrated_metadata)),
                    )
                    vector_id = int(cursor.lastrowid)
                if len(vector) != dimensions:
                    raise VectorIndexError(
                        f"Cannot migrate legacy chunk {row['id']}: vector has {len(vector)} values; expected {dimensions}."
                    )
                ids, vectors = grouped.setdefault((model_id, dimensions), ([], []))
                ids.append(vector_id)
                vectors.append(vector)

        # Replacing identical IDs makes migration safe to retry after interruption.
        for (model_id, dimensions), (ids, vectors) in grouped.items():
            self.vector_index.add(model_id, dimensions, ids, vectors)

        with self._connect() as db:
            db.execute("DROP TABLE IF EXISTS chunks_legacy")

    @staticmethod
    def _insert_chunks(
        db: sqlite3.Connection,
        doc_id: str,
        name: str,
        metadata: dict[str, Any],
        pieces: list[tuple[str, list[float]]],
        start_index: int = 0,
    ) -> tuple[list[int], list[list[float]]]:
        model_id = metadata.get("embedding_model", _DEFAULT_MODEL)
        vector_ids: list[int] = []
        vectors: list[list[float]] = []
        for index, (piece, vector) in enumerate(pieces, start=start_index):
            dimensions = int(metadata.get("embedding_dimensions") or len(vector))
            if len(vector) != dimensions:
                raise VectorIndexError(
                    f"Chunk vector has {len(vector)} dimensions; configured model has {dimensions}."
                )
            chunk_id = f"{doc_id}:{index}"
            chunk_metadata = {
                **metadata,
                "embedding_model": model_id,
                "embedding_dimensions": dimensions,
                "document_name": name,
                "chunk_index": index,
            }
            cursor = db.execute(
                "INSERT INTO chunks(id,document_id,text,metadata) VALUES(?,?,?,?)",
                (chunk_id, doc_id, piece, json.dumps(chunk_metadata)),
            )
            vector_ids.append(int(cursor.lastrowid))
            vectors.append(vector)
        return vector_ids, vectors

    def _add_vectors(self, metadata: dict[str, Any], ids: list[int], vectors: list[list[float]]) -> None:
        if vectors:
            model_id = metadata.get("embedding_model", _DEFAULT_MODEL)
            dimensions = int(metadata.get("embedding_dimensions") or len(vectors[0]))
            self.vector_index.add(model_id, dimensions, ids, vectors)

    def _remove_records(self, records: list[dict[str, Any]]) -> None:
        grouped: dict[tuple[str, int], list[int]] = {}
        for record in records:
            grouped.setdefault(
                (record["embedding_model"], record["embedding_dimensions"]), []
                ).append(record["vector_id"])
        for (model_id, dimensions), ids in grouped.items():
            self.vector_index.remove(model_id, dimensions, ids)

    def get_vector_records(self, document_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT vector_id,metadata FROM chunks WHERE document_id=?", (document_id,)
            ).fetchall()
        return [
            {
                "vector_id": int(row["vector_id"]),
                "embedding_model": (metadata := json.loads(row["metadata"])).get(
                    "embedding_model", _DEFAULT_MODEL
                ),
                "embedding_dimensions": int(metadata.get("embedding_dimensions", 0)),
            }
            for row in rows
        ]

    def add_document(
        self, name: str, text: str, metadata: dict[str, Any], pieces: list[tuple[str, list[float]]]
    ) -> str:
        return self.add_document_batched(name, text, metadata, [pieces])

    def add_document_batched(
        self,
        name: str,
        text: str,
        metadata: dict[str, Any],
        batches: Iterable[list[tuple[str, list[float]]]],
    ) -> str:
        digest = hashlib.sha256(text.encode()).hexdigest()
        model_id = metadata.get("embedding_model", _DEFAULT_MODEL)
        old_vectors: list[dict[str, Any]] = []
        inserted_vectors: list[dict[str, Any]] = []
        try:
            with self._connect() as db:
                existing = db.execute(
                    "SELECT id,metadata FROM documents WHERE json_extract(metadata, '$.sha256')=?",
                    (digest,),
                ).fetchone()
                if existing:
                    doc_id = existing["id"]
                    previous = json.loads(existing["metadata"])
                    if previous.get("embedding_model", _DEFAULT_MODEL) == model_id:
                        return doc_id
                    old_vectors = self.get_vector_records(doc_id)

                batch_iterator = iter(batches)
                first_batch = next(batch_iterator, [])
                dimensions = int(
                    metadata.get("embedding_dimensions")
                    or (len(first_batch[0][1]) if first_batch else 0)
                )
                document_metadata = {
                    **metadata,
                    "embedding_model": model_id,
                    "embedding_dimensions": dimensions,
                    "sha256": digest,
                }
                if existing:
                    db.execute(
                        "UPDATE documents SET name=?,text=?,metadata=? WHERE id=?",
                        (name, text, json.dumps(document_metadata), doc_id),
                    )
                    db.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
                else:
                    doc_id = str(uuid4())
                    db.execute(
                        "INSERT INTO documents VALUES(?,?,?,?)",
                        (doc_id, name, text, json.dumps(document_metadata)),
                    )

                start_index = 0
                for batch in chain((first_batch,), batch_iterator):
                    ids, vectors = self._insert_chunks(
                        db, doc_id, name, document_metadata, batch, start_index
                    )
                    inserted_vectors.extend(
                        {
                            "vector_id": vector_id,
                            "embedding_model": model_id,
                            "embedding_dimensions": dimensions,
                        }
                        for vector_id in ids
                    )
                    self._add_vectors(document_metadata, ids, vectors)
                    start_index += len(batch)
        except Exception:
            self._remove_records(inserted_vectors)
            raise

        self._remove_records(old_vectors)
        return doc_id

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [
                dict(row) | {"metadata": json.loads(row["metadata"])}
                for row in db.execute("SELECT id,name,metadata FROM documents")
            ]

    def delete_document(self, document_id: str) -> bool:
        records = self.get_vector_records(document_id)
        with self._connect() as db:
            result = db.execute("DELETE FROM documents WHERE id=?", (document_id,))
            db.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
        if result.rowcount > 0:
            self._remove_records(records)
            return True
        return False

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
            return dict(row) | {"metadata": json.loads(row["metadata"])} if row else None

    def get_document_chunk_count(self, document_id: str) -> int:
        with self._connect() as db:
            row = db.execute(
                "SELECT COUNT(*) AS chunk_count FROM chunks WHERE document_id=?",
                (document_id,),
            ).fetchone()
        return int(row["chunk_count"])

    def find_document_by_metadata_hash(self, key: str, digest: str) -> str | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT id FROM documents WHERE json_extract(metadata, '$.' || ?) = ? LIMIT 1",
                (key, digest),
            ).fetchone()
        return str(row["id"]) if row else None

    def reindex_document(
        self,
        document_id: str,
        pieces: list[tuple[str, list[float]]],
        embedding_model: str,
        dimensions: int,
    ) -> bool:
        old_vectors = self.get_vector_records(document_id)
        new_metadata = {"embedding_model": embedding_model, "embedding_dimensions": dimensions}
        with self._connect() as db:
            row = db.execute(
                "SELECT name,metadata FROM documents WHERE id=?", (document_id,)
            ).fetchone()
            if not row:
                return False
            metadata = json.loads(row["metadata"])
            metadata.update(new_metadata)
            db.execute("UPDATE documents SET metadata=? WHERE id=?", (json.dumps(metadata), document_id))
            db.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
            ids, vectors = self._insert_chunks(db, document_id, row["name"], metadata, pieces)
            self._add_vectors(metadata, ids, vectors)
        self._remove_records(old_vectors)
        return True

    def list_embedding_models(self) -> set[str]:
        with self._connect() as db:
            rows = db.execute("SELECT metadata FROM documents").fetchall()
        return {
            json.loads(row["metadata"]).get("embedding_model", _DEFAULT_MODEL) for row in rows
        }

    def vector_index_status(self) -> dict:
        return self.vector_index.status()

    def search(
        self,
        query_vector: list[float],
        query: str,
        top_k: int = 5,
        mode: str = "semantic",
        metadata_filter: dict[str, Any] | None = None,
        embedding_model: str | None = None,
    ) -> list[dict[str, Any]]:
        terms = set(query.lower().split())
        with self._connect() as db:
            rows = db.execute(
                "SELECT c.vector_id,c.id,c.document_id,c.text,c.metadata,d.name "
                "FROM chunks c JOIN documents d ON d.id=c.document_id"
            ).fetchall()

        eligible_rows = []
        model_candidates = set()
        for row in rows:
            metadata = json.loads(row["metadata"])
            if int(metadata.get("embedding_dimensions", len(query_vector))) != len(query_vector):
                continue
            if metadata_filter and any(
                metadata.get(key) != value for key, value in metadata_filter.items()
            ):
                continue
            model = metadata.get("embedding_model", _DEFAULT_MODEL)
            model_candidates.add(model)
            eligible_rows.append((row, metadata, model))
        model_id = embedding_model or (
            next(iter(model_candidates)) if len(model_candidates) == 1 else None
        )
        if model_id:
            eligible_rows = [item for item in eligible_rows if item[2] == model_id]

        expected_count = len(eligible_rows)
        semantic_scores: dict[int, float] = {}
        if mode != "keyword" and expected_count:
            if model_id is None:
                raise VectorIndexError("Could not identify the active embedding model for this query.")
            stored_count = self.vector_index.count(model_id, len(query_vector))
            if stored_count < expected_count:
                raise VectorIndexError(
                    "Milvus is missing vectors for stored chunks. Start Milvus and re-index "
                    "documents with the active embedding model."
                )
            candidate_limit = min(16_384, expected_count, max(top_k * 8, 50))
            semantic_scores = self.vector_index.search(
                model_id, len(query_vector), query_vector, candidate_limit
            )

        scored_rows = []
        for row, metadata, _model in eligible_rows:
            tokens = set(row["text"].lower().split())
            keyword = len(terms & tokens) / max(1, len(terms))
            scored_rows.append((row, metadata, keyword))

        if mode == "keyword":
            candidate_rows = scored_rows
        elif mode == "semantic":
            candidate_rows = [
                item for item in scored_rows if int(item[0]["vector_id"]) in semantic_scores
            ]
        else:
            keyword_candidates = sorted(scored_rows, key=lambda item: item[2], reverse=True)[
                : min(16_384, max(top_k * 8, 50))
            ]
            candidate_ids = set(semantic_scores)
            candidate_ids.update(int(item[0]["vector_id"]) for item in keyword_candidates)
            candidate_rows = [
                item for item in scored_rows if int(item[0]["vector_id"]) in candidate_ids
            ]

        hits = []
        for row, metadata, keyword in candidate_rows:
            vector_id = int(row["vector_id"])
            semantic = semantic_scores.get(vector_id, 0.0)
            score = keyword if mode == "keyword" else (
                0.5 * semantic + 0.5 * keyword if mode == "hybrid" else semantic
            )
            hits.append(
                {
                    "chunk_id": row["id"],
                    "document_id": row["document_id"],
                    "document_name": row["name"],
                    "text": row["text"],
                    "metadata": metadata,
                    "semantic_score": semantic,
                    "keyword_score": keyword,
                    "score": score,
                }
            )
        return sorted(hits, key=lambda item: item["score"], reverse=True)[: max(1, min(top_k, 50))]

    def record_history(self, question: str, answer: str, metadata: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO history VALUES(?,?,?,?)",
                (str(uuid4()), question, answer, json.dumps(metadata)),
            )

    def save_evaluation(self, config: dict[str, Any], results: dict[str, Any]) -> str:
        from datetime import datetime, timezone

        run_id = str(uuid4())
        with self._connect() as db:
            db.execute(
                "INSERT INTO evaluation_runs VALUES(?,?,?,?)",
                (
                    run_id,
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(config),
                    json.dumps(results),
                ),
            )
        return run_id

    def list_evaluations(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [
                {
                    "id": row["id"],
                    "created_at": row["created_at"],
                    "config": json.loads(row["config"]),
                    "results": json.loads(row["results"]),
                }
                for row in db.execute("SELECT * FROM evaluation_runs ORDER BY created_at DESC")
            ]

    def list_history(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [
                {
                    "id": row["id"],
                    "question": row["question"],
                    "answer": row["answer"],
                    "metadata": json.loads(row["metadata"]),
                }
                for row in db.execute(
                    "SELECT * FROM history ORDER BY rowid DESC LIMIT ?", (limit,)
                )
            ]





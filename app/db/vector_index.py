"""Milvus vector storage with a small in-memory backend for tests."""

from __future__ import annotations

import hashlib
import os
import re
from threading import RLock
from typing import Protocol


class VectorIndexError(RuntimeError):
    """The configured vector database is unavailable or incompatible."""


class VectorIndex(Protocol):
    def add(self, model_id: str, dimensions: int, ids: list[int], vectors: list[list[float]]) -> None: ...

    def remove(self, model_id: str, dimensions: int, ids: list[int]) -> None: ...

    def count(self, model_id: str, dimensions: int) -> int: ...

    def search(
        self, model_id: str, dimensions: int, query: list[float], limit: int
    ) -> dict[int, float]: ...

    def status(self) -> dict: ...


class MilvusVectorIndex:
    """Store vectors in one Milvus collection per embedding model and dimension."""

    def __init__(
        self,
        uri: str | None = None,
        token: str | None = None,
        collection_prefix: str | None = None,
        client=None,
    ) -> None:
        self.uri = uri or os.getenv("MILVUS_URI", "http://127.0.0.1:19530")
        self.token = token if token is not None else os.getenv("MILVUS_TOKEN", "")
        self.collection_prefix = collection_prefix or os.getenv(
            "MILVUS_COLLECTION_PREFIX", "genai_chunks"
        )
        self._client = client
        self._lock = RLock()

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise VectorIndexError(
                f"PyMilvus import failed ({type(exc).__name__}: {exc}). Install it in the "
                "server's Python environment with: python -m pip install -e ."
            ) from exc
        try:
            self._client = MilvusClient(uri=self.uri, token=self.token or None)
        except Exception as exc:
            raise VectorIndexError(
                f"Could not connect to Milvus at {self.uri} ({type(exc).__name__}: {exc})."
            ) from exc
        return self._client

    def _collection_name(self, model_id: str, dimensions: int) -> str:
        prefix = self._normalized_prefix()
        signature = hashlib.sha256(f"{model_id}:{dimensions}".encode()).hexdigest()[:16]
        return f"{prefix}_{signature}"

    def _normalized_prefix(self) -> str:
        prefix = re.sub(r"[^a-zA-Z0-9_]", "_", self.collection_prefix).strip("_")
        prefix = prefix or "genai_chunks"
        return prefix if prefix[0].isalpha() else f"g_{prefix}"

    def _ensure_collection(self, model_id: str, dimensions: int) -> str:
        client = self._get_client()
        collection_name = self._collection_name(model_id, dimensions)
        try:
            if not client.has_collection(collection_name=collection_name):
                client.create_collection(
                    collection_name=collection_name,
                    dimension=dimensions,
                    primary_field_name="vector_id",
                    vector_field_name="vector",
                    metric_type="IP",
                    auto_id=False,
                )
        except Exception as exc:
            raise VectorIndexError(
                f"Could not prepare Milvus collection {collection_name} "
                f"({type(exc).__name__}: {exc})."
            ) from exc
        return collection_name

    def add(self, model_id: str, dimensions: int, ids: list[int], vectors: list[list[float]]) -> None:
        if not ids:
            return
        if len(ids) != len(vectors) or any(len(vector) != dimensions for vector in vectors):
            raise VectorIndexError("Vector count or dimensions do not match the Milvus collection.")
        with self._lock:
            collection_name = self._ensure_collection(model_id, dimensions)
            data = [
                {"vector_id": vector_id, "vector": vector}
                for vector_id, vector in zip(ids, vectors)
            ]
            try:
                self._get_client().upsert(collection_name=collection_name, data=data)
            except Exception as exc:
                raise VectorIndexError(
                    f"Could not write vectors to Milvus collection {collection_name} "
                    f"({type(exc).__name__}: {exc})."
                ) from exc

    def remove(self, model_id: str, dimensions: int, ids: list[int]) -> None:
        if not ids:
            return
        with self._lock:
            client = self._get_client()
            collection_name = self._collection_name(model_id, dimensions)
            try:
                if client.has_collection(collection_name=collection_name):
                    client.delete(collection_name=collection_name, ids=ids)
            except Exception as exc:
                raise VectorIndexError(
                    f"Could not delete vectors from Milvus collection {collection_name} "
                    f"({type(exc).__name__}: {exc})."
                ) from exc

    def count(self, model_id: str, dimensions: int) -> int:
        client = self._get_client()
        collection_name = self._collection_name(model_id, dimensions)
        try:
            if not client.has_collection(collection_name=collection_name):
                return 0
            stats = client.get_collection_stats(collection_name=collection_name)
            return int(stats.get("row_count", 0))
        except Exception as exc:
            raise VectorIndexError(
                f"Could not read Milvus collection {collection_name} "
                f"({type(exc).__name__}: {exc})."
            ) from exc

    def search(
        self, model_id: str, dimensions: int, query: list[float], limit: int
    ) -> dict[int, float]:
        if len(query) != dimensions:
            raise VectorIndexError(
                f"Query vector has {len(query)} dimensions, but {model_id} expects {dimensions}."
            )
        client = self._get_client()
        collection_name = self._collection_name(model_id, dimensions)
        try:
            if not client.has_collection(collection_name=collection_name):
                return {}
            result = client.search(
                collection_name=collection_name,
                data=[query],
                limit=max(1, min(limit, 16_384)),
                output_fields=["vector_id"],
            )
            hits = result[0] if result else []
            scores = {}
            for hit in hits:
                entity = hit.get("entity")
                vector_id = hit.get("id", hit.get("vector_id"))
                if vector_id is None and isinstance(entity, dict):
                    vector_id = entity.get("vector_id")
                if vector_id is None:
                    raise VectorIndexError(
                        "Milvus search returned a result without the vector_id primary key."
                    )
                distance = hit.get("distance", hit.get("score"))
                if distance is None:
                    raise VectorIndexError("Milvus search returned a result without a score.")
                scores[int(vector_id)] = float(distance)
            return scores
        except VectorIndexError:
            raise
        except Exception as exc:
            raise VectorIndexError(
                f"Milvus search failed for collection {collection_name} "
                f"({type(exc).__name__}: {exc})."
            ) from exc

    def status(self) -> dict:
        client = self._get_client()
        try:
            collections = [
                name
                for name in client.list_collections()
                if name.startswith(f"{self._normalized_prefix()}_")
            ]
            indexes = [
                {"collection": name, "vectors": int(client.get_collection_stats(collection_name=name).get("row_count", 0))}
                for name in sorted(collections)
            ]
            return {"backend": "milvus", "uri": self.uri, "collections": indexes}
        except Exception as exc:
            raise VectorIndexError(
                f"Could not read Milvus status at {self.uri} ({type(exc).__name__}: {exc})."
            ) from exc


class InMemoryVectorIndex:
    """Deterministic vector backend used by the offline test suite."""

    def __init__(self) -> None:
        self._vectors: dict[tuple[str, int], dict[int, list[float]]] = {}
        self._lock = RLock()

    def add(self, model_id: str, dimensions: int, ids: list[int], vectors: list[list[float]]) -> None:
        if len(ids) != len(vectors) or any(len(vector) != dimensions for vector in vectors):
            raise VectorIndexError("Vector count or dimensions do not match the in-memory index.")
        with self._lock:
            collection = self._vectors.setdefault((model_id, dimensions), {})
            collection.update({vector_id: vector for vector_id, vector in zip(ids, vectors)})

    def remove(self, model_id: str, dimensions: int, ids: list[int]) -> None:
        with self._lock:
            collection = self._vectors.get((model_id, dimensions), {})
            for vector_id in ids:
                collection.pop(vector_id, None)

    def count(self, model_id: str, dimensions: int) -> int:
        return len(self._vectors.get((model_id, dimensions), {}))

    def search(
        self, model_id: str, dimensions: int, query: list[float], limit: int
    ) -> dict[int, float]:
        if len(query) != dimensions:
            raise VectorIndexError(
                f"Query vector has {len(query)} dimensions, but {model_id} expects {dimensions}."
            )
        with self._lock:
            scores = {
                vector_id: sum(left * right for left, right in zip(query, vector))
                for vector_id, vector in self._vectors.get((model_id, dimensions), {}).items()
            }
        return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit])

    def status(self) -> dict:
        return {
            "backend": "memory",
            "collections": [
                {"embedding_model": model, "dimensions": dimensions, "vectors": len(vectors)}
                for (model, dimensions), vectors in sorted(self._vectors.items())
            ],
        }


def create_vector_index() -> VectorIndex:
    backend = os.getenv("VECTOR_DB_BACKEND", "milvus").strip().lower()
    if backend == "milvus":
        return MilvusVectorIndex()
    if backend == "memory":
        return InMemoryVectorIndex()
    raise ValueError("VECTOR_DB_BACKEND must be 'milvus' or 'memory'.")
import pytest
import sqlite3

from app.db.store import SQLiteStore
from app.db.vector_index import InMemoryVectorIndex, MilvusVectorIndex, VectorIndexError


class FakeMilvusClient:
    def __init__(self):
        self.collections = {}

    def has_collection(self, *, collection_name):
        return collection_name in self.collections

    def create_collection(self, *, collection_name, **_kwargs):
        self.collections[collection_name] = {}

    def upsert(self, *, collection_name, data):
        collection = self.collections[collection_name]
        for entity in data:
            collection[entity["vector_id"]] = entity["vector"]

    def delete(self, *, collection_name, ids):
        collection = self.collections[collection_name]
        for vector_id in ids:
            collection.pop(vector_id, None)

    def get_collection_stats(self, *, collection_name):
        return {"row_count": len(self.collections[collection_name])}

    def search(self, *, collection_name, data, limit, output_fields):
        assert output_fields == ["vector_id"]
        query = data[0]
        scores = [
            (vector_id, sum(left * right for left, right in zip(query, vector)))
            for vector_id, vector in self.collections[collection_name].items()
        ]
        scores.sort(key=lambda result: result[1], reverse=True)
        return [[{"id": vector_id, "distance": score} for vector_id, score in scores[:limit]]]

    def list_collections(self):
        return list(self.collections)


def test_milvus_adapter_upserts_searches_deletes_and_reports_status() -> None:
    client = FakeMilvusClient()
    index = MilvusVectorIndex(
        uri="http://milvus.test:19530",
        collection_prefix="test_vectors",
        client=client,
    )
    index.add("test-embedding", 2, [10, 11], [[1.0, 0.0], [0.0, 1.0]])

    assert index.count("test-embedding", 2) == 2
    assert index.search("test-embedding", 2, [0.9, 0.1], 1) == {10: pytest.approx(0.9)}

    index.remove("test-embedding", 2, [10])

    assert index.count("test-embedding", 2) == 1
    assert index.status()["backend"] == "milvus"
    assert index.status()["collections"][0]["vectors"] == 1


def test_milvus_adapter_reads_named_primary_key_from_entity() -> None:
    class NamedPrimaryKeyClient(FakeMilvusClient):
        def search(self, *, collection_name, data, limit, output_fields):
            results = super().search(
                collection_name=collection_name,
                data=data,
                limit=limit,
                output_fields=output_fields,
            )
            return [
                [
                    {
                        "entity": {"vector_id": hit["id"]},
                        "distance": hit["distance"],
                    }
                    for hit in hits
                ]
                for hits in results
            ]

    client = NamedPrimaryKeyClient()
    index = MilvusVectorIndex(
        uri="http://milvus.test:19530",
        collection_prefix="test_vectors",
        client=client,
    )
    index.add("test-embedding", 2, [10], [[1.0, 0.0]])

    assert index.search("test-embedding", 2, [0.9, 0.1], 1) == {
        10: pytest.approx(0.9)
    }


def test_store_reports_milvus_missing_vectors(tmp_path) -> None:
    index = InMemoryVectorIndex()
    store = SQLiteStore(str(tmp_path / "missing-vectors.sqlite3"), vector_index=index)
    store.add_document(
        "notes.md",
        "Milvus stores embeddings.",
        {"embedding_model": "test-embedding", "embedding_dimensions": 2},
        [("Milvus stores embeddings.", [1.0, 0.0])],
    )
    index.remove("test-embedding", 2, [1])

    with pytest.raises(VectorIndexError, match="Milvus is missing vectors"):
        store.search([1.0, 0.0], "Milvus embeddings", embedding_model="test-embedding")


def test_store_migrates_legacy_faiss_id_column(tmp_path) -> None:
    database_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database_path) as db:
        db.executescript(
            """
            CREATE TABLE documents(id TEXT PRIMARY KEY, name TEXT NOT NULL, text TEXT NOT NULL, metadata TEXT NOT NULL);
            CREATE TABLE chunks(faiss_id INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE,
                document_id TEXT NOT NULL, text TEXT NOT NULL, metadata TEXT NOT NULL);
            INSERT INTO documents VALUES('doc-1', 'legacy.md', 'legacy text', '{}');
            INSERT INTO chunks(faiss_id, id, document_id, text, metadata)
                VALUES(17, 'doc-1:0', 'doc-1', 'legacy text', '{}');
            """
        )

    SQLiteStore(str(database_path), vector_index=InMemoryVectorIndex())
    with sqlite3.connect(database_path) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(chunks)")}
        record = db.execute("SELECT vector_id,id FROM chunks").fetchone()

    assert "vector_id" in columns
    assert "faiss_id" not in columns
    assert record == (17, "doc-1:0")
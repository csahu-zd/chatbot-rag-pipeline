from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_reports_service_status() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["llm_provider"] == "mock"
    assert data["embedding_provider"] == "hash"
    assert data["embedding_model"] == "hash-blake2b-v1:256"
    assert data["embedding_dimensions"] == 256


def test_learning_ui_is_served() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "GenAI Learning Lab" in response.text
    assert "POST /rag/query" in response.text
    assert "Active model configuration" in response.text
    assert "deterministic local sentence selection" in response.text


def test_query_rejects_invalid_top_k() -> None:
    response = client.post("/rag/query", json={"question": "test", "top_k": 0})

    assert response.status_code == 422


def test_upload_search_query_evaluation_and_delete_flow() -> None:
    upload = client.post("/documents/upload", files={"file": ("test-learning.md", b"RAG uses retrieved evidence to ground answers.", "text/markdown")})
    assert upload.status_code == 202
    upload_state = client.get(
        f"/documents/upload/{upload.json()['upload_id']}/status"
    ).json()
    document_id = upload_state["details"]["document_id"]
    assert upload_state["details"]["embedding_model"] == "hash-blake2b-v1:256"

    search = client.post("/retrieval/search", json={"question": "How does RAG ground answers?", "mode": "keyword"})
    assert search.status_code == 200
    assert search.json()["results"][0]["document_id"] == document_id

    answer = client.post("/rag/query", json={"question": "How does RAG ground answers?", "mode": "keyword"})
    assert answer.status_code == 200
    assert answer.json()["sources"][0]["document_id"] == document_id
    assert answer.json()["debug"]["answer_mode"] == "deterministic-local"
    assert answer.json()["debug"]["llm_invoked"] is False
    assert answer.json()["debug"]["embedding_model"] == "hash-blake2b-v1:256"

    evaluation = client.post("/evaluation/run", json={"questions": [{"question": "RAG evidence", "relevant_document_ids": [document_id]}], "mode": "keyword"})
    assert evaluation.status_code == 200
    assert evaluation.json()["mean_metrics"]["recall_at_k"] == 1.0
    assert client.get("/evaluation/runs").json()
    assert client.get("/history").json()
    assert client.post(f"/documents/{document_id}/index").json()["reindexed"]
    assert client.delete(f"/documents/{document_id}").json() == {"deleted": True}


def test_upload_embeds_and_indexes_multiple_batches() -> None:
    content = "0123456789" * 1300
    upload = client.post(
        "/documents/upload",
        files={"file": ("batched-upload.md", content.encode(), "text/markdown")},
        data={"chunk_size": "50", "overlap": "0", "chunking": "fixed"},
    )

    assert upload.status_code == 202
    result = upload.json()
    status = client.get(f"/documents/upload/{result['upload_id']}/status").json()
    assert status["status"] == "complete"
    assert status["details"]["chunks_total"] == 260
    assert status["details"]["batches_completed"] == 3
    document_id = status["details"]["document_id"]
    assert client.delete(f"/documents/{document_id}").json() == {"deleted": True}


def test_optional_api_key_middleware(monkeypatch) -> None:
    import app.main as main

    monkeypatch.setattr(main, "settings", main.settings.__class__(api_key="classroom-secret"))
    assert client.get("/documents").status_code == 401
    assert client.get("/health").status_code == 200
    assert client.get("/documents", headers={"X-API-Key": "classroom-secret"}).status_code == 200


def test_search_rejects_mixed_embedding_models() -> None:
    import app.main as main

    doc_id = main.store.add_document(
        "model-mismatch.md",
        "unique embedding model migration test content",
        {"embedding_model": "openai:test-model:3", "embedding_dimensions": 3},
        [("unique embedding model migration test content", [0.1, 0.2, 0.3])],
    )
    try:
        response = client.post("/retrieval/search", json={"question": "embedding migration"})
        assert response.status_code == 409
        assert response.json()["detail"]["error"] == "embedding_model_mismatch"
    finally:
        main.store.delete_document(doc_id)

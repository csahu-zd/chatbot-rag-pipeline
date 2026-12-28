import re

import pytest

from app.agents.workflow import run_agent, safe_calculate
from app.db.store import SQLiteStore
from app.embeddings.local import HashEmbeddingProvider, cosine_similarity
from app.embeddings.openai import OpenAIEmbeddingProvider
from app.embeddings.huggingface import HuggingFaceEmbeddingProvider
from app.evaluation.metrics import answer_relevancy_proxy, context_precision, context_recall, faithfulness_proxy, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank, token_f1
from app.generation.rag import UNKNOWN, answer_question
from app.ingestion.chunking import (
    fixed_chunks,
    iter_fixed_chunks,
    iter_paragraph_chunks,
    paragraph_chunks,
)
from app.ingestion.loader import clean_pdf_text, extract_text, validate_extracted_text
from app.generation.prompts import compare_variants
from app.retrieval.rerank import TokenOverlapReranker
from app.providers.huggingface_chat import HuggingFaceChatProvider
from app.providers.ollama_chat import OllamaChatProvider
from app.embeddings.ollama import OllamaEmbeddingProvider


def test_chunking_overlap_and_paragraph_boundaries() -> None:
    chunks = fixed_chunks("abcdefghij", size=6, overlap=2)
    assert chunks == ["abcdef", "efghij"]
    assert list(iter_fixed_chunks("abcdefghij", size=6, overlap=2)) == chunks
    assert paragraph_chunks("first\n\nsecond", size=20) == ["first\n\nsecond"]
    assert list(iter_paragraph_chunks("first\n\nsecond", size=20)) == ["first\n\nsecond"]


def test_fixed_chunk_iterator_normalizes_whitespace_across_blocks() -> None:
    text = "x" * 65534 + " \t " + "y" * 20
    clean = re.sub(r"\s+", " ", text).strip()
    expected = []
    start = 0
    while start < len(clean):
        expected.append(clean[start : start + 6])
        if start + 6 >= len(clean):
            break
        start += 4

    assert list(iter_fixed_chunks(text, size=6, overlap=2)) == expected


def test_text_extraction_normalizes_markdown() -> None:
    assert extract_text("lesson.md", b"A\t  title\r\n") == "A title"


def test_pdf_text_is_cleaned_and_validated_before_chunking() -> None:
    cleaned = clean_pdf_text("Retrieval-\naugmented  generation\n\nSecond paragraph")
    assert cleaned == "Retrievalaugmented generation\n\nSecond paragraph"
    validate_extracted_text(cleaned)
    with pytest.raises(ValueError, match="too short"):
        validate_extracted_text("short")


def test_hash_embeddings_are_normalized_and_compatible() -> None:
    provider = HashEmbeddingProvider(32)
    vector = provider.embed("RAG retrieval")
    assert len(vector) == 32
    assert abs(cosine_similarity(vector, vector) - 1) < 1e-9


def test_openai_embedding_adapter_batches_and_orders_vectors(monkeypatch) -> None:
    import sys
    from types import SimpleNamespace

    class FakeEmbeddings:
        def create(self, *, model, input, dimensions):
            assert model == "text-embedding-3-small"
            assert dimensions == 3
            data = [SimpleNamespace(index=1, embedding=[0.0, 1.0, 0.0]), SimpleNamespace(index=0, embedding=[1.0, 0.0, 0.0])]
            return SimpleNamespace(data=data)

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_: SimpleNamespace(embeddings=FakeEmbeddings())))
    provider = OpenAIEmbeddingProvider(dimensions=3)
    assert provider.embed_many(["first", "second"]) == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert provider.model_id == "openai:text-embedding-3-small:3"


def test_huggingface_chat_adapter_uses_router_and_configured_model(monkeypatch) -> None:
    import sys
    from types import SimpleNamespace

    calls = {}

    class FakeCompletions:
        def create(self, **kwargs):
            calls.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Answer from HF"))])

    class FakeOpenAI:
        def __init__(self, **kwargs):
            calls["client"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setenv("HF_TOKEN", "fake-token-not-used")
    monkeypatch.setenv("HF_CHAT_MODEL", "org/model:fastest")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    provider = HuggingFaceChatProvider()

    assert provider.answer("grounded prompt") == "Answer from HF"
    assert calls["client"]["base_url"] == "https://router.huggingface.co/v1"
    assert calls["client"]["api_key"] == "fake-token-not-used"
    assert calls["model"] == "org/model:fastest"
    assert calls["messages"][0]["content"] == "grounded prompt"


def test_huggingface_embedding_adapter_batches_and_normalizes(monkeypatch) -> None:
    import sys
    from types import SimpleNamespace

    class FakeInferenceClient:
        def __init__(self, *, provider, token):
            assert provider == "hf-inference"
            assert token == "fake-token-not-used"

        def feature_extraction(self, texts, *, model):
            assert model == "BAAI/bge-base-en-v1.5"
            return [[3.0, 4.0], [0.0, 2.0]]

    monkeypatch.setenv("HF_TOKEN", "fake-token-not-used")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(InferenceClient=FakeInferenceClient))
    provider = HuggingFaceEmbeddingProvider(dimensions=2)

    vectors = provider.embed_many(["first passage", "second passage"])
    assert vectors == [[0.6, 0.8], [0.0, 1.0]]
    assert provider.model_id == "huggingface:BAAI/bge-base-en-v1.5:2"


def test_ollama_embedding_adapter_uses_local_document_and_query_prefixes(monkeypatch) -> None:
    import json
    import app.providers.ollama_client as ollama_client

    calls = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"embeddings": [[3.0, 4.0, 0.0]]}).encode()

    def fake_urlopen(request, timeout):
        calls.append((request.full_url, json.loads(request.data), timeout))
        return FakeResponse()

    monkeypatch.setattr(ollama_client, "urlopen", fake_urlopen)
    provider = OllamaEmbeddingProvider(model="nomic-embed-text", dimensions=3)

    assert provider.embed_many(["a passage"]) == [[0.6, 0.8, 0.0]]
    assert provider.embed("a question") == [0.6, 0.8, 0.0]
    assert calls[0][0] == "http://127.0.0.1:11434/api/embed"
    assert calls[0][1]["input"] == ["search_document: a passage"]
    assert calls[1][1]["input"] == ["search_query: a question"]


def test_ollama_chat_adapter_posts_to_local_service(monkeypatch) -> None:
    import json
    import app.providers.ollama_client as ollama_client

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"message": {"content": "Answer from local model"}}).encode()

    calls = []

    def fake_urlopen(request, timeout):
        calls.append((request.full_url, json.loads(request.data), timeout))
        return FakeResponse()

    monkeypatch.setattr(ollama_client, "urlopen", fake_urlopen)
    provider = OllamaChatProvider(model="qwen3:1.7b")

    assert provider.answer("Use only the evidence.") == "Answer from local model"
    assert calls[0][0] == "http://127.0.0.1:11434/api/chat"
    assert calls[0][1]["model"] == "qwen3:1.7b"
    assert calls[0][1]["stream"] is False


def test_ollama_status_explains_when_local_service_is_unavailable(monkeypatch) -> None:
    from urllib.error import URLError
    import app.providers.ollama_client as ollama_client

    def unavailable(request, timeout):
        raise URLError("connection refused")

    monkeypatch.setattr(ollama_client, "urlopen", unavailable)
    status = ollama_client.ollama_status("qwen3:1.7b", "nomic-embed-text")

    assert status["reachable"] is False
    assert status["ready"] is False
    assert status["required_models"] == ["qwen3:1.7b", "nomic-embed-text"]
    assert any("winget install" in step for step in status["next_steps"])


def test_sqlite_document_add_search_and_delete(tmp_path) -> None:
    store = SQLiteStore(str(tmp_path / "test.sqlite3"))
    provider = HashEmbeddingProvider()
    doc_id = store.add_document("notes.md", "SQLite stores indexed notes", {}, [("SQLite stores indexed notes", provider.embed("SQLite stores indexed notes"))])
    hits = store.search(provider.embed("SQLite indexed notes"), "SQLite indexed notes", mode="hybrid")
    assert hits[0]["document_id"] == doc_id
    assert hits[0]["metadata"]["chunk_index"] == 0
    assert store.delete_document(doc_id)
    assert store.search(provider.embed("SQLite"), "SQLite") == []


def test_sqlite_document_adds_embedding_batches_incrementally(tmp_path) -> None:
    store = SQLiteStore(str(tmp_path / "batched.sqlite3"))
    provider = HashEmbeddingProvider()
    batches = [
        [("first indexed batch", provider.embed("first indexed batch"))],
        [("second indexed batch", provider.embed("second indexed batch"))],
    ]

    doc_id = store.add_document_batched(
        "batched.md",
        "first indexed batch\nsecond indexed batch",
        {},
        batches,
    )

    document = store.get_document(doc_id)
    assert document is not None
    hits = store.search(provider.embed("second indexed batch"), "second indexed batch")
    assert [hit["metadata"]["chunk_index"] for hit in hits] == [1, 0]
    assert all(hit["document_id"] == doc_id for hit in hits)


def test_sqlite_detects_and_updates_embedding_model(tmp_path) -> None:
    store = SQLiteStore(str(tmp_path / "models.sqlite3"))
    doc_id = store.add_document("migration.md", "embedding migration", {"embedding_model": "hash-blake2b-v1:256"}, [("embedding migration", [0.1, 0.2])])
    assert store.list_embedding_models() == {"hash-blake2b-v1:256"}
    assert store.reindex_document(doc_id, [("embedding migration", [0.3, 0.4, 0.5])], "openai:text-embedding-3-small:3", 3)
    assert store.list_embedding_models() == {"openai:text-embedding-3-small:3"}


def test_retrieval_metrics_examples() -> None:
    ranked, relevant = ["a", "b", "c"], {"a", "c"}
    assert precision_at_k(ranked, relevant, 3) == 2 / 3
    assert recall_at_k(ranked, relevant, 3) == 1
    assert reciprocal_rank(["x", "a"], relevant) == 0.5
    assert 0 < ndcg_at_k(ranked, relevant, 3) <= 1
    assert context_precision(ranked, relevant) == 2 / 3
    assert context_recall(ranked, relevant) == 1
    assert token_f1("RAG uses evidence", "RAG uses context") > 0
    assert answer_relevancy_proxy("RAG evidence", "Evidence for RAG") == 1
    assert faithfulness_proxy("RAG uses evidence", ["RAG evidence supports answers"]) > 0


def test_rag_refuses_without_evidence_and_cites_supported_chunks() -> None:
    assert answer_question("what?", []).answer == UNKNOWN
    hit = {"score": 0.8, "chunk_id": "doc:0", "text": "RAG retrieves evidence for answers."}
    result = answer_question("What does RAG retrieve?", [hit])
    assert result.answer != UNKNOWN
    assert result.sources == [hit]
    assert "[doc:0]" in result.prompt


def test_langchain_rag_uses_deterministic_answer_without_chat_provider() -> None:
    pytest.importorskip("langchain_core")
    from app.generation.langchain_rag import build_langchain_rag_chain

    hit = {"score": 0.8, "chunk_id": "doc:0", "text": "RAG retrieves evidence for answers."}

    def retrieve(inputs):
        return {**inputs, "hits": [hit], "min_score": 0.01}

    result = build_langchain_rag_chain(retrieve, provider=None).invoke({"question": "What does RAG retrieve?"})

    assert result["answer"] == "RAG retrieves evidence for answers."
    assert result["sources"] == [hit]
    assert result["citation_ids"] == ["doc:0"]
    assert result["abstained"] is False


def test_langgraph_import_error_reports_underlying_cause(monkeypatch) -> None:
    import builtins

    from app.generation.langgraph_rag import build_question_graph

    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "langgraph.graph":
            raise ImportError("DLL load blocked by test policy")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(RuntimeError, match="DLL load blocked by test policy"):
        build_question_graph(lambda _question: [], provider=None)


def test_agent_calculator_is_restricted_and_bounded() -> None:
    assert safe_calculate("(2 + 3) * 4") == 20
    try:
        safe_calculate("__import__('os').system('whoami')")
    except (ValueError, SyntaxError):
        pass
    else:
        raise AssertionError("arbitrary code must be rejected")
    state = run_agent("2 + 2", lambda _: [], max_steps=99)
    assert state.answer == "4.0"
    assert state.max_steps == 5
    assert "document stats" in run_agent("help", lambda _: []).answer


def test_prompt_variants_are_versioned_and_share_inputs() -> None:
    variants = compare_variants("What is RAG?", "RAG uses evidence.")
    assert set(variants) == {"grounded-v1", "grounded-v2"}
    assert all("What is RAG?" in prompt and "RAG uses evidence." in prompt for prompt in variants.values())


def test_reranker_and_context_budget() -> None:
    hits = [
        {"score": 0.8, "chunk_id": "one", "text": "Unrelated astronomy text."},
        {"score": 0.2, "chunk_id": "two", "text": "RAG retrieves evidence for answers."},
    ]
    reranked = TokenOverlapReranker().rerank("RAG evidence", hits)
    assert reranked[0]["chunk_id"] == "two"
    assert answer_question("RAG evidence", hits, max_context_chars=10).answer == UNKNOWN

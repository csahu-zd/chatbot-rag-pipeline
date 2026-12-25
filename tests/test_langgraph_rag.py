import asyncio

import pytest

pytest.importorskip("langgraph.graph")

from fastapi.testclient import TestClient

from app.generation.langgraph_rag import build_question_graph
from app.agents.mcp_tools import build_agent_mcp_server
from app.main import app


class CitationProvider:
    model = "test-chat"

    def answer(self, prompt: str) -> str:
        return "RAG uses retrieved evidence to ground answers [chunk-1]."


def test_langgraph_routes_arithmetic_and_clarification() -> None:
    graph = build_question_graph(lambda _question: [], provider=None)

    calculation = graph.invoke({"question": "12 / 3"})
    clarification = graph.invoke({"question": "help"})

    assert calculation["answer"] == "4.0"
    assert [step["node"] for step in calculation["steps"]] == ["classify", "calculator"]
    assert "Please ask a question" in clarification["answer"]
    assert [step["node"] for step in clarification["steps"]] == ["classify", "clarify"]


def test_langgraph_retrieval_returns_sources_and_citation_ids() -> None:
    hit = {
        "chunk_id": "chunk-1",
        "document_id": "doc-1",
        "text": "RAG uses retrieved evidence to ground answers.",
        "score": 0.9,
    }
    graph = build_question_graph(lambda _question: [hit], CitationProvider())

    result = graph.invoke({"question": "How does RAG ground answers?"})

    assert result["sources"] == [hit]
    assert result["structured"]["citation_ids"] == ["chunk-1"]
    assert [step["node"] for step in result["steps"]] == [
        "classify",
        "retrieve",
        "grade_evidence",
        "compose",
    ]


def test_langgraph_falls_back_to_brave_search_through_mcp(monkeypatch) -> None:
    import app.agents.mcp_tools as mcp_tools

    monkeypatch.setattr(
        mcp_tools,
        "brave_search",
        lambda query, max_results: [
            {
                "title": "RAG overview",
                "url": "https://example.test/rag",
                "snippet": f"Search result for {query}.",
            }
        ],
    )
    mcp_server = build_agent_mcp_server(lambda _question, _top_k: [], lambda _doc_id: None)

    class WebCitationProvider:
        model = "test-chat"

        def answer(self, prompt: str) -> str:
            assert "[web-1]" in prompt
            return "The web source describes RAG [web-1]."

    graph = build_question_graph(
        lambda _question: [], WebCitationProvider(), mcp_server=mcp_server
    )
    result = asyncio.run(graph.ainvoke({"question": "What is RAG?"}))

    assert [step["node"] for step in result["steps"]] == [
        "classify",
        "retrieve",
        "grade_evidence",
        "web_search",
        "compose",
    ]
    assert result["structured"]["citation_ids"] == ["web-1"]
    assert result["sources"][0]["source_url"] == "https://example.test/rag"


def test_langgraph_api_returns_answer_trace_and_evidence() -> None:
    client = TestClient(app)
    upload = client.post(
        "/documents/upload",
        files={"file": ("langgraph-notes.md", b"RAG uses retrieved evidence to ground answers.", "text/markdown")},
    )
    assert upload.status_code == 202
    upload_state = client.get(
        f"/documents/upload/{upload.json()['upload_id']}/status"
    ).json()
    assert upload_state["status"] == "complete"

    response = client.post(
        "/rag/langgraph-query",
        json={"question": "How does RAG ground answers?", "mode": "keyword"},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["sources"]
    assert result["structured"]["citation_ids"]
    assert result["structured"]["citation_ids"][0] == result["sources"][0]["chunk_id"]
    assert [step["node"] for step in result["steps"]] == [
        "classify",
        "retrieve",
        "grade_evidence",
        "compose",
    ]


def test_learning_ui_exposes_langgraph_question_panel() -> None:
    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert "POST /rag/langgraph-query" in response.text
    assert 'id="graphQuestion"' in response.text
    assert "renderLangGraphResult" in response.text
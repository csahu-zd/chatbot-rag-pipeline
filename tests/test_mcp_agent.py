import asyncio
import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from app.main import app
from app.agents.mcp_tools import build_agent_mcp_server
from app.agents.workflow import run_agent_via_mcp


def test_agent_calls_calculator_and_document_stats_through_mcp() -> None:
    documents = {
        "doc-1": {
            "name": "notes.md",
            "text": "RAG retrieves evidence and grounds answers.",
            "metadata": {
                "embedding_model": "test-embedding",
                "embedding_dimensions": 384,
            },
        }
    }
    mcp_server = build_agent_mcp_server(lambda _question, _top_k: [], documents.get)

    calculation = asyncio.run(run_agent_via_mcp("2 + 2", mcp_server))
    stats = asyncio.run(run_agent_via_mcp("document stats: doc-1", mcp_server))

    assert calculation.answer == "4.0"
    assert calculation.steps == [{"tool": "calculator", "protocol": "MCP"}]
    assert "6 words" in stats.answer
    assert "384 dimensions" in stats.answer
    assert stats.steps == [{"tool": "get_document_stats", "protocol": "MCP"}]


def test_agent_can_call_brave_web_search_through_mcp(monkeypatch) -> None:
    import app.agents.mcp_tools as mcp_tools

    monkeypatch.setattr(
        mcp_tools,
        "brave_search",
        lambda query, max_results: [
            {"title": query, "url": "https://example.test", "snippet": "Search result"}
        ],
    )
    mcp_server = build_agent_mcp_server(lambda _question, _top_k: [], lambda _doc_id: None)

    state = asyncio.run(run_agent_via_mcp("web search: MCP tools", mcp_server))

    assert state.steps == [{"tool": "web_search", "protocol": "MCP"}]
    assert "https://example.test" in state.answer


def test_agent_reports_missing_brave_configuration(monkeypatch) -> None:
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    mcp_server = build_agent_mcp_server(lambda _question, _top_k: [], lambda _doc_id: None)

    state = asyncio.run(run_agent_via_mcp("web search: MCP tools", mcp_server))

    assert "BRAVE_SEARCH_API_KEY" in state.answer


def test_streamable_http_mcp_endpoint_lists_agent_tools() -> None:
    async def verify_mcp_and_agent() -> tuple[list[str], str, dict, dict, dict, dict]:
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(
                transport=transport, base_url="http://127.0.0.1:8000"
            ) as http_client:
                async with Client(
                    streamable_http_client(
                        "http://127.0.0.1:8000/mcp", http_client=http_client
                    )
                ) as mcp_client:
                    tools = await mcp_client.list_tools()
                    tool_result = await mcp_client.call_tool(
                        "calculator", {"expression": "3 * 3"}
                    )
                    calculation = next(
                        block.text
                        for block in tool_result.content
                        if getattr(block, "type", "") == "text"
                    )
                    upload = await http_client.post(
                        "/documents/upload",
                        files={
                            "file": (
                                "mcp-notes.md",
                                b"GenAI projects use MCP to expose tools to clients.",
                                "text/markdown",
                            )
                        },
                    )
                    upload_id = upload.json()["upload_id"]
                    upload_state = await http_client.get(
                        f"/documents/upload/{upload_id}/status"
                    )
                    document_id = upload_state.json()["details"]["document_id"]
                    agent_stats = await http_client.post(
                        "/agents/run",
                        json={"question": f"document stats: {document_id}"},
                    )
                    agent_calculation = await http_client.post(
                        "/agents/run", json={"question": "2 + 2"}
                    )
                    agent_search = await http_client.post(
                        "/agents/run",
                        json={"question": "What does MCP expose to clients?"},
                    )
                    return (
                        [tool.name for tool in tools.tools],
                        calculation,
                        agent_stats.json(),
                        agent_calculation.json(),
                        agent_search.json(),
                        {"upload_status": upload.status_code, "stats_status": agent_stats.status_code},
                    )

    names, calculation, stats_response, agent_response, search_response, status = (
        asyncio.run(verify_mcp_and_agent())
    )

    assert "calculator" in names
    assert "get_document_stats" in names
    assert "search_documents" in names
    assert "web_search" in names
    assert calculation == "9.0"
    assert status["upload_status"] == 202
    assert status["stats_status"] == 200
    assert stats_response["steps"][0] == {"tool": "get_document_stats", "protocol": "MCP"}
    assert "words" in stats_response["answer"]
    assert agent_response["answer"] == "4.0"
    assert agent_response["steps"][0] == {"tool": "calculator", "protocol": "MCP"}
    assert search_response["steps"][0] == {"tool": "search_documents", "protocol": "MCP"}

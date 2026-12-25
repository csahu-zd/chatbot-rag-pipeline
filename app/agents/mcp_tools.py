"""MCP server exposing the learning agent's bounded tools."""

from __future__ import annotations

import json

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from app.agents.workflow import safe_calculate
from app.providers.brave_search import brave_search
from app.providers.base import ProviderError


def build_agent_mcp_server(search_tool, detail_tool) -> MCPServer:
    """Build the server with app-scoped read-only document callbacks."""
    server = MCPServer(
        "GenAI Learning Lab Agent Tools",
        instructions=(
            "Bounded tools for arithmetic and uploaded-document search. The web_search tool "
            "sends its query to the external Brave Search API."
        ),
    )

    @server.tool(description="Calculate a basic arithmetic expression safely.")
    def calculator(expression: str) -> str:
        return str(safe_calculate(expression))

    @server.tool(description="Search uploaded documents and return the best matching passages.")
    def search_documents(question: str, top_k: int = 5) -> str:
        hits = search_tool(question, max(1, min(top_k, 10)))
        compact = [
            {
                "chunk_id": hit["chunk_id"],
                "document_name": hit["document_name"],
                "text": hit["text"][:1200],
                "score": hit["score"],
            }
            for hit in hits[:3]
        ]
        return json.dumps(compact, ensure_ascii=False)

    @server.tool(description="Read the extracted text and metadata for an uploaded document ID.")
    def get_document_details(document_id: str) -> str:
        document = detail_tool(document_id)
        if not document:
            return "Document not found"
        return json.dumps(
            {
                "document_id": document_id,
                "metadata": document["metadata"],
                "text": document["text"][:5000],
            },
            ensure_ascii=False,
        )

    @server.tool(description="Get safe summary statistics for an uploaded document ID.")
    def get_document_stats(document_id: str) -> str:
        document = detail_tool(document_id)
        if not document:
            return "Document not found"
        text = document["text"]
        metadata = document["metadata"]
        return json.dumps(
            {
                "document_id": document_id,
                "filename": document.get("name", ""),
                "characters": len(text),
                "words": len(text.split()),
                "embedding_model": metadata.get("embedding_model", "unknown"),
                "embedding_dimensions": metadata.get("embedding_dimensions"),
            },
            ensure_ascii=False,
        )

    @server.tool(
        description="Search the public web with Brave and return titles, snippets, and source URLs."
    )
    def web_search(query: str, max_results: int = 5) -> str:
        try:
            results = brave_search(query, max_results)
        except ProviderError as exc:
            raise ToolError(str(exc)) from exc
        return json.dumps(results, ensure_ascii=False)

    return server

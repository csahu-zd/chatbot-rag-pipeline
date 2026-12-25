"""LangGraph version of the learning lab's bounded question workflow."""

from __future__ import annotations

import json
import re
from time import perf_counter
from typing import TypedDict

from app.agents.workflow import safe_calculate
from app.generation.rag import answer_question


class QuestionState(TypedDict, total=False):
    question: str
    route: str
    hits: list[dict]
    answer: str
    sources: list[dict]
    structured: dict
    prompt: str
    steps: list[dict]
    local_evidence_sufficient: bool
    web_results: list[dict]
    web_search_used: bool


_ARITHMETIC = re.compile(r"(?=.*\d)(?=.*[+*/-])[\d\s.+*/()\-]+\Z")
_CLARIFICATION_REQUESTS = {"help", "question", "can you help?", "what can you do?"}


def build_question_graph(search, provider, min_score: float = 0.01, mcp_server=None):
    """Build a question graph that falls back to MCP web search when local evidence is weak."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise RuntimeError(
            f"LangGraph import failed ({type(exc).__name__}: {exc}). "
            "Install it in the server's Python environment with: "
            "python -m pip install -e '.[langgraph]'"
        ) from exc

    def classify(state: QuestionState) -> dict:
        question = state["question"].strip()
        normalized = question.lower()
        if _ARITHMETIC.fullmatch(question):
            route = "calculator"
        elif not normalized or normalized in _CLARIFICATION_REQUESTS:
            route = "clarify"
        else:
            route = "retrieve"
        return {"question": question, "route": route, "steps": [{"node": "classify", "route": route}]}

    def calculator(state: QuestionState) -> dict:
        try:
            answer = str(safe_calculate(state["question"]))
        except (SyntaxError, ValueError, ZeroDivisionError):
            answer = "That arithmetic expression could not be evaluated safely."
        return {
            "answer": answer,
            "sources": [],
            "structured": {"answer": answer, "citation_ids": [], "abstained": False},
            "steps": state["steps"] + [{"node": "calculator", "result": answer}],
        }

    def retrieve(state: QuestionState) -> dict:
        hits = search(state["question"])
        return {
            "hits": hits,
            "steps": state["steps"] + [{"node": "retrieve", "source_count": len(hits)}],
        }

    def grade_evidence(state: QuestionState) -> dict:
        sufficient = any(hit.get("score", 0) >= min_score for hit in state["hits"])
        return {
            "local_evidence_sufficient": sufficient,
            "steps": state["steps"]
            + [{"node": "grade_evidence", "local_evidence_sufficient": sufficient}],
        }

    async def web_search(state: QuestionState) -> dict:
        from mcp import Client

        if mcp_server is None:
            raise RuntimeError("The MCP web-search server is not configured.")
        async with Client(mcp_server) as client:
            result = await client.call_tool(
                "web_search", {"query": state["question"], "max_results": 5}
            )
        response_text = "\n".join(
            block.text
            for block in result.content
            if getattr(block, "type", "") == "text"
        )
        if result.is_error:
            raise RuntimeError(response_text or "MCP web search failed.")
        try:
            results = json.loads(response_text) if response_text else []
        except json.JSONDecodeError as exc:
            raise RuntimeError("MCP web search returned invalid JSON.") from exc
        if not isinstance(results, list):
            raise RuntimeError("MCP web search returned an invalid result list.")
        return {
            "web_results": results,
            "web_search_used": True,
            "steps": state["steps"]
            + [{"node": "web_search", "source_count": len(results)}],
        }

    def compose(state: QuestionState) -> dict:
        started = perf_counter()
        if state.get("web_search_used"):
            evidence = [
                {
                    "chunk_id": f"web-{index}",
                    "document_name": item["title"],
                    "source_type": "web",
                    "source_url": item["url"],
                    "text": f"{item['title']}: {item['snippet']}",
                    "score": 1.0,
                }
                for index, item in enumerate(state.get("web_results", []), start=1)
            ]
        else:
            evidence = state["hits"]
        result = answer_question(
            state["question"], evidence, min_score=min_score, provider=provider
        )
        duration_ms = round((perf_counter() - started) * 1000, 2)
        return {
            "answer": result.answer,
            "sources": result.sources,
            "structured": result.structured.model_dump(),
            "prompt": result.prompt,
            "steps": state["steps"] + [
                {
                    "node": "compose",
                    "citation_count": len(result.structured.citation_ids),
                    "duration_ms": duration_ms,
                }
            ],
        }

    def clarify(state: QuestionState) -> dict:
        answer = "Please ask a question about the indexed documents or enter a basic arithmetic expression."
        return {
            "answer": answer,
            "sources": [],
            "structured": {"answer": answer, "citation_ids": [], "abstained": False},
            "steps": state["steps"] + [{"node": "clarify"}],
        }

    graph = StateGraph(QuestionState)
    graph.add_node("classify", classify)
    graph.add_node("calculator", calculator)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_evidence", grade_evidence)
    graph.add_node("web_search", web_search)
    graph.add_node("compose", compose)
    graph.add_node("clarify", clarify)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        lambda state: state["route"],
        {"calculator": "calculator", "retrieve": "retrieve", "clarify": "clarify"},
    )
    graph.add_edge("calculator", END)
    graph.add_edge("retrieve", "grade_evidence")
    graph.add_conditional_edges(
        "grade_evidence",
        lambda state: (
            "compose"
            if state["local_evidence_sufficient"] or mcp_server is None
            else "web_search"
        ),
        {"compose": "compose", "web_search": "web_search"},
    )
    graph.add_edge("web_search", "compose")
    graph.add_edge("compose", END)
    graph.add_edge("clarify", END)
    return graph.compile()
"""LangGraph version of the learning lab's bounded question workflow."""

from __future__ import annotations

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


_ARITHMETIC = re.compile(r"(?=.*\d)(?=.*[+*/-])[\d\s.+*/()\-]+\Z")
_CLARIFICATION_REQUESTS = {"help", "question", "can you help?", "what can you do?"}


def build_question_graph(search, provider, min_score: float = 0.01):
    """Build classify -> calculator/retrieve/clarify, with grounded answer citations."""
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

    def compose(state: QuestionState) -> dict:
        started = perf_counter()
        result = answer_question(state["question"], state["hits"], min_score=min_score, provider=provider)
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
    graph.add_node("compose", compose)
    graph.add_node("clarify", clarify)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        lambda state: state["route"],
        {"calculator": "calculator", "retrieve": "retrieve", "clarify": "clarify"},
    )
    graph.add_edge("calculator", END)
    graph.add_edge("retrieve", "compose")
    graph.add_edge("compose", END)
    graph.add_edge("clarify", END)
    return graph.compile()
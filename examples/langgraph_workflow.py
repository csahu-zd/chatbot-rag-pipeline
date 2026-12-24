"""Optional LangGraph version of a tiny retrieve-then-compose workflow.

Install with `python -m pip install -e '.[langgraph]'`. The graph is deliberately
bounded to one retrieval and one compose node; no arbitrary tools are exposed.
"""

from typing import TypedDict


class WorkflowState(TypedDict):
    question: str
    evidence: str
    answer: str


def build_graph(search):
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise RuntimeError("Install optional LangGraph support: pip install -e '.[langgraph]'") from exc

    def retrieve(state: WorkflowState) -> dict:
        hits = search(state["question"])
        return {"evidence": "\n".join(hit["text"] for hit in hits[:3])}

    def compose(state: WorkflowState) -> dict:
        evidence = state.get("evidence", "")
        answer = evidence[:500] if evidence else "I don't know based on the available documents."
        return {"answer": answer}

    graph = StateGraph(WorkflowState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("compose", compose)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "compose")
    graph.add_edge("compose", END)
    return graph.compile()

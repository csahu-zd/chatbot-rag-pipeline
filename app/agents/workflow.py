"""A small bounded agent: choose a safe tool, run it, then stop with a clear result."""

from __future__ import annotations

from dataclasses import dataclass, field
import ast
import json
import operator


@dataclass
class AgentState:
    question: str
    steps: list[dict] = field(default_factory=list)
    answer: str = ""
    max_steps: int = 3


def safe_calculate(expression: str) -> float:
    """Evaluate arithmetic syntax only; names, calls, and arbitrary code are rejected."""
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        raise ValueError("Only basic arithmetic is allowed")
    return float(visit(ast.parse(expression, mode="eval")))


def run_agent(question: str, search_tool, detail_tool=None, max_steps: int = 3) -> AgentState:
    state = AgentState(question=question, max_steps=max(1, min(max_steps, 5)))
    try:
        if question.strip().lower() in {"help", "question", "can you help?"}:
            state.answer = "Ask a document question, basic arithmetic, or use `document stats: <document_id>` for document statistics."
        elif question.lower().startswith(("document stats:", "document statistics:")) and detail_tool:
            document_id = question.split(":", 1)[1].strip()
            state.steps.append({"tool": "get_document_stats"})
            document = detail_tool(document_id)
            if document:
                text = document["text"]
                state.answer = (
                    f"{document.get('name', 'Document')}: {len(text.split())} words, "
                    f"{len(text)} characters."
                )
            else:
                state.answer = "Document not found"
        elif question.lower().startswith("document:") and detail_tool:
            document_id = question.split(":", 1)[1].strip()
            state.steps.append({"tool": "get_document_details"})
            document = detail_tool(document_id)
            state.answer = document.get("text", "Document not found")[:500] if document else "Document not found"
        elif any(char.isdigit() for char in question) and any(op in question for op in "+-*/"):
            state.steps.append({"tool": "calculator"})
            result = safe_calculate(question)
            state.answer = str(result)
        else:
            state.steps.append({"tool": "search_documents"})
            hits = search_tool(question)
            if hits and len(state.steps) < state.max_steps:
                state.steps.append({"node": "compose_evidence_answer", "source_count": len(hits)})
                state.answer = hits[0]["text"][:500]
            else:
                state.answer = "I don't know based on the available documents."
    except Exception as exc:
        state.answer = f"The requested tool failed safely: {type(exc).__name__}."
    return state


async def run_agent_via_mcp(
    question: str,
    mcp_server,
    max_steps: int = 3,
    top_k: int = 5,
) -> AgentState:
    """Route one bounded tool call through the MCP client/server protocol."""
    from mcp import Client

    state = AgentState(question=question, max_steps=max(1, min(max_steps, 5)))
    normalized = question.strip().lower()
    if normalized in {"help", "question", "can you help?"}:
        state.answer = (
            "Ask a document question, basic arithmetic, or use "
            "`document stats: <document_id>` for document statistics."
        )
        return state

    if normalized.startswith(("document stats:", "document statistics:")):
        tool_name = "get_document_stats"
        arguments = {"document_id": question.split(":", 1)[1].strip()}
    elif normalized.startswith("document:"):
        tool_name = "get_document_details"
        arguments = {"document_id": question.split(":", 1)[1].strip()}
    elif normalized.startswith(("web search:", "search the web:")):
        query = question.split(":", 1)[1].strip()
        if not query:
            state.answer = "Add a search query after `web search:`."
            return state
        tool_name = "web_search"
        arguments = {"query": query, "max_results": top_k}
    elif any(char.isdigit() for char in question) and any(op in question for op in "+-*/"):
        tool_name = "calculator"
        arguments = {"expression": question}
    else:
        tool_name = "search_documents"
        arguments = {"question": question, "top_k": top_k}

    try:
        async with Client(mcp_server) as client:
            result = await client.call_tool(tool_name, arguments)
        state.steps.append({"tool": tool_name, "protocol": "MCP"})
        if result.is_error:
            if tool_name == "web_search":
                detail = "\n".join(
                    block.text
                    for block in result.content
                    if getattr(block, "type", "") == "text"
                )
                state.answer = f"Web search unavailable: {detail[:300]}" if detail else (
                    "Web search unavailable. Check BRAVE_SEARCH_API_KEY and try again."
                )
                return state
            state.answer = "The requested MCP tool failed safely. Check its input and try again."
            return state
        output = "\n".join(
            block.text for block in result.content if getattr(block, "type", "") == "text"
        )
        if tool_name == "search_documents":
            hits = json.loads(output) if output else []
            if hits and len(state.steps) < state.max_steps:
                state.steps.append({"node": "compose_evidence_answer", "source_count": len(hits)})
                state.answer = hits[0]["text"][:500]
            else:
                state.answer = "I don't know based on the available documents."
        elif tool_name == "get_document_details":
            document = json.loads(output) if output.startswith("{") else None
            state.answer = document.get("text", "Document not found") if document else output
        elif tool_name == "get_document_stats":
            stats = json.loads(output) if output.startswith("{") else None
            state.answer = (
                f"{stats['filename'] or 'Document'}: {stats['words']} words, "
                f"{stats['characters']} characters; embeddings use "
                f"{stats['embedding_model']} ({stats['embedding_dimensions']} dimensions)."
                if stats
                else output
            )
        else:
            state.answer = output or "The calculator returned no result."
    except Exception as exc:
        state.answer = f"The requested MCP tool failed safely: {type(exc).__name__}."
    return state

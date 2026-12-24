"""Runnable LangChain comparison that reuses this project's SQLite retrieval and provider.

Install optional dependency: python -m pip install -e '.[langchain]'
Run: python -m examples.langchain_rag --question "What does the uploaded document say?"
The app's default /rag/query endpoint remains the plain-Python implementation.
"""

from __future__ import annotations

import argparse

from app.core.config import get_settings
from app.db.store import SQLiteStore
from app.embeddings.factory import create_embedding_provider
from app.providers.factory import create_chat_provider


def build_chain():
    try:
        from langchain_core.prompts import PromptTemplate
        from langchain_core.runnables import RunnableLambda
    except ImportError as exc:
        raise RuntimeError("Install LangChain support with: python -m pip install -e '.[langchain]'") from exc

    settings = get_settings()
    store = SQLiteStore()
    embeddings = create_embedding_provider(settings)
    provider = create_chat_provider(settings)

    def retrieve(inputs: dict) -> dict:
        question = inputs["question"]
        hits = store.search(embeddings.embed(question), question, int(inputs.get("top_k", 5)), "hybrid")
        return {"question": question, "hits": hits}

    def format_prompt(inputs: dict) -> dict:
        evidence = "\n\n".join(
            f"[{hit['chunk_id']}] {hit['text']}" for hit in inputs["hits"]
        )
        return {"question": inputs["question"], "evidence": evidence, "hits": inputs["hits"]}

    prompt = PromptTemplate.from_template(
        "Answer using only the evidence. Cite passage IDs in square brackets. "
        "If evidence is insufficient, say: I don't know based on the available documents.\n\n"
        "Evidence:\n{evidence}\n\nQuestion: {question}\nAnswer:"
    )

    def generate(inputs: dict) -> dict:
        formatted = prompt.invoke(inputs)
        prompt_text = formatted.to_string()
        if not inputs["hits"]:
            answer = "I don't know based on the available documents."
        elif provider is None:
            answer = "LangChain assembled the prompt; set LLM_PROVIDER to a real chat provider to generate an LLM answer."
        else:
            answer = provider.answer(prompt_text)
        return {"answer": answer, "sources": inputs["hits"], "prompt": prompt_text}

    # Each Runnable is a visible step: retrieve -> prepare evidence -> generate.
    return RunnableLambda(retrieve) | RunnableLambda(format_prompt) | RunnableLambda(generate)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare LangChain composition with the app's RAG flow")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    result = build_chain().invoke({"question": args.question, "top_k": args.top_k})
    print("Answer:\n", result["answer"])
    print("\nSources:")
    for source in result["sources"]:
        print(f"- {source['chunk_id']} (score={source['score']:.3f})")
    print("\nPrompt passed to provider:\n", result["prompt"])


if __name__ == "__main__":
    main()

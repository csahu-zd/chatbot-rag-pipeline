"""Labeled retrieval metrics, calculated without an LLM judge."""

from __future__ import annotations

import math


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    selected = retrieved[:k]
    return sum(item in relevant for item in selected) / max(1, len(selected))


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return sum(item in relevant for item in retrieved[:k]) / max(1, len(relevant))


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    return next((1 / rank for rank, item in enumerate(retrieved, 1) if item in relevant), 0.0)


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    dcg = sum((1 / math.log2(rank + 1)) for rank, item in enumerate(retrieved[:k], 1) if item in relevant)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


def context_precision(retrieved: list[str], relevant: set[str]) -> float:
    """Fraction of supplied contexts labeled relevant; depends on human labels."""
    return sum(item in relevant for item in retrieved) / max(1, len(retrieved))


def context_recall(retrieved: list[str], relevant: set[str]) -> float:
    """Fraction of known relevant context IDs present in the supplied context."""
    return sum(item in relevant for item in retrieved) / max(1, len(relevant))


def token_f1(prediction: str, reference: str) -> float:
    """A lexical overlap proxy for answer correctness; it does not understand paraphrases."""
    predicted, expected = set(prediction.lower().split()), set(reference.lower().split())
    overlap = len(predicted & expected)
    if not predicted or not expected or not overlap:
        return 0.0
    precision, recall = overlap / len(predicted), overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def answer_relevancy_proxy(question: str, answer: str) -> float:
    """Lexical question/answer coverage proxy, not a semantic judge."""
    terms = set(question.lower().split())
    return len(terms & set(answer.lower().split())) / max(1, len(terms))


def faithfulness_proxy(answer: str, contexts: list[str]) -> float:
    """Share of answer tokens found in context; not entailment or factual verification."""
    answer_terms = set(answer.lower().split())
    context_terms = set(" ".join(contexts).lower().split())
    return len(answer_terms & context_terms) / max(1, len(answer_terms))

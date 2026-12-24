"""A small transparent lexical reranker interface for teaching candidate reordering."""

from __future__ import annotations

import re


class Reranker:
    def rerank(self, query: str, hits: list[dict]) -> list[dict]:
        raise NotImplementedError


class TokenOverlapReranker(Reranker):
    """Reorders retrieved passages by query-token coverage; not a learned cross-encoder."""

    def rerank(self, query: str, hits: list[dict]) -> list[dict]:
        terms = set(re.findall(r"\w+", query.lower()))
        ranked = []
        for hit in hits:
            words = set(re.findall(r"\w+", hit["text"].lower()))
            overlap = len(terms & words) / max(1, len(terms))
            ranked.append({**hit, "rerank_score": overlap})
        return sorted(ranked, key=lambda item: (item["rerank_score"], item["score"]), reverse=True)

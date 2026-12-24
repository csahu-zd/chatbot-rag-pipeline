"""OpenAI embeddings provider; selected only when explicitly configured."""

from __future__ import annotations

import os
from app.providers.base import ProviderError


class OpenAIEmbeddingProvider:
    """Create one consistent vector space for both indexed chunks and queries."""

    def __init__(self, model: str | None = None, dimensions: int | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install the OpenAI extra: python -m pip install -e '.[openai]'") from exc
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
        self.model = model or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.dimensions = dimensions or int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536"))
        self.model_id = f"openai:{self.model}:{self.dimensions}"
        self.client = OpenAI(timeout=30.0, max_retries=2)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = []
        # Batch at a modest size to avoid a request per chunk and cap request payloads.
        for start in range(0, len(texts), 128):
            batch = texts[start : start + 128]
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch,
                    dimensions=self.dimensions,
                )
            except Exception as exc:
                raise ProviderError(f"OpenAI embedding request failed ({type(exc).__name__}).") from exc
            ordered = [None] * len(batch)
            for item in response.data:
                ordered[item.index] = item.embedding
            if any(vector is None for vector in ordered):
                raise RuntimeError("Embedding provider returned an incomplete batch")
            if any(len(vector) != self.dimensions for vector in ordered):
                raise RuntimeError("Embedding provider returned vectors with unexpected dimensions")
            vectors.extend(ordered)
        return vectors

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

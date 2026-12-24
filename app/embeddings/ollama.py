"""Dense local embeddings from Ollama's /api/embed endpoint."""

from __future__ import annotations

import math
import os

from app.providers.base import ProviderError
from app.providers.ollama_client import ollama_post


class OllamaEmbeddingProvider:
    """Embed documents and queries locally with a pulled Ollama model."""

    def __init__(self, model: str | None = None, dimensions: int | None = None) -> None:
        self.model = model or os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        self.dimensions = dimensions or int(os.getenv("OLLAMA_EMBEDDING_DIMENSIONS", "768"))
        self.model_id = f"ollama:{self.model}:{self.dimensions}"

    def _embed(self, texts: list[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 64):
            batch = [f"{prefix}: {text}" for text in texts[start : start + 64]]
            response = ollama_post(
                "/api/embed", {"model": self.model, "input": batch}, timeout=180.0
            )
            raw_vectors = response.get("embeddings")
            if not isinstance(raw_vectors, list) or len(raw_vectors) != len(batch):
                raise ProviderError("Ollama embedding response returned an incomplete batch.")
            for raw_vector in raw_vectors:
                if not isinstance(raw_vector, list) or len(raw_vector) != self.dimensions:
                    raise ProviderError(
                        "Ollama embedding response returned unexpected dimensions; "
                        "check OLLAMA_EMBEDDING_DIMENSIONS."
                    )
                vector = [float(value) for value in raw_vector]
                norm = math.sqrt(sum(value * value for value in vector))
                vectors.append([value / norm for value in vector] if norm else vector)
        return vectors

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "search_document")

    def embed(self, text: str) -> list[float]:
        return self._embed([text], "search_query")[0]

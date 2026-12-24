"""Hugging Face Inference Providers feature-extraction embedding adapter."""

from __future__ import annotations

import math
import os

from app.providers.base import ProviderError


class HuggingFaceEmbeddingProvider:
    """Create normalized vectors with a hosted HF sentence-embedding model."""

    def __init__(self, model: str | None = None, dimensions: int | None = None) -> None:
        try:
            from huggingface_hub import InferenceClient
        except ImportError as exc:
            raise RuntimeError("Install HF support: python -m pip install -e '.[huggingface,openai]'") from exc
        token = os.getenv("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is required when EMBEDDING_PROVIDER=huggingface")
        self.token = token
        self.model = model or os.getenv("HF_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
        self.dimensions = dimensions or int(os.getenv("HF_EMBEDDING_DIMENSIONS", "768"))
        self.model_id = f"huggingface:{self.model}:{self.dimensions}"
        # Feature extraction models may have multiple provider mappings. Pin
        # the official HF serverless provider so auto-routing cannot select a
        # provider that does not serve this task/model.
        provider = os.getenv("HF_EMBEDDING_PROVIDER", "hf-inference").strip()
        self.client = InferenceClient(provider=provider, token=token)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 128):
            batch = texts[start : start + 128]
            try:
                result = self.client.feature_extraction(batch, model=self.model)
            except Exception as exc:
                # Include the provider's safe diagnostic text: the exception
                # class alone (e.g. ValueError) is not enough to fix routing,
                # permission, or model availability problems. Never include
                # request headers or the token in this message.
                detail = " ".join(str(exc).split())
                if self.token:
                    detail = detail.replace(self.token, "[redacted]")
                detail = detail[:500]
                suffix = f": {detail}" if detail else ""
                raise ProviderError(
                    f"Hugging Face embedding request failed ({type(exc).__name__}){suffix}."
                ) from exc
            if hasattr(result, "tolist"):
                result = result.tolist()
            # Some inference backends squeeze single-item batches to a 1-D vector.
            if len(batch) == 1 and result and isinstance(result[0], (int, float)):
                result = [result]
            if len(result) != len(batch):
                raise ProviderError("Hugging Face embedding provider returned an incomplete batch.")
            for vector in result:
                if len(vector) != self.dimensions:
                    raise ProviderError("Hugging Face embedding provider returned unexpected dimensions.")
                norm = math.sqrt(sum(float(value) ** 2 for value in vector))
                vectors.append([float(value) / norm for value in vector] if norm else [0.0] * self.dimensions)
        return vectors

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

"""Local Hugging Face sentence embeddings using Transformers and mean pooling."""

from __future__ import annotations

import os
from threading import Lock

from app.providers.base import ProviderError


class LocalHuggingFaceEmbeddingProvider:
    """CPU-friendly local embedder; model files are cached after the first use."""

    def __init__(self, model: str | None = None, dimensions: int | None = None) -> None:
        self.model = model or os.getenv(
            "", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.dimensions = dimensions or int(os.getenv("HF_LOCAL_EMBEDDING_DIMENSIONS", "384"))
        self.model_id = f"hf-local:{self.model}:{self.dimensions}"
        self._tokenizer = None
        self._model = None
        self._lock = Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                from transformers import AutoModel, AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.model)
                self._model = AutoModel.from_pretrained(self.model)
                self._model.eval()
                actual_dimensions = int(self._model.config.hidden_size)
                if actual_dimensions != self.dimensions:
                    raise ValueError(
                        f"configured dimension is {self.dimensions}, model dimension is "
                        f"{actual_dimensions}"
                    )
            except Exception as exc:
                self._tokenizer = None
                self._model = None
                detail = " ".join(str(exc).split())
                token = os.getenv("HF_TOKEN", "")
                if token:
                    detail = detail.replace(token, "[redacted]")
                suffix = f": {detail[:300]}" if detail else ""
                raise ProviderError(
                    f"Could not load local Hugging Face embedding model {self.model} "
                    f"({type(exc).__name__}){suffix}. Check the Transformers/PyTorch install "
                    "and internet access for the first model download."
                ) from exc

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._load()
        try:
            import torch

            vectors: list[list[float]] = []
            with self._lock, torch.inference_mode():
                for start in range(0, len(texts), 16):
                    batch = self._tokenizer(
                        texts[start : start + 16],
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors="pt",
                    )
                    hidden = self._model(**batch).last_hidden_state
                    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                    vectors.extend(pooled.cpu().tolist())
            return vectors
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(
                f"Local Hugging Face embedding failed ({type(exc).__name__})."
            ) from exc

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

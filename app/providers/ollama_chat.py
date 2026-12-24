"""Local chat generation through Ollama's localhost HTTP API."""

from __future__ import annotations

import os

from app.providers.base import ProviderError
from app.providers.ollama_client import ollama_post


class OllamaChatProvider:
    """Run an open-weight chat model locally; no API key or hosted call is used."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("OLLAMA_CHAT_MODEL", "qwen3:1.7b")

    def answer(self, prompt: str) -> str:
        response = ollama_post(
            "/api/chat",
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0},
            },
        )
        try:
            return response["message"]["content"].strip()
        except (KeyError, TypeError, AttributeError) as exc:
            raise ProviderError("Ollama chat response did not contain message content.") from exc

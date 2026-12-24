"""Optional OpenAI chat adapter. Import the SDK only when selected by configuration."""

from __future__ import annotations

import os
from app.providers.base import ProviderError


class OpenAIChatProvider:
    def __init__(self, model: str | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install the optional provider with: pip install -e '.[openai]'") from exc
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        self.client = OpenAI(timeout=30.0, max_retries=2)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def answer(self, prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
        except Exception as exc:
            raise ProviderError(f"OpenAI chat request failed ({type(exc).__name__}).") from exc
        return response.choices[0].message.content or ""

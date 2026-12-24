"""Hugging Face Inference Providers chat adapter via its OpenAI-compatible API."""

from __future__ import annotations

import os

from app.providers.base import ProviderError


class HuggingFaceChatProvider:
    """Call an open-weight chat model hosted by a Hugging Face inference provider."""

    base_url = "https://router.huggingface.co/v1"

    def __init__(self, model: str | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install the SDK extra: python -m pip install -e '.[openai]'") from exc
        token = os.getenv("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is required when LLM_PROVIDER=huggingface")
        self.model = model or os.getenv("HF_CHAT_MODEL", "openai/gpt-oss-20b:fastest")
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=token,
            timeout=45.0,
            max_retries=2,
        )

    def answer(self, prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
        except Exception as exc:
            raise ProviderError(f"Hugging Face inference request failed ({type(exc).__name__}).") from exc
        return response.choices[0].message.content or ""

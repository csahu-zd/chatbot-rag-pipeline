"""Gemini Developer API chat adapter using only the Python standard library."""

from __future__ import annotations

import json
import logging
import os
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.providers.base import ProviderError

logger = logging.getLogger(__name__)


def _safe_diagnostic(value: str) -> str:
    """Keep actionable provider details while removing credentials and log noise."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    detail = " ".join(str(value).split())
    if key:
        detail = detail.replace(key, "[redacted]")
    return detail[:400]


class GeminiChatProvider:
    """Call Gemini generateContent without adding a runtime SDK dependency."""

    base_url = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, model: str | None = None) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini_fallback")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    def answer(self, prompt: str) -> str:
        started = perf_counter()
        logger.info("Gemini request started model=%s", self.model)
        body = json.dumps(
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0},
            }
        ).encode("utf-8")
        request = Request(
            f"{self.base_url}/{self.model}:generateContent",
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=45) as response:
                payload = json.loads(response.read().decode("utf-8"))
                status_code = response.status
            parts = payload.get("candidates", [])[0].get("content", {}).get("parts", [])
            answer = "".join(part.get("text", "") for part in parts).strip()
            if not answer:
                raise ValueError("Gemini returned no text")
            logger.info(
                "Gemini request succeeded model=%s status=%s duration_ms=%s",
                self.model,
                status_code,
                round((perf_counter() - started) * 1000),
            )
            return answer
        except HTTPError as exc:
            try:
                error_payload = json.loads(exc.read().decode("utf-8"))
                detail = error_payload.get("error", {}).get("message", "")
            except (UnicodeDecodeError, ValueError, AttributeError):
                detail = ""
            logger.warning(
                "Gemini request failed model=%s status=%s detail=%s duration_ms=%s",
                self.model,
                exc.code,
                _safe_diagnostic(detail) or "no provider message",
                round((perf_counter() - started) * 1000),
            )
            raise ProviderError(f"Gemini request failed (HTTP {exc.code}).") from exc
        except (URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            detail = exc.reason if isinstance(exc, URLError) else exc
            logger.warning(
                "Gemini request failed model=%s error_type=%s detail=%s duration_ms=%s",
                self.model,
                type(exc).__name__,
                _safe_diagnostic(detail),
                round((perf_counter() - started) * 1000),
            )
            raise ProviderError(f"Gemini request failed ({type(exc).__name__}).") from exc


class GeminiWithLocalFallback:
    """Try Gemini first, then use the existing local Qwen model on failure."""

    def __init__(self) -> None:
        from app.providers.huggingface_local import LocalHuggingFaceChatProvider

        self.primary = GeminiChatProvider()
        self.fallback = LocalHuggingFaceChatProvider()
        self.model = f"{self.primary.model} (fallback: {self.fallback.model})"

    def answer(self, prompt: str) -> str:
        try:
            return self.primary.answer(prompt)
        except ProviderError as exc:
            print(f"Gemini unavailable; falling back to local Qwen ({exc}).")
            return self.fallback.answer(prompt)

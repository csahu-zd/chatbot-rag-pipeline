"""Small standard-library HTTP client for a local Ollama service."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.providers.base import ProviderError


def ollama_post(path: str, payload: dict, timeout: float = 180.0) -> dict:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    request = Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise ProviderError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ProviderError(
            f"Ollama is not responding at {base_url}. In your terminal, install Ollama with "
            "`winget install --id Ollama.Ollama --exact` if needed; if already installed, "
            "launch Ollama from the Start menu. Reopen PowerShell, then run "
            "`ollama pull qwen3:1.7b` and `ollama pull nomic-embed-text`. "
            f"({type(exc).__name__})"
        ) from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProviderError("Ollama returned an invalid JSON response.") from exc


def ollama_status(chat_model: str | None, embedding_model: str | None) -> dict:
    """Check local Ollama and model availability without running inference."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    request = Request(f"{base_url}/api/tags", headers={"Accept": "application/json"})
    required = [model for model in (chat_model, embedding_model) if model]
    try:
        with urlopen(request, timeout=2.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {
            "enabled": True,
            "reachable": False,
            "ready": False,
            "base_url": base_url,
            "required_models": required,
            "installed_models": [],
            "next_steps": [
                "If needed, install Ollama: winget install --id Ollama.Ollama --exact",
                "If installed, launch Ollama from the Start menu and leave it running.",
                "Reopen PowerShell and run: ollama pull qwen3:1.7b",
                "Then run: ollama pull nomic-embed-text",
            ],
            "error_type": type(exc).__name__,
        }

    installed = sorted(item.get("name", "") for item in payload.get("models", []))
    installed_set = set(installed)
    missing = [model for model in required if model not in installed_set]
    return {
        "enabled": True,
        "reachable": True,
        "ready": not missing,
        "base_url": base_url,
        "required_models": required,
        "installed_models": installed,
        "missing_models": missing,
        "next_steps": [f"ollama pull {model}" for model in missing],
    }

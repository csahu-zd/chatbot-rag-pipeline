import json
from urllib.parse import parse_qs, urlsplit

import pytest

import app.providers.brave_search as brave_search_provider
from app.providers.base import ProviderError


def test_brave_search_uses_api_token_and_returns_safe_source_fields(monkeypatch) -> None:
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "test-token")
    calls = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(
                {
                    "web": {
                        "results": [
                            {
                                "title": "Example result",
                                "url": "https://example.test/article",
                                "description": "A useful search snippet.",
                            },
                            {
                                "title": "Invalid scheme",
                                "url": "javascript:alert(1)",
                                "description": "Not a safe link.",
                            },
                        ]
                    }
                }
            ).encode()

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return FakeResponse()

    monkeypatch.setattr(brave_search_provider, "urlopen", fake_urlopen)

    results = brave_search_provider.brave_search("RAG evidence", max_results=3)

    request, timeout = calls[0]
    assert request.get_header("X-subscription-token") == "test-token"
    assert parse_qs(urlsplit(request.full_url).query)["q"] == ["RAG evidence"]
    assert timeout == 15
    assert results == [
        {
            "title": "Example result",
            "url": "https://example.test/article",
            "snippet": "A useful search snippet.",
        }
    ]


def test_brave_search_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)

    with pytest.raises(ProviderError, match="BRAVE_SEARCH_API_KEY"):
        brave_search_provider.brave_search("RAG")

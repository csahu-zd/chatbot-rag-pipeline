"""Brave Search provider used by the MCP web-search tool."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from app.providers.base import ProviderError


def brave_search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    api_key = os.getenv("BRAVE_SEARCH_API_KEY", "").strip()
    if not api_key:
        raise ProviderError("Brave web search is not configured. Set BRAVE_SEARCH_API_KEY.")
    query = query.strip()
    if not query:
        raise ProviderError("Brave web search requires a non-empty query.")

    result_limit = max(1, min(max_results, 20))
    params = urlencode({"q": query[:500], "count": result_limit})
    request = Request(
        f"https://api.search.brave.com/res/v1/web/search?{params}",
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": api_key,
        },
    )
    try:
        with urlopen(request, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise ProviderError(f"Brave web search returned HTTP {exc.code}.") from exc
    except (URLError, TimeoutError) as exc:
        raise ProviderError(f"Brave web search request failed ({type(exc).__name__}).") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProviderError("Brave web search returned an invalid response.") from exc

    if not isinstance(payload, dict):
        raise ProviderError("Brave web search returned an invalid response.")
    web = payload.get("web", {})
    if not isinstance(web, dict):
        raise ProviderError("Brave web search returned an invalid result section.")
    web_results = web.get("results", [])
    if not isinstance(web_results, list):
        raise ProviderError("Brave web search returned an invalid result list.")

    results = []
    for item in web_results:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        link = str(item.get("url", "")).strip()
        snippet = str(item.get("description", "")).strip()
        parsed_link = urlsplit(link)
        if (
            title
            and snippet
            and parsed_link.scheme in {"http", "https"}
            and parsed_link.netloc
        ):
            results.append({"title": title[:300], "url": link, "snippet": snippet[:1500]})
            if len(results) >= result_limit:
                break
    return results

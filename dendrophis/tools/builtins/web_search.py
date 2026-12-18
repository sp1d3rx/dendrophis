"""Web search tool backed by DuckDuckGo (no API key required)."""

from __future__ import annotations

import asyncio
import html
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from dendrophis.tools.base import BaseTool

_MAX_SNIPPET_CHARS = 400


def _clean_url(raw_href: str) -> str:
    """Decode DuckDuckGo redirect URLs (?uddg=...) to the real target."""
    href = html.unescape(raw_href)
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if not parsed.netloc or parsed.netloc.endswith("duckduckgo.com"):
        target = parse_qs(parsed.query).get("uddg")
        if target:
            return unquote(target[0])
    return href


def _strip_tags(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", "", fragment)
    return html.unescape(re.sub(r"\s+", " ", text)).strip()


class WebSearchTool(BaseTool):
    """Search the web via DuckDuckGo and return title/url/snippet results."""

    order = 40
    _declared_name = "web_search"

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Search the web and return a list of results with title, URL and snippet. "
            "Use for current events, documentation lookups, and anything not present in the local workspace. "
            "Does not fetch page content; use the results' URLs with another tool if full pages are needed."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "REQUIRED. The search query.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return (1-10). Default: 5",
                },
            },
            "required": ["query"],
        }

    async def execute(self, query: str, max_results: int = 5) -> dict[str, Any]:
        if not query or not query.strip():
            return {"error": "Query must not be empty."}

        try:
            max_results = max(1, min(int(max_results), 10))
        except (TypeError, ValueError):
            return {"error": "max_results must be an integer."}

        # ddgs (meta-searcher) handles DuckDuckGo's anti-bot challenges; raw
        # httpx scraping gets a 202 anomaly page. It is sync, so run in a
        # thread with a timeout to avoid blocking the event loop.
        try:
            raw_results, backend_error = await asyncio.wait_for(
                asyncio.to_thread(self._run_search, query.strip(), max_results),
                timeout=25.0,
            )
        except TimeoutError:
            return {"error": "Search timed out after 25 seconds."}
        except Exception as error:
            return {"error": f"Search failed: {error}"}

        results = [result for result in raw_results if result["url"]]
        if not results:
            note = "No usable results (search backend may be challenging requests or markup changed)."
            if backend_error is not None:
                note = f"{note} Last backend error: {backend_error!r}."
            return {"query": query.strip(), "results": [], "note": note}

        return {"query": query.strip(), "result_count": len(results), "results": results}

    # ddgs backend names, tried in order; first one yielding parseable results wins.
    _BACKEND_CANDIDATES: tuple[str | None, ...] = (None, "brave", "google")

    @classmethod
    def _run_search(cls, query: str, max_results: int) -> tuple[list[dict[str, str]], Exception | None]:
        from ddgs import DDGS

        last_error: Exception | None = None
        for backend in cls._BACKEND_CANDIDATES:
            kwargs: dict[str, Any] = {"max_results": max_results}
            if backend is not None:
                kwargs["backend"] = backend
            try:
                with DDGS() as searcher:
                    raw_results = searcher.text(query, **kwargs)
            except Exception as error:
                last_error = error
                continue

            parsed: list[dict[str, str]] = []
            seen_urls: set[str] = set()
            for raw_result in raw_results:
                url = _clean_url(str(raw_result.get("href") or ""))
                title = _strip_tags(str(raw_result.get("title") or ""))
                if not title:
                    continue
                if url and url in seen_urls:
                    continue
                if url:
                    seen_urls.add(url)
                snippet = _strip_tags(str(raw_result.get("body") or ""))[:_MAX_SNIPPET_CHARS]
                parsed.append({"title": title, "url": url, "snippet": snippet})
            if parsed:
                return parsed[:max_results], None
        return [], last_error

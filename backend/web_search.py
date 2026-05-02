"""
web_search.py — DuckDuckGo web search fallback.

When a semantic search query yields no relevant results (low similarity),
this module fetches real web results and returns them as structured dicts
ready for embedding and storage.

Dead code removed: format_as_chunks() — web results are formatted inline
in main.py alongside their real cosine scores.
"""

import logging
from typing import List, Dict

logger = logging.getLogger(__name__)

RELEVANCE_THRESHOLD = 0.65   # below this score → trigger web search
WEB_RESULTS_LIMIT   = 5      # max DuckDuckGo results to fetch


def is_relevant(results: list, threshold: float = RELEVANCE_THRESHOLD) -> bool:
    """Return True if at least one result meets the relevance threshold."""
    if not results:
        return False
    return results[0]["score"] >= threshold


def fetch_web_results(query: str, max_results: int = WEB_RESULTS_LIMIT) -> List[Dict]:
    """
    Search DuckDuckGo for *query* and return a list of result dicts:
      { "title": str, "text": str, "url": str }

    Returns an empty list on failure so the caller can degrade gracefully.
    """
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=max_results))

        results = []
        for r in raw:
            title = r.get("title", "Web Result")
            body  = r.get("body", "")
            url   = r.get("href", "")
            if body:
                results.append({"title": title, "text": body, "url": url})
        return results

    except Exception as exc:
        logger.warning("DuckDuckGo search failed: %s", exc)
        return []

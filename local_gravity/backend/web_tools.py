"""Zero-API-key web search (DuckDuckGo HTML) and readable URL fetcher."""

from __future__ import annotations

import html as html_lib
import re
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class _ReadableTextParser(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "nav", "footer"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title = ""
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "pre", "section", "article"}:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title += data
        else:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in raw.splitlines()]
        cleaned = "\n".join(ln for ln in lines if ln)
        return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _unwrap_ddg_url(href: str) -> str:
    if "uddg=" in href:
        parsed = urlparse(href)
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    if href.startswith("//"):
        return "https:" + href
    return href


def parse_ddg_html(body: str, max_results: int = 6) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    # Match result links and nearby snippets from html.duckduckgo.com
    link_pat = re.compile(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    snip_pat = re.compile(
        r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>',
        re.IGNORECASE | re.DOTALL,
    )
    links = link_pat.findall(body)
    snips = snip_pat.findall(body)
    for idx, (href, raw_title) in enumerate(links[:max_results]):
        title = html_lib.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
        snippet = ""
        if idx < len(snips):
            snippet = html_lib.unescape(re.sub(r"<[^>]+>", "", snips[idx])).strip()
        url = _unwrap_ddg_url(html_lib.unescape(href))
        if title and url:
            results.append({"title": title, "url": url, "snippet": snippet})
    return results


async def search_web(query: str, max_results: int = 6) -> dict[str, Any]:
    q = query.strip()
    if not q:
        return {"ok": False, "output": "search_web requires a non-empty query."}
    max_results = max(1, min(int(max_results or 6), 12))
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=6.0, read=12.0, write=6.0, pool=6.0),
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        ) as client:
            resp = await client.post("https://html.duckduckgo.com/html/", data={"q": q})
            resp.raise_for_status()
            results = parse_ddg_html(resp.text, max_results=max_results)
        if not results:
            return {"ok": True, "output": f"No web results found for '{q}'.", "results": []}
        lines = [
            f"{i + 1}. {r['title']}\n   URL: {r['url']}\n   {r['snippet']}"
            for i, r in enumerate(results)
        ]
        return {"ok": True, "output": "\n\n".join(lines), "results": results}
    except Exception as exc:
        return {"ok": False, "output": f"Web search failed: {type(exc).__name__}: {exc}"}


async def fetch_url(url: str, max_chars: int = 16000) -> dict[str, Any]:
    target = url.strip()
    if not (target.startswith("http://") or target.startswith("https://")):
        return {"ok": False, "output": "fetch_url requires an http:// or https:// URL."}
    max_chars = max(1000, min(int(max_chars or 16000), 40000))
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=8.0, read=15.0, write=8.0, pool=8.0),
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        ) as client:
            resp = await client.get(target)
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").lower()
            text_raw = resp.text
        if "html" in ctype or "<html" in text_raw[:500].lower():
            parser = _ReadableTextParser()
            parser.feed(text_raw)
            title = parser.title.strip()
            body = parser.get_text()
            header = f"Title: {title}\nURL: {target}\n\n" if title else f"URL: {target}\n\n"
        else:
            header = f"URL: {target} ({ctype or 'text'})\n\n"
            body = text_raw.strip()
        if len(body) > max_chars:
            body = body[:max_chars] + "\n... [content truncated]"
        return {"ok": True, "output": header + body, "url": target}
    except Exception as exc:
        return {"ok": False, "output": f"Failed to fetch {target}: {type(exc).__name__}: {exc}"}

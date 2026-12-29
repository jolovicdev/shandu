from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import OrderedDict
from collections.abc import Collection, Mapping
from typing import Any
from urllib.parse import parse_qs, urlparse

from ddgs import DDGS
from pydantic import BaseModel, field_validator

from ..config import config
from .per_loop import PerLoop
from .normalize import iso_date, normalize_host, printable
from .search_apis import API_ENV, ApiSearchClient

logger = logging.getLogger(__name__)
# ddgs picks a browser profile at random, and primp logs a warning for each
# one it does not know before it falls back to another, which lands in the
# middle of the CLI's progress stream. primp's Rust logger reads a Python
# logger's level on its first message only, so this must run before any search.
logging.getLogger("primp.impersonate").setLevel(logging.ERROR)

# ddgs text backends, tried in order. A comma-delimited entry queries those
# engines together and merges their results, so one engine having a bad day does
# not empty a search. These three are the general web engines ddgs 9.16 has
# enabled; it skips a name it does not know, while ddgs 9.10 answers one by
# querying every engine it has. "auto" adds the encyclopedias.
_TEXT_BACKENDS: tuple[str, ...] = ("duckduckgo,yahoo,startpage", "auto")
_SEARCH_CACHE_MAX = 256
_SEARCH_CONCURRENCY = 4
_SEARCH_RETRY_DELAY_SECONDS = 1.0


class SearchHit(BaseModel):
    query: str
    url: str
    title: str
    snippet: str
    published_at: str | None = None

    @field_validator("url", "title", "snippet")
    @classmethod
    def _printable(cls, text: str) -> str:
        return printable(text)

    @field_validator("published_at", mode="before")
    @classmethod
    def _iso_dates_only(cls, value: object) -> str | None:
        return iso_date(value)


def host_matches(url: str, domains: Collection[str]) -> bool:
    """Whether the URL's host is one of ``domains`` or a subdomain of one."""
    try:
        host = normalize_host(urlparse(url).hostname or "")
    except ValueError:
        return False
    return any(host == domain or host.endswith(f".{domain}") for domain in domains)


def _direct_url(href: str) -> str:
    """The page a result links to, or "" when the link does not name one."""
    try:
        parts = urlparse(href.strip())
        host = parts.hostname or ""
        # ddgs 9.16.2 passes on DuckDuckGo's click-through links, which have no
        # scheme and hold the page in a parameter.
        if (host == "duckduckgo.com" or host.endswith(".duckduckgo.com")) and parts.path == "/l/":
            href = parse_qs(parts.query).get("uddg", [""])[0]
            parts = urlparse(href)
    except ValueError:
        return ""
    return href.strip() if parts.scheme in ("http", "https") and parts.netloc else ""


class SearchService:
    def __init__(self) -> None:
        self._ddgs = DDGS
        self._api: ApiSearchClient | None = None
        backend = str(config.get("search", "backend", "ddgs"))
        if backend in API_ENV:
            credential = os.getenv(API_ENV[backend], "").strip()
            if credential:
                self._api = ApiSearchClient(backend, credential)
            else:
                logger.warning(
                    "Search backend %s needs %s; searching with ddgs", backend, API_ENV[backend]
                )
        self._region = str(config.get("search", "region", "wt-wt"))
        self._safesearch = str(config.get("search", "safesearch", "moderate"))
        self._cache: OrderedDict[str, tuple[float, list[SearchHit]]] = OrderedDict()
        self._cache_ttl = 300.0
        self._inflight: dict[str, asyncio.Task[list[SearchHit]]] = {}
        self._semaphore = PerLoop(lambda: asyncio.Semaphore(_SEARCH_CONCURRENCY))
        self.last_error: str | None = None
        self._errors: OrderedDict[str, str] = OrderedDict()

    def last_error_for(self, query: str, max_results: int) -> str | None:
        # last_error holds the latest outcome only; concurrent callers need
        # the error of their own query.
        return self._errors.get(self._cache_key(query, max_results))

    def _set_error(self, key: str, message: str) -> str:
        self._errors[key] = message
        self._errors.move_to_end(key)
        while len(self._errors) > _SEARCH_CACHE_MAX:
            self._errors.popitem(last=False)
        self.last_error = message
        return message

    def _cache_key(self, query: str, max_results: int) -> str:
        return f"{query}:{max_results}:{self._region}:{self._safesearch}"

    def _get_cached(self, key: str) -> list[SearchHit] | None:
        if key not in self._cache:
            return None
        timestamp, hits = self._cache[key]
        if time.monotonic() - timestamp > self._cache_ttl:
            del self._cache[key]
            return None
        self._cache.move_to_end(key)
        return hits

    def _set_cached(self, key: str, hits: list[SearchHit]) -> None:
        self._cache[key] = (time.monotonic(), hits)
        self._cache.move_to_end(key)
        while len(self._cache) > _SEARCH_CACHE_MAX:
            self._cache.popitem(last=False)

    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        key = self._cache_key(query, max_results)
        cached = self._get_cached(key)
        if cached is not None:
            return cached

        task = self._inflight.get(key)
        if task is None:
            task = asyncio.create_task(self._do_search(key, query, max_results))
            self._inflight[key] = task

            def _cleanup(finished: asyncio.Task[list[SearchHit]]) -> None:
                self._inflight.pop(key, None)
                if not finished.cancelled():
                    finished.exception()

            task.add_done_callback(_cleanup)
        # Shielded so that one caller's cancellation leaves the search the
        # other callers wait on running.
        return await asyncio.shield(task)

    async def _do_search(self, key: str, query: str, max_results: int) -> list[SearchHit]:
        self._errors.pop(key, None)
        async with self._semaphore.get():
            raw, backend_errors = await self._try_backends(query, max_results)
        if not raw and backend_errors:
            await asyncio.sleep(_SEARCH_RETRY_DELAY_SECONDS)
            async with self._semaphore.get():
                raw, backend_errors = await self._try_backends(query, max_results)
        if not raw:
            attempted = 1 if self._api is not None else len(_TEXT_BACKENDS)
            if len(backend_errors) == attempted:
                self._set_error(key, "; ".join(backend_errors)[:300])
                logger.warning("All search backends failed for query %r", query)
            else:
                self.last_error = None
            return []
        self.last_error = None

        hits: list[SearchHit] = []
        seen: set[str] = set()
        for entry in raw or []:
            url = str(entry.get("href") or "").strip()
            if not url or url in seen:
                continue
            seen.add(url)
            hits.append(
                SearchHit(
                    query=query,
                    url=url,
                    title=str(entry.get("title") or url).strip(),
                    snippet=str(entry.get("body") or "").strip(),
                    published_at=entry.get("published_at"),
                )
            )
            if len(hits) >= max_results:
                break

        self._set_cached(key, hits)
        return hits

    async def _try_backends(
        self, query: str, max_results: int
    ) -> tuple[list[Mapping[str, Any]] | None, list[str]]:
        if self._api is not None:
            try:
                return list(await self._api.search(query, max_results)), []
            except Exception as exc:
                logger.warning(
                    "Search backend %s failed: %s", self._api.provider, str(exc)[:200]
                )
                # A timeout has no message of its own.
                return None, [f"{self._api.provider}: {str(exc) or type(exc).__name__}"]
        raw: list[Mapping[str, Any]] | None = None
        backend_errors: list[str] = []
        for backend in _TEXT_BACKENDS:
            try:
                raw = await asyncio.to_thread(
                    self._fetch_backend, query, max_results, backend
                )
            except Exception as exc:
                raw = None
                backend_errors.append(f"{backend}: {exc}")
                # One line: the error also reaches the run as a search_failed
                # event, and a rate-limit traceback per query floods the CLI.
                logger.warning("Search backend %s failed: %s", backend, str(exc)[:200])
            if raw:
                break
        return raw, backend_errors

    async def aclose(self) -> None:
        if self._api is not None:
            await self._api.aclose()

    def _fetch_backend(
        self,
        query: str,
        max_results: int,
        backend: str,
    ) -> list[Mapping[str, Any]]:
        client = self._ddgs(timeout=12)
        found = client.text(
            query=query,
            region=self._region,
            safesearch=self._safesearch,
            max_results=max_results,
            backend=backend,
        )
        entries: list[Mapping[str, Any]] = [
            {**entry, "href": _direct_url(str(entry.get("href") or ""))} for entry in found
        ]
        usable = [entry for entry in entries if entry["href"]]
        if entries and not usable:
            # An error, so that the next backend is tried and the run can say why.
            raise ValueError("no result links to a page")
        return usable

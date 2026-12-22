from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import xml.etree.ElementTree as ElementTree
from collections import OrderedDict
from itertools import zip_longest
from typing import Any

import aiohttp

from .per_loop import LoopSession, PerLoop
from .normalize import normalize_host
from .search import SearchHit, host_matches

logger = logging.getLogger(__name__)

_ARXIV_URL = "https://export.arxiv.org/api/query"
_OPENALEX_URL = "https://api.openalex.org/works"
_PUBMED_SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
_PUBMED_SUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
_ATOM = "{http://www.w3.org/2005/Atom}"
# arXiv asks API clients to leave 3 seconds between calls.
_ARXIV_INTERVAL_SECONDS = 3.0
# NCBI allows three E-utilities requests a second without an API key. Calls
# spaced exactly that far apart arrive closer together under parallel tasks
# and draw 429s, so the spacing keeps a margin.
_PUBMED_INTERVAL_SECONDS = 0.5
_SNIPPET_CHARS = 400
_TIMEOUT = aiohttp.ClientTimeout(total=20)
_SITE_OPERATOR = re.compile(r"(?<!\w)-?site:[^\s()\[\]]+", re.IGNORECASE)
_EMPTY_GROUP = re.compile(r"\(\s*(?:(?:OR|AND)\s*)*\)", re.IGNORECASE)
_LEADING_BOOL = re.compile(r"\(\s*(?:OR|AND)\b", re.IGNORECASE)
_TRAILING_BOOL = re.compile(r"\b(?:OR|AND)\s*\)", re.IGNORECASE)
# -site: excludes a site, so it never chooses an index; a closing
# parenthesis or comma after a site belongs to the query around it.
_SITE = re.compile(r"(?<![-\w])site:([^\s()\[\],;]+)", re.IGNORECASE)
# Where each index's results live. OpenAlex is absent because it always runs:
# its links include publisher pages, and for gold open-access journals the
# open-access PDF it prefers is on the publisher's own host.
_INDEX_URLS = {
    "arxiv": ("https://arxiv.org/",),
    "pubmed": ("https://pubmed.ncbi.nlm.nih.gov/", "https://pmc.ncbi.nlm.nih.gov/"),
}
# Provider records sometimes carry markup debris after the URL.
_CLEAN_URL = re.compile(r"https?://[^\s<>\"']+")
_RATE_LIMITED_RETRY_SECONDS = 2.0
# A 429 asking for a longer wait than this means the provider's budget is
# spent (keyless OpenAlex allows about 100 searches a day), so the provider
# sits out the wait instead of failing every query until then.
_SPENT_RATE_LIMIT_SECONDS = 60
# Otherwise every query of a run waits out the full timeout on a stalled provider.
_TIMED_OUT_REST_SECONDS = 60
_ERROR_CACHE_MAX = 256
_ARXIV_LUCENE_SPECIAL = re.compile(r'[:"()]+')


class _RateLimitSpent(Exception):
    def __init__(self, seconds: int) -> None:
        super().__init__(f"rate limit spent for {seconds} seconds")
        self.seconds = seconds


class _Throttle:
    """Keeps a minimum interval between calls to one provider across tasks."""

    def __init__(self, interval: float) -> None:
        self._interval = interval
        self._lock = PerLoop(asyncio.Lock)
        self._last = 0.0

    async def wait(self) -> None:
        async with self._lock.get():
            delay = self._last + self._interval - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self._last = time.monotonic()


def _strip_site_operators(query: str) -> str:
    cleaned = _SITE_OPERATOR.sub("", query)
    cleaned = _EMPTY_GROUP.sub(" ", cleaned)
    cleaned = _LEADING_BOOL.sub("(", cleaned)
    cleaned = _TRAILING_BOOL.sub(")", cleaned)
    cleaned = _EMPTY_GROUP.sub(" ", cleaned)
    return " ".join(cleaned.split()) or query


def _clean(text: Any) -> str:
    return " ".join(str(text or "").split())


def _title_key(title: str) -> str:
    """Letters and digits of any script, so punctuation and case never
    separate two records of one paper."""
    return " ".join(re.sub(r"[\W_]+", " ", title.casefold()).split())


def _openalex_abstract(inverted: Any) -> str:
    if not isinstance(inverted, dict):
        return ""
    positions = [
        (position, word)
        for word, indexes in inverted.items()
        for position in indexes or []
        if isinstance(position, int)
    ]
    return " ".join(word for _, word in sorted(positions))


def _openalex_url(work: dict[str, Any]) -> str:
    best = work.get("best_oa_location") or {}
    primary = work.get("primary_location") or {}
    for candidate in (
        best.get("pdf_url"),
        best.get("landing_page_url"),
        primary.get("landing_page_url"),
        work.get("doi"),
    ):
        if isinstance(candidate, str) and _CLEAN_URL.fullmatch(candidate):
            return candidate
    return ""


class ScholarlySearchService:
    """Searches arXiv, OpenAlex, and PubMed and merges their hits.

    It has the same interface as the web search service, so a research task
    sends its queries here as well when papers can answer it. A query's site:
    operators limit it to the providers whose results can be on those sites. A
    provider that fails drops out of that query; the query fails only when all
    the providers that ran do.
    """

    def __init__(self) -> None:
        self._session = LoopSession(
            lambda: aiohttp.ClientSession(
                timeout=_TIMEOUT,
                headers={"User-Agent": "shandu (+https://github.com/jolovicdev/shandu)"},
                trust_env=True,
            )
        )
        self._arxiv_throttle = _Throttle(_ARXIV_INTERVAL_SECONDS)
        self._pubmed_throttle = _Throttle(_PUBMED_INTERVAL_SECONDS)
        self._errors: OrderedDict[str, str] = OrderedDict()
        self._resting_until: dict[str, float] = {}

    def last_error_for(self, query: str, max_results: int) -> str | None:
        return self._errors.get(f"{query}:{max_results}")

    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        terms = _strip_site_operators(query)
        providers = {
            "arxiv": self._search_arxiv,
            "openalex": self._search_openalex,
            "pubmed": self._search_pubmed,
        }
        sites = [
            host
            for site in _SITE.findall(query)
            if (host := normalize_host(site.split("/", 1)[0]))
        ]
        if sites:
            providers = {
                name: search
                for name, search in providers.items()
                if name not in _INDEX_URLS
                or any(host_matches(url, sites) for url in _INDEX_URLS[name])
            }
        now = time.monotonic()
        resting = {name for name in providers if self._resting_until.get(name, 0.0) > now}
        searching = {
            name: search for name, search in providers.items() if name not in resting
        }
        outcomes = await asyncio.gather(
            *(search(query, terms, max_results) for search in searching.values()),
            return_exceptions=True,
        )
        hit_lists: list[list[SearchHit]] = []
        failures = [f"{name}: paused after a rate limit or timeout" for name in sorted(resting)]
        for name, outcome in zip(searching, outcomes):
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):
                    raise outcome
                # A timeout has no message of its own.
                reason = str(outcome) or type(outcome).__name__
                failures.append(f"{name}: {reason}")
                if isinstance(outcome, _RateLimitSpent):
                    seconds = outcome.seconds
                    cause = f"is rate limited for {seconds // 60} minutes"
                elif isinstance(outcome, TimeoutError):
                    seconds = _TIMED_OUT_REST_SECONDS
                    cause = "timed out"
                else:
                    logger.warning("Scholarly search on %s failed: %s", name, reason)
                    continue
                # Queries in flight together all report it; one warning covers them.
                failed_at = time.monotonic()
                until = self._resting_until.get(name, 0.0)
                self._resting_until[name] = max(until, failed_at + seconds)
                if until <= failed_at:
                    logger.warning(
                        "Scholarly search on %s %s and pauses; the other indexes continue.",
                        name,
                        cause,
                    )
            else:
                hit_lists.append(outcome)
        key = f"{query}:{max_results}"
        if len(failures) == len(providers):
            self._errors[key] = "; ".join(failures)[:300]
            self._errors.move_to_end(key)
            while len(self._errors) > _ERROR_CACHE_MAX:
                self._errors.popitem(last=False)
        else:
            self._errors.pop(key, None)

        merged: list[SearchHit] = []
        seen_titles: set[str] = set()
        for round_hits in zip_longest(*hit_lists):
            for hit in round_hits:
                if hit is None:
                    continue
                title_key = _title_key(hit.title)
                if title_key in seen_titles:
                    continue
                # A title of punctuation alone says nothing about identity.
                if title_key:
                    seen_titles.add(title_key)
                merged.append(hit)
        return merged[:max_results]

    async def aclose(self) -> None:
        await self._session.aclose()

    @staticmethod
    def _raise_for_status(response: aiohttp.ClientResponse) -> None:
        # Never embed response.url query parameters (which can carry API keys).
        if response.status >= 400:
            reason = f" {response.reason}" if response.reason else ""
            safe_url = str(response.url.with_query(None))
            raise RuntimeError(f"HTTP {response.status}{reason} from {safe_url}")

    def _throttle_for(self, url: str) -> _Throttle | None:
        if url == _ARXIV_URL:
            return self._arxiv_throttle
        if url in (_PUBMED_SEARCH_URL, _PUBMED_SUMMARY_URL):
            return self._pubmed_throttle
        return None

    async def _get(self, url: str, params: dict[str, Any]) -> str:
        session = await self._session.get()
        throttle = self._throttle_for(url)
        retried = False
        while True:
            if throttle is not None:
                await throttle.wait()
            async with session.get(url, params=params) as response:
                # A Retry-After given as an HTTP date counts as a short wait;
                # the providers searched here send seconds.
                header = response.headers.get("Retry-After", "").strip()
                seconds = int(header) if header.isdigit() else 0
                if response.status == 429 and seconds > _SPENT_RATE_LIMIT_SECONDS:
                    raise _RateLimitSpent(seconds)
                if response.status != 429 or retried:
                    self._raise_for_status(response)
                    return await response.text()
            # One retry covers the short rate-limit bursts these APIs return
            # under parallel tasks.
            await asyncio.sleep(max(_RATE_LIMITED_RETRY_SECONDS, seconds))
            retried = True

    async def _search_arxiv(
        self, query: str, terms: str, max_results: int
    ) -> list[SearchHit]:
        safe_terms = " ".join(_ARXIV_LUCENE_SPECIAL.sub(" ", terms).split()) or terms
        feed = ElementTree.fromstring(
            await self._get(
                _ARXIV_URL,
                {
                    "search_query": f"all:{safe_terms}",
                    "max_results": max_results,
                    "sortBy": "relevance",
                },
            )
        )
        hits: list[SearchHit] = []
        for entry in feed.findall(f"{_ATOM}entry"):
            url = _clean(entry.findtext(f"{_ATOM}id")).replace("http://", "https://", 1)
            title = _clean(entry.findtext(f"{_ATOM}title"))
            if not url or not title or "/api/errors" in url:
                continue
            hits.append(
                SearchHit(
                    query=query,
                    url=url,
                    title=title,
                    snippet=_clean(entry.findtext(f"{_ATOM}summary"))[:_SNIPPET_CHARS],
                    published_at=_clean(entry.findtext(f"{_ATOM}published")),
                )
            )
        return hits

    async def _search_openalex(
        self, query: str, terms: str, max_results: int
    ) -> list[SearchHit]:
        params: dict[str, Any] = {
            "search": terms,
            "per_page": max_results,
            "select": "display_name,doi,publication_date,abstract_inverted_index,"
            "best_oa_location,primary_location",
        }
        api_key = os.getenv("OPENALEX_API_KEY", "").strip()
        if api_key:
            params["api_key"] = api_key
        payload = json.loads(await self._get(_OPENALEX_URL, params))
        hits: list[SearchHit] = []
        for work in payload.get("results") or []:
            title = _clean(work.get("display_name"))
            url = _openalex_url(work)
            if not title or not url:
                continue
            hits.append(
                SearchHit(
                    query=query,
                    url=url,
                    title=title,
                    snippet=_openalex_abstract(work.get("abstract_inverted_index"))[
                        :_SNIPPET_CHARS
                    ],
                    published_at=work.get("publication_date"),
                )
            )
        return hits

    async def _search_pubmed(
        self, query: str, terms: str, max_results: int
    ) -> list[SearchHit]:
        common: dict[str, Any] = {"db": "pubmed", "retmode": "json", "tool": "shandu"}
        api_key = os.getenv("NCBI_API_KEY", "").strip()
        if api_key:
            common["api_key"] = api_key
        found = json.loads(
            await self._get(
                _PUBMED_SEARCH_URL,
                {**common, "term": terms, "retmax": max_results, "sort": "relevance"},
            )
        )
        ids = [str(pmid) for pmid in (found.get("esearchresult") or {}).get("idlist") or []]
        if not ids:
            return []
        summary = json.loads(
            await self._get(
                _PUBMED_SUMMARY_URL,
                {**common, "id": ",".join(ids)},
            )
        )
        documents = summary.get("result") or {}
        hits: list[SearchHit] = []
        for pmid in ids:
            document = documents.get(pmid) or {}
            title = _clean(document.get("title"))
            if not title:
                continue
            # PubMed article pages answer plain fetches with a cookie
            # challenge; the free full text on PMC reads cleanly.
            pmc_id = next(
                (
                    str(article.get("value"))
                    for article in document.get("articleids") or []
                    if article.get("idtype") == "pmc"
                    and str(article.get("value", "")).startswith("PMC")
                ),
                None,
            )
            hits.append(
                SearchHit(
                    query=query,
                    url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc_id}/"
                    if pmc_id
                    else f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    title=title,
                    snippet=", ".join(
                        part
                        for part in (
                            _clean(document.get("fulljournalname")),
                            _clean(document.get("pubdate")),
                        )
                        if part
                    ),
                    # Not sortpubdate, which fills an unknown month or
                    # day with 01 and so dates a paper earlier than it is.
                    published_at=document.get("pubdate"),
                )
            )
        return hits

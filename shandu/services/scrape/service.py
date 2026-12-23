from __future__ import annotations

import asyncio
import ipaddress
import logging
import math
import random
import re
import socket
from collections import OrderedDict
from collections.abc import Callable
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

import aiohttp

from ...config import config
from ..normalize import iso_date
from ..per_loop import LoopSession, PerLoop
from ..throttle import EUTILS_URL, eutils_throttle
from .article import _extract_html
from .constants import (
    _HEADERS,
    _MAX_DOWNLOAD_BYTES,
    _RETRYABLE_STATUSES,
    _USER_AGENTS,
)
from .documents import _parse_csv, _parse_docx, _parse_plaintext, _parse_xlsx
from .models import PageLink, ScrapedPage, _ExtractionResult, _FetchResult, _ParseError
from .page_metadata import _extract_links, _parse_html
from .pdf import _parse_pdf
from .response import _detect_fetch_error, _error_for_status, _guess_format
from .scheduler import _DomainScheduler
from .text import _decode_text_bytes

logger = logging.getLogger(__name__)

_PAGE_CACHE_MAX = 128
_BLOCKED_PRIVATE_FETCH_ERROR = "blocked_private_host"
_MAX_REDIRECT_HOPS = 5
_MAX_RETRY_AFTER_SECONDS = 30.0
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_DOC_PARSERS: dict[str, tuple[Callable[..., _ExtractionResult], bool]] = {
    "pdf": (_parse_pdf, False),
    "docx": (_parse_docx, False),
    "xlsx": (_parse_xlsx, False),
    "csv": (_parse_csv, True),
    "txt": (_parse_plaintext, True),
    "md": (_parse_plaintext, True),
}


class _PrivateAddressError(aiohttp.ClientError):
    """Every resolved address for a host is non-public."""


def _ip_is_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or getattr(ip, "is_site_local", False)
    ):
        return False
    return ip.is_global


def _parse_ip_literal(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(value)
    except ValueError:
        pass
    try:
        return ipaddress.ip_address(socket.inet_ntoa(socket.inet_aton(value)))
    except (OSError, ValueError):
        return None


def _record_host_is_public(value: str) -> bool:
    ip = _parse_ip_literal(value)
    return ip is not None and _ip_is_public(ip)


def _host_of(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _url_blocked(url: str) -> bool:
    """No host, or a non-public address literal; names are checked once resolved."""
    host = _host_of(url)
    if not host:
        return True
    ip = _parse_ip_literal(host)
    return ip is not None and not _ip_is_public(ip)


class _PublicAddressConnector(aiohttp.TCPConnector):
    async def _resolve_host(
        self, host: str, port: int, traces: Any = None
    ) -> list[Any]:
        records = await super()._resolve_host(host, port, traces=traces)
        public = [
            record
            for record in records
            if _record_host_is_public(str(record.get("host", "")))
        ]
        if not public:
            raise _PrivateAddressError(f"blocked non-public address for {host}")
        return public


async def _proxy_target_blocked(url: str) -> bool:
    try:
        parts = urlsplit(url)
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return True
    host = parts.hostname or ""
    if not host:
        return True
    resolver = aiohttp.DefaultResolver()
    try:
        try:
            records = await resolver.resolve(host, port, family=socket.AF_UNSPEC)
        except Exception:
            # This check is the only private-address guard on the proxy
            # path, so an unresolvable host is refused.
            return True
        return not records or not all(
            _record_host_is_public(str(record.get("host", ""))) for record in records
        )
    finally:
        await resolver.close()


async def _read_limited_response(response: aiohttp.ClientResponse) -> bytes | None:
    if (response.content_length or 0) > _MAX_DOWNLOAD_BYTES:
        return None
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.content.iter_chunked(64 * 1024):
        total += len(chunk)
        if total > _MAX_DOWNLOAD_BYTES:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def canonicalize_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned or not cleaned.lower().startswith(("http://", "https://")):
        return ""
    try:
        parts = urlsplit(cleaned)
        _ = parts.port
    except ValueError:
        return ""
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        return ""
    netloc = parts.netloc.lower()
    path = parts.path or "/"
    return urlunsplit((scheme, netloc, path, parts.query, ""))


_ARXIV_ABSTRACT_URL = re.compile(r"^https?://(?:www\.)?arxiv\.org/abs/(?P<paper>[^?#]+)")
_PUBMED_URL = re.compile(r"^https?://pubmed\.ncbi\.nlm\.nih\.gov/(?P<pmid>\d+)/?$")
_PUBMED_RECORD_URL = (
    f"{EUTILS_URL}/efetch.fcgi"
    "?db=pubmed&rettype=abstract&retmode=text&tool=shandu&id="
)


def _fulltext_url(url: str) -> str:
    # An arXiv abstract page holds only the abstract; the paper is the PDF.
    match = _ARXIV_ABSTRACT_URL.match(url)
    if match:
        return f"https://arxiv.org/pdf/{match['paper']}"
    # PubMed answers a plain fetch with a cookie wall; its API serves the abstract.
    match = _PUBMED_URL.match(url)
    if match:
        return f"{_PUBMED_RECORD_URL}{match['pmid']}"
    return url


def _pubmed_page(url: str, record: ScrapedPage) -> ScrapedPage:
    """A PubMed API record as the article page it describes. The record opens
    with "1. Journal. 2024 Mar 7;390(10):900-910. doi: ..." and then the title."""
    citation, _, rest = record.text.partition("\n\n")
    published = re.search(r"\. (\d{4}(?: [A-Z][a-z]{2}(?: \d{1,2})?)?)[;. ]", citation)
    return record.model_copy(
        update={
            "url": url,
            "domain": _host_of(url),
            "title": " ".join(rest.partition("\n\n")[0].split()) or url,
            "published_at": iso_date(published[1]) if published else None,
        }
    )


def _extract_html_page(html: str, final_url: str) -> tuple[_ExtractionResult, list[PageLink]]:
    document = _parse_html(html)
    result = _extract_html(html, document=document)
    links = _extract_links(html, final_url, document=document)
    return result, links


def _parse_retry_after(header: str | None) -> float | None:
    text = (header or "").strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    return min(seconds, _MAX_RETRY_AFTER_SECONDS)


def _failed_page(
    url: str,
    fetch_error: str = "scrape_failed",
    *,
    domain: str | None = None,
    status: int | None = None,
) -> ScrapedPage:
    return ScrapedPage(
        requested_url=url,
        url=url,
        title=url,
        text="",
        domain=_host_of(url) if domain is None else domain,
        fetch_error=fetch_error,
        http_status=status,
    )


class ScrapeService:
    def __init__(self) -> None:
        self._timeout = int(config.get("scraper", "timeout", 20))
        self._max_concurrent = int(config.get("scraper", "max_concurrent", 5))
        self._proxy = config.get("scraper", "proxy")
        self._semaphore = PerLoop(
            lambda: asyncio.Semaphore(max(1, min(self._max_concurrent, 12)))
        )
        self._domain_scheduler = _DomainScheduler(
            max_concurrent_per_domain=int(config.get("scraper", "max_concurrent_per_domain")),
            base_delay=float(config.get("scraper", "domain_base_delay")),
        )
        self._max_attempts = max(1, min(int(config.get("scraper", "max_attempts")), 5))
        self._page_cache: OrderedDict[str, ScrapedPage] = OrderedDict()
        self._inflight: dict[str, asyncio.Task[ScrapedPage]] = {}
        self._session = LoopSession(self._new_session)

    async def scrape_many(self, urls: list[str]) -> tuple[list[ScrapedPage], int]:
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in urls:
            url = canonicalize_url(raw)
            if not url or url in seen:
                continue
            seen.add(url)
            normalized.append(url)
        if not normalized:
            return [], 0
        results = await asyncio.gather(
            *(self.scrape(url) for url in normalized), return_exceptions=True
        )
        pages: list[ScrapedPage] = []
        for url, result in zip(normalized, results):
            if isinstance(result, ScrapedPage):
                pages.append(result)
            elif isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                pages.append(_failed_page(url))
        missed = sum(1 for p in pages if p.fetch_error is not None)
        return pages, missed

    async def scrape(
        self,
        url: str,
        session: aiohttp.ClientSession | None = None,
    ) -> ScrapedPage:
        normalized_url = canonicalize_url(url)
        if not normalized_url:
            return _failed_page(url)

        cached = self._page_cache.get(normalized_url)
        if cached is not None:
            self._page_cache.move_to_end(normalized_url)
            return cached

        task = self._inflight.get(normalized_url)
        if task is None:
            task = asyncio.create_task(self._do_scrape(normalized_url, session))
            self._inflight[normalized_url] = task

            def _cleanup(finished: asyncio.Task[ScrapedPage]) -> None:
                self._inflight.pop(normalized_url, None)
                if not finished.cancelled():
                    finished.exception()

            task.add_done_callback(_cleanup)
        # Shielded so that one caller's cancellation leaves the fetch the
        # other callers wait on running.
        return await asyncio.shield(task)

    async def _do_scrape(
        self,
        url: str,
        session: aiohttp.ClientSession | None = None,
    ) -> ScrapedPage:
        page = await self._scrape_with_retry(url, session or await self._session.get())
        if page.fetch_error is None:
            self._store_page(url, page)
            final_key = canonicalize_url(page.url)
            if final_key != url:
                self._store_page(final_key, page.model_copy(update={"requested_url": final_key}))
        return page

    def _store_page(self, key: str, page: ScrapedPage) -> None:
        self._page_cache[key] = page
        self._page_cache.move_to_end(key)
        while len(self._page_cache) > _PAGE_CACHE_MAX:
            self._page_cache.popitem(last=False)

    async def _scrape_with_retry(
        self, url: str, session: aiohttp.ClientSession
    ) -> ScrapedPage:
        for attempt in range(self._max_attempts):
            result = await self._fetch_one(url, session, attempt)
            # A host that timed out gets one retry, not the full budget.
            timed_out = result.page.fetch_error == "timeout"
            limit = min(2, self._max_attempts) if timed_out else self._max_attempts
            if not result.retryable or attempt >= limit - 1:
                break
            await asyncio.sleep(
                result.retry_after
                if result.retry_after is not None
                else self._backoff_delay(attempt)
            )
        return result.page

    def _backoff_delay(self, attempt: int) -> float:
        return 2**attempt + random.random()

    async def _fetch_one(
        self,
        url: str,
        session: aiohttp.ClientSession,
        attempt: int,
    ) -> _FetchResult:
        request_url = _fulltext_url(url)
        hop = 0
        while True:
            outcome = await self._fetch_single_request(
                url, request_url, session, attempt, hop
            )
            if isinstance(outcome, _FetchResult):
                if request_url.startswith(_PUBMED_RECORD_URL) and not outcome.page.fetch_error:
                    outcome.page = _pubmed_page(url, outcome.page)
                return outcome
            request_url = outcome
            hop += 1

    async def _fetch_single_request(
        self,
        url: str,
        request_url: str,
        session: aiohttp.ClientSession,
        attempt: int,
        hop: int,
    ) -> _FetchResult | str:
        domain = _host_of(request_url)

        def failed(
            fetch_error: str = "scrape_failed",
            status: int | None = None,
            retryable: bool = False,
            retry_after: float | None = None,
        ) -> _FetchResult:
            page = _failed_page(url, fetch_error, domain=domain, status=status)
            return _FetchResult(page, retryable=retryable, retry_after=retry_after)

        # Through a proxy the connector never sees the target, so it is
        # resolved and checked here.
        if _url_blocked(request_url) or (
            self._proxy and await _proxy_target_blocked(request_url)
        ):
            logger.warning("Refusing to fetch URL with non-public host: %s", request_url)
            return failed(_BLOCKED_PRIVATE_FETCH_ERROR)

        await self._domain_scheduler.acquire(domain)
        try:
            async with self._semaphore.get():
                if request_url.startswith(EUTILS_URL):
                    await eutils_throttle.wait()
                try:
                    headers = dict(_HEADERS)
                    if attempt > 0:
                        headers["User-Agent"] = _USER_AGENTS[attempt % len(_USER_AGENTS)]

                    kwargs: dict[str, Any] = {"allow_redirects": False, "headers": headers}
                    if self._proxy:
                        kwargs["proxy"] = self._proxy

                    async with session.get(request_url, **kwargs) as response:
                        status = response.status

                        if status in _REDIRECT_STATUSES:
                            if hop >= _MAX_REDIRECT_HOPS:
                                return failed(status=status)
                            location = response.headers.get("location", "")
                            try:
                                next_url = (
                                    canonicalize_url(urljoin(request_url, location))
                                    if location
                                    else ""
                                )
                            except ValueError:
                                next_url = ""
                            return next_url or failed(status=status)

                        if status in _RETRYABLE_STATUSES:
                            self._domain_scheduler.bump_backoff(domain)
                            retry_after = (
                                _parse_retry_after(response.headers.get("Retry-After"))
                                if status == 429
                                else None
                            )
                            return failed(
                                _error_for_status(status),
                                status,
                                retryable=True,
                                retry_after=retry_after,
                            )

                        if status >= 400:
                            return failed(_error_for_status(status), status)

                        self._domain_scheduler.reset_backoff(domain)

                        content_type = response.headers.get("content-type", "").lower()
                        final_url = canonicalize_url(str(response.url)) or request_url
                        fmt = _guess_format(final_url, content_type)
                        if fmt != "html" and fmt not in _DOC_PARSERS:
                            return failed("non_text_content", status)

                        data = await _read_limited_response(response)
                        if data is None:
                            return failed("non_text_content", status)

                        links: list[PageLink] = []
                        fetch_error = None
                        if fmt == "html":
                            html = _decode_text_bytes(
                                data, response.charset, inspect_html_meta=True
                            )
                            result, links = await asyncio.to_thread(
                                _extract_html_page, html, final_url
                            )
                            fetch_error = _detect_fetch_error(html, result.text)
                            if not result.text.strip():
                                fetch_error = fetch_error or "empty_content"
                        else:
                            parser, takes_charset = _DOC_PARSERS[fmt]
                            args = (data, response.charset) if takes_charset else (data,)
                            try:
                                result = await asyncio.to_thread(parser, *args)
                            except _ParseError as exc:
                                return failed(exc.fetch_error, status)
                        return _FetchResult(
                            ScrapedPage(
                                requested_url=url,
                                url=final_url,
                                title=result.title or final_url,
                                text=result.text,
                                blocks=result.blocks,
                                links=links,
                                domain=_host_of(final_url),
                                site_name=result.site_name,
                                published_at=result.published_at,
                                content_type=content_type,
                                fetch_error=fetch_error,
                                http_status=status,
                            )
                        )

                except asyncio.TimeoutError:
                    logger.warning(
                        "Scrape timeout: %s (timeout=%ss, attempt=%s)",
                        request_url,
                        self._timeout,
                        attempt + 1,
                    )
                    return failed("timeout", retryable=True)
                except aiohttp.ClientResponseError as exc:
                    # A proxy that refuses CONNECT raises with its status.
                    retryable = exc.status in _RETRYABLE_STATUSES
                    if retryable:
                        self._domain_scheduler.bump_backoff(domain)
                    return failed(_error_for_status(exc.status), exc.status, retryable)
                except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError) as exc:
                    logger.warning("Retryable scrape exception for %s: %s", request_url, exc)
                    return failed(retryable=True)
                except _PrivateAddressError:
                    logger.warning(
                        "Refusing to fetch URL with non-public host: %s", request_url
                    )
                    return failed(_BLOCKED_PRIVATE_FETCH_ERROR)
                except Exception as exc:
                    logger.warning("Scrape exception for %s: %s", request_url, exc)
                    return failed()
        finally:
            await self._domain_scheduler.release(domain)

    def _new_session(self) -> aiohttp.ClientSession:
        # With a proxy the connector only resolves the operator-configured
        # proxy host, so targets are validated by precheck instead.
        connector_cls: type[aiohttp.TCPConnector] = (
            aiohttp.TCPConnector if self._proxy else _PublicAddressConnector
        )
        connector = connector_cls(
            limit=max(8, self._max_concurrent * 4), ttl_dns_cache=300
        )
        return aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self._timeout), connector=connector
        )

    async def aclose(self) -> None:
        await self._session.aclose()

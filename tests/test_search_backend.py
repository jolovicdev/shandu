from __future__ import annotations

import asyncio
import threading
import time
from unittest import mock

from shandu.services.search import SearchService


def test_search_service_constructs() -> None:
    service = SearchService()
    assert service.last_error is None
    assert service._cache == {}
    assert service._inflight == {}
    assert service._region
    assert service._safesearch
    assert service._get_cached(service._cache_key("q", 3)) is None


def test_the_search_names_only_engines_ddgs_has_and_falls_back_to_all_of_them() -> None:
    from ddgs.engines import ENGINES

    from shandu.services.search import _TEXT_BACKENDS

    primary, fallback = _TEXT_BACKENDS
    enabled = ENGINES["text"].keys()
    # ddgs drops a disabled engine from the list without an error, and a search
    # left with one engine comes back empty whenever that one is down.
    assert len(enabled & set(primary.split(","))) >= 2
    assert fallback == "auto"


class _LinksClient:
    """Answers each backend in turn with results that have these links."""

    def __init__(self, *links: list[str]) -> None:
        self._links = list(links)

    def text(self, **_):
        return [{"href": href, "title": "t", "body": "b"} for href in self._links.pop(0)]


def _searched(*links: list[str]) -> tuple[SearchService, list[str]]:
    service = SearchService()
    client = _LinksClient(*links)
    service._ddgs = lambda *, timeout: client
    with mock.patch("shandu.services.search._SEARCH_RETRY_DELAY_SECONDS", 0):
        hits = asyncio.run(service.search("q", 5))
    return service, [hit.url for hit in hits]


def test_a_click_through_link_becomes_the_page_it_leads_to() -> None:
    _, urls = _searched(
        [
            "//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2Fp%3Fx%3D1%26y%3D2&rut=9f",
            "https://duckduckgo.com/l/?uddg=https://b.example/&rut=9f",
            "https://c.example/l/?uddg=https://elsewhere.example/",
        ]
    )

    assert urls == [
        "https://a.example/p?x=1&y=2",
        "https://b.example/",
        "https://c.example/l/?uddg=https://elsewhere.example/",
    ]


def test_a_result_that_links_to_no_page_is_dropped() -> None:
    _, urls = _searched(["/go/v1/abc", "", "//duckduckgo.com/l/?rut=9f", "https://a.example/"])

    assert urls == ["https://a.example/"]


def test_a_backend_whose_links_all_lead_nowhere_gives_way_to_the_next() -> None:
    _, urls = _searched(["/go/v1/abc"], ["https://a.example/"])

    assert urls == ["https://a.example/"]


def test_a_search_whose_links_all_lead_nowhere_says_so() -> None:
    service, urls = _searched(*[["/go/v1/abc"]] * 4)

    assert urls == []
    assert "no result links to a page" in (service.last_error_for("q", 5) or "")


def test_search_cache_evicts_oldest() -> None:
    from shandu.services.search import _SEARCH_CACHE_MAX

    service = SearchService()
    for i in range(_SEARCH_CACHE_MAX + 5):
        service._set_cached(f"k{i}", [])
    assert len(service._cache) == _SEARCH_CACHE_MAX
    assert "k0" not in service._cache
    assert f"k{_SEARCH_CACHE_MAX + 4}" in service._cache


class _BlockingClient:
    def __init__(self, tracker: dict[str, int], lock: threading.Lock) -> None:
        self._tracker = tracker
        self._lock = lock

    def text(self, *, query, region, safesearch, max_results, backend):
        del region, safesearch, max_results, backend
        with self._lock:
            self._tracker["active"] += 1
            self._tracker["peak"] = max(
                self._tracker["peak"], self._tracker["active"]
            )
        try:
            time.sleep(0.05)
        finally:
            with self._lock:
                self._tracker["active"] -= 1
        return [{"href": f"https://x.example/{query}", "title": "t", "body": "b"}]


def test_search_service_bounds_concurrent_backend_calls() -> None:
    tracker = {"active": 0, "peak": 0}
    lock = threading.Lock()
    service = SearchService()
    service._ddgs = lambda *, timeout: _BlockingClient(tracker, lock)

    async def run_all() -> None:
        await asyncio.gather(
            *(service.search(f"query-{index}", 3) for index in range(6))
        )

    asyncio.run(run_all())

    assert 1 < tracker["peak"] <= 4


class _SlowClient:
    def __init__(self) -> None:
        self.calls = 0

    def text(self, *, query, region, safesearch, max_results, backend):
        del query, region, safesearch, max_results, backend
        self.calls += 1
        time.sleep(0.05)
        return [{"href": "https://x.example/a", "title": "t", "body": "b"}]


def test_cancelling_one_searcher_leaves_the_shared_search_to_the_others() -> None:
    service = SearchService()
    client = _SlowClient()
    service._ddgs = lambda *, timeout: client

    async def run_all() -> tuple[asyncio.Task, list]:
        first = asyncio.create_task(service.search("q", 3))
        second = asyncio.create_task(service.search("q", 3))
        await asyncio.sleep(0.01)
        first.cancel()
        third = asyncio.create_task(service.search("q", 3))
        results = await asyncio.gather(second, third)
        await asyncio.gather(first, return_exceptions=True)
        await asyncio.sleep(0)
        return first, results

    first, results = asyncio.run(run_all())

    assert first.cancelled()
    assert [[hit.url for hit in hits] for hits in results] == [["https://x.example/a"]] * 2
    assert client.calls == 1
    assert service._inflight == {}


class _FlakyClient:
    def __init__(self) -> None:
        self.calls = 0

    def text(self, *, query, region, safesearch, max_results, backend):
        del query, region, safesearch, max_results, backend
        self.calls += 1
        if self.calls <= 2:
            raise RuntimeError("429 rate limited")
        return [{"href": "https://x.example/a", "title": "t", "body": "b"}]


def test_search_service_retries_once_after_backend_errors() -> None:
    service = SearchService()
    client = _FlakyClient()
    service._ddgs = lambda *, timeout: client

    with mock.patch(
        "shandu.services.search._SEARCH_RETRY_DELAY_SECONDS", 0
    ):
        hits = asyncio.run(service.search("q", 3))

    assert [hit.url for hit in hits] == ["https://x.example/a"]
    assert client.calls == 3
    assert service.last_error is None


class _CountingEmptyClient:
    def __init__(self) -> None:
        self.calls = 0

    def text(self, *, query, region, safesearch, max_results, backend):
        del query, region, safesearch, max_results, backend
        self.calls += 1
        return []


def test_search_service_does_not_retry_empty_results() -> None:
    from shandu.services.search import _TEXT_BACKENDS

    service = SearchService()
    client = _CountingEmptyClient()
    service._ddgs = lambda *, timeout: client

    hits = asyncio.run(service.search("q", 3))

    assert hits == []
    assert client.calls == len(_TEXT_BACKENDS)
    assert service.last_error is None

from __future__ import annotations

import asyncio

from shandu.services.scrape import ScrapeService, ScrapedPage
from shandu.services.scrape.extraction import _extract_html
from shandu.services.scrape.models import _FetchResult
from shandu.services.scrape.service import _canonicalize_url


def test_scrape_service_canonicalizes_urls() -> None:
    canonical = _canonicalize_url("https://example.com/path?a=1#section")
    assert canonical == "https://example.com/path?a=1"


def test_scrape_service_extracts_main_content_and_drops_noise() -> None:
    result = _extract_html(
        """
        <html>
          <head>
            <title>Sample Article</title>
            <script>const token = "ignore me"</script>
          </head>
          <body>
            <header>header nav</header>
            <article>
              <p>This is a long paragraph that should be included in the extracted output because it is informative and content-rich.</p>
              <p>This is another long paragraph with additional context about the same topic and enough length to pass filtering.</p>
            </article>
          </body>
        </html>
        """
    )
    assert result.title == "Sample Article"
    assert "informative and content-rich" in result.text
    assert "ignore me" not in result.text
    assert "header nav" not in result.text


def test_safe_decode_falls_back_on_unknown_charset() -> None:
    from shandu.services.scrape.service import _safe_decode

    data = b"<html><body>ok</body></html>"
    assert _safe_decode(data, "utf-8") == "<html><body>ok</body></html>"
    assert _safe_decode(data, "utf8mb4") == "<html><body>ok</body></html>"
    assert _safe_decode(data, None) == "<html><body>ok</body></html>"


def test_arxiv_abstract_url_fetches_the_pdf() -> None:
    service = ScrapeService()
    fetched: list[tuple[str, str]] = []

    async def fake_request(url, request_url, session, attempt, hop):
        del session, attempt, hop
        fetched.append((url, request_url))
        return _FetchResult(
            ScrapedPage(requested_url=url, url=request_url, title="t", text="t", domain="d"),
            retryable=False,
        )

    service._fetch_single_request = fake_request  # type: ignore[assignment]

    async def run() -> None:
        await service._fetch_one("https://arxiv.org/abs/2405.14366v2", object(), 0)
        await service._fetch_one("https://example.com/abs/2405.14366", object(), 0)

    asyncio.run(run())
    assert fetched == [
        ("https://arxiv.org/abs/2405.14366v2", "https://arxiv.org/pdf/2405.14366v2"),
        ("https://example.com/abs/2405.14366", "https://example.com/abs/2405.14366"),
    ]


def test_scrape_many_reuses_one_session() -> None:
    service = ScrapeService()
    created: list[object] = []
    used: list[object] = []

    class FakeSession:
        closed = False

        async def close(self) -> None:
            self.closed = True

    async def fake_get_session() -> object:
        session = FakeSession()
        created.append(session)
        return session

    async def fake_scrape(url: str, session: object = None) -> ScrapedPage:
        used.append(session)
        return ScrapedPage(requested_url=url, url=url, title=url, text="t", domain="d")

    service._get_session = fake_get_session  # type: ignore[assignment]
    service.scrape = fake_scrape  # type: ignore[assignment]

    async def run() -> None:
        await service.scrape_many(["https://example.com/1"])
        await service.scrape_many(["https://example.com/2"])

    asyncio.run(run())
    assert len(created) == 1
    assert used[0] is used[1]


def test_scrape_does_not_close_caller_session() -> None:
    service = ScrapeService()

    class FakeSession:
        closed = False

        async def close(self) -> None:
            self.closed = True

        def get(self, *args, **kwargs):
            class FakeResponse:
                url = "https://example.com/"
                headers = {"content-type": "text/html"}
                status = 200

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    pass

                async def text(self, errors=None):
                    return "<html><body><p>enough words here to pass the content filter easily</p></body></html>"

            return FakeResponse()

    session = FakeSession()
    asyncio.run(service.scrape("https://example.com", session=session))
    assert session.closed is False


def test_cancelling_one_scraper_leaves_the_shared_fetch_to_the_others() -> None:
    service = ScrapeService()
    fetched: list[str] = []

    async def fake_do_scrape(url: str, session: object = None) -> ScrapedPage:
        fetched.append(url)
        await asyncio.sleep(0.05)
        return ScrapedPage(requested_url=url, url=url, title=url, text="t", domain="d")

    service._do_scrape = fake_do_scrape  # type: ignore[assignment]

    async def run_all() -> tuple[asyncio.Task, list[ScrapedPage]]:
        first = asyncio.create_task(service.scrape("https://example.com/a"))
        second = asyncio.create_task(service.scrape("https://example.com/a"))
        await asyncio.sleep(0.01)
        first.cancel()
        third = asyncio.create_task(service.scrape("https://example.com/a"))
        pages = await asyncio.gather(second, third)
        await asyncio.gather(first, return_exceptions=True)
        await asyncio.sleep(0)
        return first, pages

    first, pages = asyncio.run(run_all())

    assert first.cancelled()
    assert [page.text for page in pages] == ["t", "t"]
    assert fetched == ["https://example.com/a"]
    assert service._inflight == {}


def test_page_cache_evicts_oldest() -> None:
    from shandu.services.scrape.service import _PAGE_CACHE_MAX

    service = ScrapeService()
    for i in range(_PAGE_CACHE_MAX + 10):
        service._store_page(
            f"k{i}",
            ScrapedPage(requested_url=f"k{i}", url=f"k{i}", title="t", text="x", domain="d"),
        )
    assert len(service._page_cache) == _PAGE_CACHE_MAX
    assert "k0" not in service._page_cache
    assert f"k{_PAGE_CACHE_MAX + 9}" in service._page_cache


def test_proxy_ssrf_blocks_mixed_public_and_private_dns(monkeypatch) -> None:
    import ipaddress

    from shandu.services.scrape.service import _ip_is_public, _proxy_target_blocked

    class MixedResolver:
        async def resolve(self, host: str, port: int, family: int = 0):
            import socket

            assert family == socket.AF_UNSPEC
            del host, port
            return [{"host": "93.184.216.34"}, {"host": "127.0.0.1"}]

        async def close(self) -> None:
            pass

    monkeypatch.setattr("shandu.services.scrape.service.aiohttp.DefaultResolver", MixedResolver)
    assert asyncio.run(_proxy_target_blocked("https://dual.example.com/")) is True
    assert _ip_is_public(ipaddress.ip_address("fec0::1")) is False


def test_domain_scheduler_release_survives_cancellation() -> None:
    from shandu.services.scrape.scheduler import _DomainScheduler

    async def run() -> None:
        sched = _DomainScheduler(max_concurrent_per_domain=1, base_delay=0.0)
        await sched.acquire("example.com")
        await sched.release("example.com")
        await asyncio.wait_for(sched.acquire("example.com"), timeout=1.0)
        await sched.release("example.com")

    asyncio.run(run())


def test_scrape_service_handles_malformed_url_in_scrape_many() -> None:
    service = ScrapeService()
    pages, missed = asyncio.run(service.scrape_many(["http://[invalid"]))
    assert pages == [] and missed == 0
    asyncio.run(service.aclose())


def test_one_scrape_service_serves_one_event_loop_after_another() -> None:
    # An engine awaited under asyncio.run twice drives its services from two
    # loops; the concurrency limits must hold in the second one too.
    service = ScrapeService()
    body = " ".join(["informative content sentence"] * 60)

    class FakeResponse:
        status = 200
        headers = {"content-type": "text/html"}
        charset = "utf-8"

        def __init__(self, url: str) -> None:
            self.url = url

        async def __aenter__(self):
            await asyncio.sleep(0.01)
            return self

        async def __aexit__(self, *args):
            return None

        async def read(self) -> bytes:
            return f"<html><head><title>T</title></head><body><p>{body}</p></body></html>".encode()

    class FakeSession:
        closed = False

        def get(self, url, **kwargs):
            return FakeResponse(url)

    async def batch(tag: str) -> list[str | None]:
        # More distinct hosts than the global limit, so its slots run out.
        urls = [f"https://site-{tag}-{index}.example/" for index in range(30)]
        pages = await asyncio.gather(*(service.scrape(url, session=FakeSession()) for url in urls))
        return [page.fetch_error for page in pages]

    assert asyncio.run(batch("a")) == [None] * 30
    assert asyncio.run(batch("b")) == [None] * 30


def test_domain_scheduler_serves_one_event_loop_after_another() -> None:
    from shandu.services.scrape.scheduler import _DomainScheduler

    sched = _DomainScheduler(max_concurrent_per_domain=1, base_delay=0.0)

    async def fetch() -> None:
        await sched.acquire("example.com")
        try:
            await asyncio.sleep(0.01)
        finally:
            await sched.release("example.com")

    async def run() -> None:
        await asyncio.gather(fetch(), fetch(), fetch())

    asyncio.run(run())
    asyncio.run(run())


def test_retry_after_non_finite_bad_ports_empty_batch_and_loop_switch_session_close() -> None:
    from shandu.services.scrape.service import _parse_retry_after, canonicalize_url

    assert _parse_retry_after("nan") is None
    assert _parse_retry_after("NaN") is None
    assert _parse_retry_after("inf") is None
    assert _parse_retry_after("5") == 5.0

    assert canonicalize_url("https://example.com:abc/path") == ""
    assert canonicalize_url("https://example.com:99999/path") == ""
    assert canonicalize_url("https://example.com:443/path") == "https://example.com:443/path"

    service = ScrapeService()
    created: list[object] = []

    class FakeSession:
        def __init__(self) -> None:
            self.closed = False

        async def close(self) -> None:
            self.closed = True

    async def fake_get_session() -> object:
        s = FakeSession()
        created.append(s)
        return s

    service._get_session = fake_get_session  # type: ignore[assignment]

    # Empty scrape_many batch does not allocate a session.
    assert asyncio.run(service.scrape_many([])) == ([], 0)
    assert created == []

    # Switching event loops closes the previous session.
    s1 = asyncio.run(service._shared_session())
    assert s1.closed is False
    s2 = asyncio.run(service._shared_session())
    assert s1.closed is True
    assert s2 is not s1 and s2.closed is False
    asyncio.run(service.aclose())
    assert s2.closed is True


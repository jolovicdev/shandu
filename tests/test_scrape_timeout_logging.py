from __future__ import annotations

import asyncio

from scrape_fakes import FakeResponse, FakeSession

from shandu.services.scrape import ScrapeService
from shandu.services.scrape.service import _MAX_ATTEMPTS

_TEXT = "Hello world this is a test paragraph with enough words to pass filter"
_HTML = f"<html><body><p>{_TEXT}</p></body></html>"


def test_scrape_timeout_surfaces_fetch_error():
    service = ScrapeService()
    session = FakeSession(lambda url: FakeResponse(error=asyncio.TimeoutError()))
    result = asyncio.run(service.scrape("https://example.com", session=session))
    assert result.fetch_error == "timeout"
    # Timeouts get at most one retry: initial attempt + 1 retry.
    assert len(session.requested) == 2


def test_retryable_status_uses_full_attempt_budget():
    service = ScrapeService()
    service._backoff_delay = lambda attempt: 0.0
    session = FakeSession(lambda url: FakeResponse(status=429))
    result = asyncio.run(service.scrape("https://example.com", session=session))
    assert result.http_status == 429
    # 429 is retryable but not a timeout, so it uses the full attempt budget.
    assert len(session.requested) == _MAX_ATTEMPTS


def test_scrape_success_after_retry():
    service = ScrapeService()
    responses = [FakeResponse(error=asyncio.TimeoutError()), FakeResponse(_HTML)]
    session = FakeSession(lambda url: responses.pop(0))
    result = asyncio.run(service.scrape("https://example.com", session=session))
    assert result.fetch_error is None
    assert result.text == _TEXT
    assert len(session.requested) == 2


def test_scrape_success_returns_page_without_retry():
    service = ScrapeService()
    session = FakeSession(lambda url: FakeResponse(_HTML))
    result = asyncio.run(service.scrape("https://example.com", session=session))
    assert result.fetch_error is None
    assert result.text == _TEXT


def test_scrape_cross_task_deduplication():
    service = ScrapeService()
    session = FakeSession(lambda url: FakeResponse(_HTML))
    result1 = asyncio.run(service.scrape("https://example.com", session=session))
    result2 = asyncio.run(service.scrape("https://example.com", session=session))

    assert result1 is result2  # same cached object
    assert len(session.requested) == 1  # only one HTTP call

from __future__ import annotations

import asyncio

import pytest
from scrape_fakes import FakeResponse, FakeSession

from shandu.config import config
from shandu.services.scrape import ScrapeService
from shandu.services.scrape.scheduler import _DomainScheduler

_TEXT = "Hello world this is a test paragraph with enough words to pass filter"
_HTML = f"<html><body><p>{_TEXT}</p></body></html>"


def test_scrape_timeout_surfaces_fetch_error():
    service = ScrapeService()
    session = FakeSession(lambda url: FakeResponse(error=asyncio.TimeoutError()))
    result = asyncio.run(service.scrape("https://example.com", session=session))
    assert result.fetch_error == "timeout"
    # Timeouts get at most one retry: initial attempt + 1 retry.
    assert len(session.requested) == 2


@pytest.mark.parametrize(
    ("saved", "status_attempts", "timeout_attempts"), [(None, 3, 2), (1, 1, 1), (4, 4, 2), (99, 5, 2)]
)
def test_the_configured_attempts_are_kept_within_bounds(
    monkeypatch, saved, status_attempts, timeout_attempts
):
    if saved is not None:
        monkeypatch.setitem(config._config["scraper"], "max_attempts", saved)

    for response, expected in (
        (FakeResponse(status=429), status_attempts),
        (FakeResponse(error=asyncio.TimeoutError()), timeout_attempts),
    ):
        service = ScrapeService()
        service._backoff_delay = lambda attempt: 0.0
        service._domain_scheduler = _DomainScheduler(base_delay=0.0)
        service._domain_scheduler.bump_backoff = lambda domain: None
        session = FakeSession(lambda url: response)
        asyncio.run(service.scrape("https://example.com", session=session))
        assert len(session.requested) == expected


def test_the_configured_site_limits_reach_the_scheduler(monkeypatch):
    usual = ScrapeService()._domain_scheduler
    monkeypatch.setitem(config._config["scraper"], "max_concurrent_per_domain", 1)
    monkeypatch.setitem(config._config["scraper"], "domain_base_delay", 3.0)
    slower = ScrapeService()._domain_scheduler

    assert (usual._max_concurrent, usual._base_delay) == (2, 0.5)
    assert (slower._max_concurrent, slower._base_delay) == (1, 3.0)


def test_retryable_status_uses_full_attempt_budget():
    service = ScrapeService()
    service._backoff_delay = lambda attempt: 0.0
    session = FakeSession(lambda url: FakeResponse(status=429))
    result = asyncio.run(service.scrape("https://example.com", session=session))
    assert result.http_status == 429
    # 429 is retryable but not a timeout, so it uses the full attempt budget.
    assert len(session.requested) == 3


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

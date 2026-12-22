from __future__ import annotations

import asyncio

import pytest

from shandu.config import config
from shandu.services.scholarly import ScholarlySearchService
from shandu.services.search import SearchService
from shandu.services.search_apis import ApiSearchClient

_CASES = {
    "tavily": (
        {"results": [{"url": "https://a.org", "title": "A", "content": "body", "published_date": "2025-01-02"}]},
        ("POST", "https://api.tavily.com/search"),
        ("headers", "Authorization", "Bearer secret"),
        ("json", "max_results", 20),
    ),
    "brave": (
        {"web": {"results": [{"url": "https://a.org", "title": "A", "description": "body", "page_age": "2025-01-02"}]}},
        ("GET", "https://api.search.brave.com/res/v1/web/search"),
        ("headers", "X-Subscription-Token", "secret"),
        ("params", "count", 20),
    ),
    "exa": (
        {"results": [{"url": "https://a.org", "title": "A", "highlights": ["bo", "dy"], "publishedDate": "2025-01-02"}]},
        ("POST", "https://api.exa.ai/search"),
        ("headers", "x-api-key", "secret"),
        ("json", "numResults", 20),
    ),
    "searxng": (
        {"results": [{"url": "https://a.org", "title": "A", "content": "body", "publishedDate": "2025-01-02"}]},
        ("GET", "https://searx.example.org/search"),
        ("params", "format", "json"),
        ("params", "q", "kv cache"),
    ),
}


@pytest.mark.parametrize("provider", sorted(_CASES))
def test_api_client_request_and_mapping(provider) -> None:
    payload, endpoint, *expected = _CASES[provider]
    credential = "https://searx.example.org/" if provider == "searxng" else "secret"
    client = ApiSearchClient(provider, credential)
    seen: dict = {}

    async def fake_request(method, url, **kwargs):
        seen.update(method=method, url=url, **kwargs)
        return payload

    client._request = fake_request
    entries = asyncio.run(client.search("kv cache", 50))

    assert (seen["method"], seen["url"]) == endpoint
    for section, key, value in expected:
        assert seen[section][key] == value
    assert [dict(entry) for entry in entries] == [
        {
            "href": "https://a.org",
            "title": "A",
            "body": "bo dy" if provider == "exa" else "body",
            "published_at": "2025-01-02",
        }
    ]


def test_search_service_uses_configured_api_and_reports_its_failures(monkeypatch) -> None:
    monkeypatch.setitem(config._config["search"], "backend", "tavily")
    monkeypatch.setenv("TAVILY_API_KEY", "secret")
    service = SearchService()
    service._ddgs = None

    async def good(query, max_results):
        return [{"href": "https://a.org", "title": "A", "body": "b", "published_at": "2025-01-02"}]

    service._api.search = good
    hits = asyncio.run(service.search("kv cache", 5))
    assert [(hit.url, hit.published_at) for hit in hits] == [("https://a.org", "2025-01-02")]

    async def down(query, max_results):
        raise ConnectionError("402 payment required")

    service._api.search = down
    assert asyncio.run(service.search("other query", 5)) == []
    assert "tavily" in service.last_error_for("other query", 5)


def test_search_service_without_api_key_falls_back_to_ddgs(monkeypatch, caplog) -> None:
    monkeypatch.setitem(config._config["search"], "backend", "exa")
    monkeypatch.delenv("EXA_API_KEY", raising=False)

    service = SearchService()

    assert service._api is None
    assert "EXA_API_KEY" in caplog.text


def test_search_ignores_none_href_and_exa_none_highlights() -> None:
    client = ApiSearchClient("exa", "key")

    async def fake_request(method, url, **kwargs):
        del method, url, kwargs
        return {"results": [{"url": "https://a.example", "title": "A", "highlights": [None, "good"]}]}

    client._request = fake_request  # type: ignore[method-assign]
    entries = asyncio.run(client.search("q", 5))
    assert entries[0]["body"] == "good"

    service = SearchService()
    service._ddgs = object()  # type: ignore[assignment]

    async def fake_try(query, max_results):
        del query, max_results
        return [{"href": None, "title": "Missing URL", "body": "x"}], []

    service._try_backends = fake_try  # type: ignore[method-assign]
    assert asyncio.run(service.search("q", 5)) == []


def test_search_hits_carry_iso_dates(monkeypatch) -> None:
    service = SearchService()
    raw_dates = ["Tue, 12 Mar 2024 07:00:00 GMT", "2024-05-03T10:00:00", "3 days ago", None]

    async def fake_try(query, max_results):
        return [
            {"href": f"https://a.example/{index}", "title": "A", "body": "b", "published_at": raw}
            for index, raw in enumerate(raw_dates)
        ], []

    service._try_backends = fake_try
    hits = asyncio.run(service.search("q", 5))
    assert [hit.published_at for hit in hits] == ["2024-03-12", "2024-05-03", None, None]


def test_brave_is_asked_for_snippets_without_highlight_markup() -> None:
    client = ApiSearchClient("brave", "key")
    seen: dict = {}

    async def fake_request(method, url, **kwargs):
        seen.update(kwargs)
        return {}

    client._request = fake_request
    asyncio.run(client.search("q", 5))
    assert seen["params"]["text_decorations"] == "false"


def test_search_failure_without_a_message_names_the_exception(monkeypatch) -> None:
    monkeypatch.setitem(config._config["search"], "backend", "tavily")
    monkeypatch.setenv("TAVILY_API_KEY", "secret")
    monkeypatch.setattr("shandu.services.search._SEARCH_RETRY_DELAY_SECONDS", 0)
    service = SearchService()

    async def timed_out(query, max_results):
        raise TimeoutError

    service._api.search = timed_out
    asyncio.run(service.search("q", 5))
    assert service.last_error_for("q", 5) == "tavily: TimeoutError"


@pytest.mark.parametrize("client", [ApiSearchClient("brave", "key"), ScholarlySearchService()])
def test_search_api_sessions_use_the_environments_proxy(client) -> None:
    async def run() -> bool:
        session = await client._session.get()
        await client.aclose()
        return session.trust_env

    assert asyncio.run(run()) is True

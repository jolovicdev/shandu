from __future__ import annotations

import asyncio

import pytest
from fakes import FakeScraper, FakeSearch, ScriptedRuntime, hit, page
from pydantic_ai.exceptions import ModelNotFoundError

from shandu.runtime.models import ProviderRejectedError
from shandu.services.ai_search import AISearchService


class _Runtime(ScriptedRuntime):
    """Keeps the prompt, whose instructions carry the word ceiling."""

    async def call(self, agent, prompt, **options):
        self.prompt = prompt
        return await super().call(agent, prompt, **options)


def _hits():
    return [
        hit("https://a.example/1", "First", "Snippet one"),
        hit("https://b.example/2", "Second", "Snippet two"),
        hit("https://c.example/3", "Third", "Snippet three"),
    ]


def search(runtime, hits=None, scraper=None, web=None, **options):
    service = AISearchService(
        runtime, web or FakeSearch(_hits() if hits is None else hits), scraper or FakeScraper()
    )
    return asyncio.run(service.search("q", **options))


def test_references_are_numbered_in_order_of_use_in_step_with_sources() -> None:
    runtime = ScriptedRuntime(quick_answer="# Answer\n\nLast [3]. Then first [1].", cost="0.01")

    result = search(runtime)

    assert "Last [1]. Then first [2]." in result.answer_markdown
    assert '**[1] c.example** - "Third"' in result.answer_markdown
    assert [source.url for source in result.sources] == [
        "https://c.example/3",
        "https://a.example/1",
    ]
    assert result.run_stats["scraped_pages"] == 3
    assert result.run_stats["usd_spent"] == 0.01
    assert result.run_stats["llm_tokens"] == 110


def test_the_model_reads_numbered_sources_with_the_text_of_the_top_pages() -> None:
    runtime = ScriptedRuntime()
    scraper = FakeScraper(
        page("https://example.com", text="Body of the home page."),
        page("https://b.example/2", fetch_error="blocked_403"),
    )
    hits = [hit("https://example.com", "Home"), *_hits()[1:]]

    search(runtime, hits, scraper, max_pages=2)

    sources = runtime.payloads("quick_answer")[0]["sources"]
    assert [(item["citation_id"], item["text_excerpt"]) for item in sources] == [
        (1, "Body of the home page."),
        (2, ""),
        (3, ""),
    ]


def test_two_spellings_of_one_address_are_one_source_ranked_first() -> None:
    runtime = ScriptedRuntime()
    hits = [hit("https://example.com", "Best hit"), hit("https://example.com/", "Lower hit")]

    search(runtime, hits)

    assert [item["title"] for item in runtime.payloads("quick_answer")[0]["sources"]] == [
        "Best hit"
    ]


@pytest.mark.parametrize(("asked", "results", "pages"), [(99, 20, 10), (-1, 1, 1)])
def test_a_search_stays_within_its_limits(asked, results, pages) -> None:
    runtime, scraper = ScriptedRuntime(), FakeScraper()
    hits = [hit(f"https://example.com/{number}") for number in range(30)]

    search(runtime, hits, scraper, max_results=asked, max_pages=asked)

    assert len(runtime.payloads("quick_answer")[0]["sources"]) == results
    assert [len(batch) for batch in scraper.batches] == [pages]


def test_a_result_with_a_malformed_address_is_no_source() -> None:
    result = search(ScriptedRuntime(), [hit("https://[invalid", "Broken"), *_hits()])

    assert [source.title for source in result.sources] == ["First"]


@pytest.mark.parametrize(
    ("errors", "stats"), [({}, {}), ({"q": "backend down"}, {"search_error": "backend down"})]
)
def test_no_results_says_so_without_calling_the_model(errors, stats) -> None:
    web = FakeSearch()
    web.errors = errors
    runtime = ScriptedRuntime()

    result = search(runtime, web=web)

    assert "The search returned no results." in result.answer_markdown
    assert (result.sources, result.run_stats) == ([], stats)
    assert runtime.calls == []


def test_a_failed_model_call_answers_with_the_search_results() -> None:
    # A reply with nothing in it fails the call once the retries run out.
    result = search(ScriptedRuntime(quick_answer=lambda payload: []))

    assert "- Snippet two [2]" in result.answer_markdown
    assert "## References" in result.answer_markdown
    assert [source.title for source in result.sources] == ["First", "Second", "Third"]
    assert result.run_stats["fallback_reason"]


@pytest.mark.parametrize(
    ("detail_level", "ceiling"), [("concise", 200), ("standard", 500), ("high", 1000)]
)
def test_the_detail_level_caps_the_answers_length(detail_level, ceiling) -> None:
    runtime = _Runtime()

    search(runtime, detail_level=detail_level)

    assert f"under {ceiling} words" in runtime.prompt


def test_an_unknown_model_stops_the_search() -> None:
    runtime = ScriptedRuntime(quick_answer=ModelNotFoundError("test:model", "no such model"))

    with pytest.raises(ProviderRejectedError):
        search(runtime)

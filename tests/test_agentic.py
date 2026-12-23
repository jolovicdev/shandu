from __future__ import annotations

import asyncio

import pytest
from fakes import PLAN, TASK, FakeScraper, FakeSearch, ScriptedRuntime, hit, page
from pydantic_ai.exceptions import ModelAuthenticationError
from pydantic_ai.messages import ToolCallPart, ToolReturnPart
from research_fakes import assignment, traces

from shandu.agents.agentic import AgenticResearcher
from shandu.agents.auditor import CitationAuditor
from shandu.agents.lead import LeadAgent
from shandu.contracts import ResearchRequest
from shandu.orchestrator import Orchestrator
from shandu.runtime.models import ProviderRejectedError
from shandu.services.run_store import UNPRICED, RunStore
from shandu.services.scrape.models import PageLink

_BLOG = "https://blog.example.com/post"
_PAPER = "https://arxiv.org/abs/2501.00001"


class _Runtime(ScriptedRuntime):
    """Keeps what the tools answered the researcher."""

    def __init__(self, *turns, **scripts) -> None:
        super().__init__(researcher=list(turns), **scripts)
        self.replies: list = []

    async def _respond(self, messages, info):
        self.replies += [
            part.content for part in messages[-1].parts if isinstance(part, ToolReturnPart)
        ]
        return await super()._respond(messages, info)


def read(url: str) -> list[ToolCallPart]:
    return [ToolCallPart("read_page", {"url": url})]


def search(query: str, tool: str = "web_search") -> list[ToolCallPart]:
    return [ToolCallPart(tool, {"query": query})]


def agent(runtime, scraper=None, web=None, papers=None) -> AgenticResearcher:
    return AgenticResearcher(
        runtime, web or FakeSearch(), papers or FakeSearch(), scraper or FakeScraper()
    )


class _HangingScraper(FakeScraper):
    async def scrape(self, url):
        if url == _PAPER:
            await asyncio.sleep(5)
        return await super().scrape(url)


class _FreeTurns(_Runtime):
    """The researcher's own model reports no price; the extractor's does."""

    async def _respond(self, messages, info):
        response = await super()._respond(messages, info)
        if self.requests[-1] == "researcher":
            response.usage.cost = None
        return response


def test_every_turn_without_a_price_is_counted_and_no_page_twice(tmp_path) -> None:
    runtime = _FreeTurns(read(_BLOG), read(_PAPER), "Memo.", cost="0.01")
    job = assignment(tmp_path)

    asyncio.run(agent(runtime).gather(job))

    assert job.log.usage.requests == 5
    assert job.log.usage.details[UNPRICED] == 3
    assert float(job.log.usage.cost) == 0.02


def test_the_loop_follows_a_link_to_the_primary_source(tmp_path) -> None:
    runtime = _Runtime(search("kivi"), read(_BLOG), read(_PAPER), "KIVI saves memory.")
    web = FakeSearch([hit(_BLOG, query="kivi", published_at="2026-01-02")])
    scraper = FakeScraper(page(_BLOG, links=[PageLink(url=_PAPER, text="the paper")]))
    events = []

    gathered = asyncio.run(
        agent(runtime, scraper, web).gather(assignment(tmp_path, events=events))
    )

    found, blog, paper = runtime.replies
    assert found == [
        {"url": _BLOG, "title": "Title", "snippet": "Snippet", "published_at": "2026-01-02"}
    ]
    assert blog["links"] == [{"url": _PAPER, "text": "the paper"}]
    assert (paper["evidence"], paper["source_class"]) == ("extracted", "primary")
    assert [record.requested_url for record in gathered.evidence] == [_BLOG, _PAPER]
    assert gathered.evidence[0].search_query == "kivi"
    assert gathered.memo == "KIVI saves memory."
    memo = traces(events, "task_memo")[0]
    assert (memo.metrics["searches"], memo.metrics["reads"]) == (1, 2)
    assert memo.payload["memo"] == "KIVI saves memory."


def test_repeats_are_free_and_a_spent_read_budget_names_the_searches_left(tmp_path) -> None:
    runtime = _Runtime(
        read(_BLOG),
        read(_BLOG),
        read(_PAPER),
        read("https://seen.example.org/a"),
        "memo",
    )
    scraper = FakeScraper()
    job = assignment(tmp_path, claimed={"https://seen.example.org/a"}, max_pages_per_task=1)

    gathered = asyncio.run(agent(runtime, scraper).gather(job))

    first, repeat, over_budget, claimed = runtime.replies
    assert repeat == first
    assert over_budget == (
        "Read budget spent. You can still run 6 searches, or write your memo."
    )
    assert claimed.startswith("Already read in this run")
    assert scraper.batches == [[_BLOG]]
    assert len(gathered.evidence) == 1


def test_a_spent_search_budget_names_the_reads_left(tmp_path) -> None:
    runtime = _Runtime(
        search("first"), search("second"), read(_BLOG), search("third"), "memo"
    )
    web = FakeSearch()

    asyncio.run(
        agent(runtime, web=web).gather(
            assignment(tmp_path, max_searches_per_task=1, max_pages_per_task=1)
        )
    )

    assert web.queries == ["first"]
    assert runtime.replies[1] == (
        "Search budget spent. You can still read 1 pages: read the best results you have, "
        "then write your memo."
    )
    assert runtime.replies[3] == "Budget spent. Stop calling tools and write your memo."


def test_searches_carry_the_included_sites(tmp_path) -> None:
    runtime = _Runtime(search("web"), search("papers", "search_papers"), "memo")
    web, papers = FakeSearch(), FakeSearch()
    job = assignment(tmp_path, include_domains=["arxiv.org", "nih.gov"])

    asyncio.run(agent(runtime, web=web, papers=papers).gather(job))

    assert web.queries == ["web site:arxiv.org", "web site:nih.gov"]
    assert papers.queries == ["papers site:arxiv.org site:nih.gov"]


def test_a_failed_search_tells_the_model_why(tmp_path) -> None:
    runtime = _Runtime(search("q"), "memo")
    web = FakeSearch()
    web.errors["q"] = "backend down"

    asyncio.run(agent(runtime, web=web).gather(assignment(tmp_path)))

    assert runtime.replies == ["Search failed: backend down"]


def test_pages_outside_the_filters_are_refused(tmp_path) -> None:
    moved = "https://arxiv.org/moved"
    old = "https://arxiv.org/old"
    runtime = _Runtime(read("ftp://x"), read(_BLOG), read(moved), read(old), read(_PAPER), "memo")
    scraper = FakeScraper(
        page(_BLOG, requested_url=moved),
        page(old, published_at="2019-01-01"),
    )
    job = assignment(tmp_path, include_domains=["arxiv.org"], since="2024-01-01")

    gathered = asyncio.run(agent(runtime, scraper).gather(job))

    invalid, outside, redirected, dated, _ = runtime.replies
    assert invalid.startswith("Invalid URL")
    assert outside.startswith("Outside the allowed domains")
    assert redirected.startswith("Redirected outside the allowed domains")
    assert dated.startswith("The page is dated before")
    assert scraper.batches == [[moved], [old], [_PAPER]]
    assert [record.requested_url for record in gathered.evidence] == [_PAPER]
    assert job.claimed == {_PAPER}


def test_two_addresses_of_one_page_give_one_record(tmp_path) -> None:
    short = "https://example.com/short"
    runtime = _Runtime(read(_PAPER), read(short), "memo")
    scraper = FakeScraper(page(_PAPER, requested_url=short))

    gathered = asyncio.run(agent(runtime, scraper).gather(assignment(tmp_path)))

    assert runtime.replies[1] == runtime.replies[0]
    assert len(gathered.evidence) == 1


def test_parallel_tasks_do_not_read_one_page_twice(tmp_path) -> None:
    claimed: set[str] = set()
    scraper = FakeScraper()
    first, second = _Runtime(read(_PAPER), "memo"), _Runtime(read(_PAPER), "memo")

    for runtime in (first, second):
        asyncio.run(agent(runtime, scraper).gather(assignment(tmp_path, claimed=claimed)))

    assert scraper.batches == [[_PAPER]]
    assert second.replies[0].startswith("Already read in this run")


def test_a_failed_read_leaves_the_page_for_another_task(tmp_path) -> None:
    claimed: set[str] = set()
    scraper = FakeScraper(page(_BLOG, fetch_error="blocked_403"))
    first, second = _Runtime(read(_BLOG), "memo"), _Runtime(read(_BLOG), "memo")

    for runtime in (first, second):
        asyncio.run(agent(runtime, scraper).gather(assignment(tmp_path, claimed=claimed)))

    assert second.replies == ["Could not read the page (blocked_403)."]
    assert claimed == set()


def test_a_loop_past_its_request_limit_keeps_its_evidence(tmp_path) -> None:
    runtime = _Runtime(read(_BLOG), search("again"))
    job = assignment(tmp_path, max_searches_per_task=1, max_pages_per_task=1)

    gathered = asyncio.run(agent(runtime).gather(job))

    assert [record.requested_url for record in gathered.evidence] == [_BLOG]
    assert gathered.memo == ""
    assert runtime.requests.count("researcher") == 8
    assert job.log.fallback_reasons[0].startswith("researcher:")
    assert "request_limit" in job.log.fallback_reasons[0]


def test_a_loop_past_its_time_limit_keeps_its_evidence_and_frees_the_unread_page(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr("shandu.agents.agentic.RESEARCHER_SECONDS", 0.2)
    runtime = _Runtime(read(_BLOG), read(_PAPER), "memo")
    job = assignment(tmp_path)

    gathered = asyncio.run(agent(runtime, _HangingScraper()).gather(job))

    assert [record.requested_url for record in gathered.evidence] == [_BLOG]
    assert job.log.fallback_reasons == ["researcher: timed out after 0.2 seconds"]
    assert job.claimed == {_BLOG}


class _HangingExtraction(_Runtime):
    async def call(self, agent, prompt, **options):
        if agent.name == "extractor":
            await asyncio.sleep(5)
        return await super().call(agent, prompt, **options)


def test_a_time_limit_during_extraction_frees_both_addresses(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("shandu.agents.agentic.RESEARCHER_SECONDS", 0.2)
    runtime = _HangingExtraction(read(_BLOG), "memo")
    job = assignment(tmp_path)

    gathered = asyncio.run(
        agent(runtime, FakeScraper(page(_PAPER, requested_url=_BLOG))).gather(job)
    )

    assert gathered.evidence == []
    assert job.claimed == set()


def test_a_rejected_key_inside_a_read_stops_the_run(tmp_path) -> None:
    runtime = _Runtime(
        read(_BLOG), "memo", extractor=ModelAuthenticationError("test:model", "bad key")
    )

    with pytest.raises(ProviderRejectedError):
        asyncio.run(agent(runtime).gather(assignment(tmp_path)))

    assert runtime.requests == ["researcher", "extractor"]


def run(tmp_path, runtime, **request):
    services = (FakeSearch(), FakeSearch(), FakeScraper())
    orchestrator = Orchestrator(
        lead=LeadAgent(runtime),
        researchers={"agentic": AgenticResearcher(runtime, *services)},
        auditor=CitationAuditor(runtime),
        store=RunStore(tmp_path / "runs"),
        runtime=runtime,
    )
    return asyncio.run(
        orchestrator.run(
            ResearchRequest(query="q", researcher="agentic", max_iterations=1, **request)
        )
    )


def test_the_judge_reads_each_task_memo(tmp_path) -> None:
    runtime = _Runtime(read(_BLOG), "found it", planner=PLAN)

    run(tmp_path, runtime)

    assert runtime.payloads("synthesizer")[0]["task_memos"] == [
        {"task_id": TASK["task_id"], "focus": TASK["focus"], "memo": "found it"}
    ]


def test_a_run_counts_a_researcher_that_stopped_without_a_memo(tmp_path) -> None:
    runtime = _Runtime(read(_BLOG), search("again"))

    result = run(tmp_path, runtime, max_searches_per_task=1, max_pages_per_task=1)

    assert result.run_stats["agent_fallbacks"] == 1
    assert result.run_stats["fallback_reasons"][0].startswith("researcher:")
    assert [record.requested_url for record in result.evidence] == [_BLOG]
    assert not runtime.payloads("synthesizer")[0].get("task_memos")

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import get_args

from shandu.agents.search_subagent import (
    SearchSubagent,
    _ExtractionPayload,
    assess_source_quality,
)
from shandu.contracts import ResearchRequest, SourceClass, SubagentTask
from shandu.services.search import SearchHit
from shandu.services.scrape import ScrapedPage


class AlphaSearch:
    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        del query, max_results
        return [
            SearchHit(
                query="q",
                url="https://example.com/a",
                title="Alpha",
                snippet="Alpha snippet",
            )
        ]


class _ModelRuntime:
    def __init__(self, desk: object) -> None:
        self.settings = SimpleNamespace(model="m")
        self.desk = desk


class _StaticDesk:
    def __init__(self, data: _ExtractionPayload) -> None:
        self._data = data

    async def arun(self, worker, job):
        del worker, job
        return SimpleNamespace(status="completed", data=self._data)


class _RaisingDesk:
    async def arun(self, worker, job):
        del worker, job
        raise RuntimeError("boom")


class _SinglePageScrape:
    def __init__(self, page: ScrapedPage) -> None:
        self._page = page

    async def scrape_many(self, urls):
        del urls
        return [self._page], 0


class FakeRuntime:
    def __init__(self) -> None:
        self.settings = SimpleNamespace(model="deepseek/deepseek-v4-flash")
        self.desk = SimpleNamespace(arun=None)


class FakeSearchService:
    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        del query, max_results
        return [
            SearchHit(
                query="q",
                url="https://example.com/a",
                title="Alpha",
                snippet="Alpha snippet",
            ),
            SearchHit(
                query="q",
                url="https://example.com/b",
                title="Beta",
                snippet="Beta snippet",
            ),
        ]


class RootSearchService:
    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        del query, max_results
        return [
            SearchHit(
                query="q",
                url="https://example.com",
                title="Root",
                snippet="Root snippet",
            )
        ]


class DocumentSearchService:
    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        del query, max_results
        return [
            SearchHit(
                query="q",
                url="https://example.com/report.pdf",
                title="Report",
                snippet="Report snippet",
            )
        ]


class EmptyScrapeService:
    async def scrape_many(self, urls: list[str]):
        del urls
        return [], 0


class CanonicalScrapeService:
    async def scrape_many(self, urls: list[str]):
        del urls
        return [
            ScrapedPage(
                requested_url="https://example.com/",
                url="https://example.com/",
                title="Canonical",
                text="Canonical page text",
                domain="example.com",
            )
        ], 0


class DocumentScrapeService:
    async def scrape_many(self, urls: list[str]):
        del urls
        return [
            ScrapedPage(
                requested_url="https://example.com/report.pdf",
                url="https://example.com/report.pdf",
                title="Report",
                text="PDF text",
                domain="example.com",
                content_type="application/pdf",
            )
        ], 0


def test_search_subagent_uses_search_hit_fallback_when_scrape_fails() -> None:
    subagent = SearchSubagent(
        runtime=FakeRuntime(),
        search_service=FakeSearchService(),
        scrape_service=EmptyScrapeService(),
    )
    task = SubagentTask(
        task_id="task-1",
        focus="focus",
        search_queries=["query"],
        expected_output="out",
    )
    request = ResearchRequest(query="q", max_pages_per_task=2, max_results_per_query=2)

    evidence = asyncio.run(subagent.execute_task("run:1", task, request))

    assert len(evidence) == 2
    assert {item.requested_url for item in evidence} == {"https://example.com/a", "https://example.com/b"}
    assert all(item.confidence == 0.33 for item in evidence)


def test_search_subagent_does_not_duplicate_canonicalized_scrapes() -> None:
    subagent = SearchSubagent(
        runtime=FakeRuntime(),
        search_service=RootSearchService(),
        scrape_service=CanonicalScrapeService(),
    )
    task = SubagentTask(
        task_id="task-1",
        focus="focus",
        search_queries=["query"],
        expected_output="out",
    )
    request = ResearchRequest(query="q", max_pages_per_task=1, max_results_per_query=1)

    evidence = asyncio.run(subagent.execute_task("run:1", task, request))

    assert len(evidence) == 1
    assert evidence[0].requested_url == "https://example.com/"


def test_search_subagent_labels_document_evidence() -> None:
    subagent = SearchSubagent(
        runtime=FakeRuntime(),
        search_service=DocumentSearchService(),
        scrape_service=DocumentScrapeService(),
    )
    task = SubagentTask(
        task_id="task-1",
        focus="focus",
        search_queries=["query"],
        expected_output="out",
    )
    request = ResearchRequest(query="q", max_pages_per_task=1, max_results_per_query=1)

    evidence = asyncio.run(subagent.execute_task("run:1", task, request))

    assert evidence[0].source_type == "document"
    assert evidence[0].extraction_method == "pdf"


def test_search_subagent_emits_search_and_scrape_traces() -> None:
    subagent = SearchSubagent(
        runtime=FakeRuntime(),
        search_service=FakeSearchService(),
        scrape_service=EmptyScrapeService(),
    )
    task = SubagentTask(
        task_id="task-1",
        focus="focus",
        search_queries=["query"],
        expected_output="out",
    )
    request = ResearchRequest(query="q", max_pages_per_task=2, max_results_per_query=2)
    traces: list[str] = []

    async def on_trace(trace_type: str, payload: dict[str, object]) -> None:
        traces.append(trace_type)
        assert payload.get("task_id") == "task-1"

    asyncio.run(subagent.execute_task("run:1", task, request, progress_callback=on_trace))

    assert "query_started" in traces
    assert "query_completed" in traces
    assert "scrape_started" in traces
    assert "scrape_completed" in traces
    assert "fallback_evidence" in traces


def test_extraction_preserves_page_order_under_concurrency() -> None:
    from shandu.agents.search_subagent import _ExtractionPayload

    class ThreeHitSearch:
        async def search(self, query: str, max_results: int):
            del query, max_results
            return [
                SearchHit(query="q", url=f"https://example.com/{i}", title=f"H{i}", snippet=f"s{i}")
                for i in range(3)
            ]

    class ThreePageScrape:
        async def scrape_many(self, urls: list[str]):
            del urls
            return [
                ScrapedPage(
                    requested_url=f"https://example.com/{i}",
                    url=f"https://example.com/{i}",
                    title=f"T{i}",
                    text=f"text {i}",
                    domain="example.com",
                )
                for i in range(3)
            ], 0

    class OutOfOrderDesk:
        def __init__(self) -> None:
            self._n = 0

        async def arun(self, worker, job):
            del worker, job
            idx = self._n
            self._n += 1
            await asyncio.sleep(0.03 * (3 - idx))
            return SimpleNamespace(
                status="completed",
                data=_ExtractionPayload(
                    snippet="s",
                    extracted_text="body",
                    confidence=0.7,
                    source_class="unknown",
                    authorship="anonymous",
                    is_promotional=False,
                    self_published=False,
                    summarizes_inaccessible_source=False,
                    claims=[],
                ),
            )

    class Runtime:
        def __init__(self, desk: OutOfOrderDesk) -> None:
            self.settings = SimpleNamespace(model="deepseek/deepseek-v4-flash")
            self.desk = desk

    subagent = SearchSubagent(
        runtime=Runtime(OutOfOrderDesk()),
        search_service=ThreeHitSearch(),
        scrape_service=ThreePageScrape(),
    )
    task = SubagentTask(task_id="task-1", focus="focus", search_queries=["q"], expected_output="out")
    request = ResearchRequest(query="q", max_pages_per_task=3, max_results_per_query=3)

    evidence = asyncio.run(subagent.execute_task("run:1", task, request))

    assert [item.requested_url for item in evidence] == [
        "https://example.com/0",
        "https://example.com/1",
        "https://example.com/2",
    ]
    assert all(item.extracted_text == "body" for item in evidence)


def test_query_merge_interleaves_deterministically_under_concurrency() -> None:
    class PerQuerySearch:
        async def search(self, query: str, max_results: int):
            del max_results
            if query == "q1":
                await asyncio.sleep(0.04)
            mapping = {
                "q1": [("https://example.com/a", "A"), ("https://example.com/b", "B")],
                "q2": [("https://example.com/b", "B2"), ("https://example.com/c", "C")],
            }
            return [
                SearchHit(query=query, url=url, title=title, snippet="s")
                for url, title in mapping.get(query, [])
            ]

    subagent = SearchSubagent(
        runtime=FakeRuntime(),
        search_service=PerQuerySearch(),
        scrape_service=EmptyScrapeService(),
    )
    task = SubagentTask(
        task_id="task-1", focus="focus", search_queries=["q1", "q2"], expected_output="out"
    )
    request = ResearchRequest(query="q", max_pages_per_task=5, max_results_per_query=5)

    evidence = asyncio.run(subagent.execute_task("run:1", task, request))

    assert [item.requested_url for item in evidence] == [
        "https://example.com/a",
        "https://example.com/c",
        "https://example.com/b",
    ]


def test_assess_source_quality_class_tiers_order_sensibly() -> None:
    def score(source_class: SourceClass) -> float:
        value, _ = assess_source_quality(source_class, "named", False, False, True)
        return value

    assert (
        score("peer_reviewed")
        > score("journalism")
        > score("corporate")
        > score("personal_blog")
        > score("social_profile")
    )
    assert score("primary") > score("community")


def test_every_source_class_is_priced() -> None:
    for source_class in get_args(SourceClass):
        score, _ = assess_source_quality(source_class, "named", False, False, True)
        assert 0.0 <= score <= 1.0


def test_assess_source_quality_penalties_lower_score() -> None:
    base, base_flags = assess_source_quality("journalism", "named", False, False, True)
    undated, undated_flags = assess_source_quality(
        "journalism", "named", False, False, False
    )
    anon, anon_flags = assess_source_quality(
        "journalism", "anonymous", False, False, True
    )
    promo, promo_flags = assess_source_quality("journalism", "named", True, False, True)

    assert base_flags == []
    assert undated < base and "undated" in undated_flags
    assert anon < base and "no_author" in anon_flags
    assert promo < base and "promotional" in promo_flags


def test_a_publisher_writing_about_itself_is_flagged_not_scored_down() -> None:
    independent, independent_flags = assess_source_quality(
        "primary", "organizational", False, False, True
    )
    own, own_flags = assess_source_quality(
        "primary", "organizational", False, False, True, self_published=True
    )

    assert own == independent
    assert "self_published" in own_flags
    assert "self_published" not in independent_flags


def test_assess_source_quality_clamps() -> None:
    worst, _ = assess_source_quality("social_profile", "anonymous", True, True, False)
    assert worst == 0.0
    best, _ = assess_source_quality("peer_reviewed", "named", False, False, True)
    assert 0.0 <= best <= 1.0


def test_execute_task_populates_source_quality_on_success() -> None:
    desk = _StaticDesk(
        _ExtractionPayload(
            snippet="s",
            extracted_text="body",
            confidence=0.82,
            source_class="journalism",
            authorship="named",
            is_promotional=False,
            self_published=True,
            summarizes_inaccessible_source=False,
            claims=[],
        )
    )
    scrape = _SinglePageScrape(
        ScrapedPage(
            requested_url="https://example.com/a",
            url="https://example.com/a",
            title="Alpha",
            text="page text",
            domain="example.com",
            published_at="2026-01-01",
        )
    )
    subagent = SearchSubagent(
        runtime=_ModelRuntime(desk),
        search_service=AlphaSearch(),
        scrape_service=scrape,
    )
    task = SubagentTask(task_id="t", focus="focus", search_queries=["q"], expected_output="out")
    request = ResearchRequest(query="q", max_pages_per_task=1, max_results_per_query=1)

    evidence = asyncio.run(subagent.execute_task("run:1", task, request))

    assert len(evidence) == 1
    ev = evidence[0]
    assert ev.source_class == "journalism"
    assert ev.credibility_score is not None and ev.credibility_score > 0.6
    assert ev.relevance_score == 0.82
    assert "snippet_only" not in ev.quality_flags
    assert "unassessed" not in ev.quality_flags
    assert "self_published" in ev.quality_flags


def test_execute_task_fetch_error_is_snippet_only() -> None:
    scrape = _SinglePageScrape(
        ScrapedPage(
            requested_url="https://example.com/a",
            url="https://example.com/a",
            title="Alpha",
            text="",
            domain="example.com",
            fetch_error="timeout",
        )
    )
    subagent = SearchSubagent(
        runtime=FakeRuntime(),
        search_service=AlphaSearch(),
        scrape_service=scrape,
    )
    task = SubagentTask(task_id="t", focus="focus", search_queries=["q"], expected_output="out")
    request = ResearchRequest(query="q", max_pages_per_task=1, max_results_per_query=1)

    evidence = asyncio.run(subagent.execute_task("run:1", task, request))

    assert len(evidence) == 1
    ev = evidence[0]
    assert ev.source_class is None
    assert ev.quality_flags == ["snippet_only"]
    assert ev.credibility_score == 0.20


def test_execute_task_never_returned_url_is_snippet_only() -> None:
    subagent = SearchSubagent(
        runtime=FakeRuntime(),
        search_service=FakeSearchService(),
        scrape_service=EmptyScrapeService(),
    )
    task = SubagentTask(task_id="t", focus="focus", search_queries=["q"], expected_output="out")
    request = ResearchRequest(query="q", max_pages_per_task=2, max_results_per_query=2)

    evidence = asyncio.run(subagent.execute_task("run:1", task, request))

    assert evidence
    for ev in evidence:
        assert ev.source_class is None
        assert ev.quality_flags == ["snippet_only"]
        assert ev.credibility_score == 0.20


def test_execute_task_extraction_fallback_is_unassessed() -> None:
    scrape = _SinglePageScrape(
        ScrapedPage(
            requested_url="https://example.com/a",
            url="https://example.com/a",
            title="Alpha",
            text="page text body",
            domain="example.com",
        )
    )
    subagent = SearchSubagent(
        runtime=_ModelRuntime(_RaisingDesk()),
        search_service=AlphaSearch(),
        scrape_service=scrape,
    )
    task = SubagentTask(task_id="t", focus="focus", search_queries=["q"], expected_output="out")
    request = ResearchRequest(query="q", max_pages_per_task=1, max_results_per_query=1)

    evidence = asyncio.run(subagent.execute_task("run:1", task, request))

    assert len(evidence) == 1
    ev = evidence[0]
    assert ev.credibility_score is None
    assert ev.quality_flags == ["unassessed"]
    assert ev.source_class is None
    assert ev.relevance_score == 0.45


def test_extract_completed_trace_carries_credibility() -> None:
    desk = _StaticDesk(
        _ExtractionPayload(
            snippet="s",
            extracted_text="body",
            confidence=0.8,
            source_class="official",
            authorship="organizational",
            is_promotional=False,
            self_published=False,
            summarizes_inaccessible_source=False,
            claims=[],
        )
    )
    scrape = _SinglePageScrape(
        ScrapedPage(
            requested_url="https://example.com/a",
            url="https://example.com/a",
            title="Alpha",
            text="text",
            domain="example.com",
            published_at="2026-01-01",
        )
    )
    subagent = SearchSubagent(
        runtime=_ModelRuntime(desk),
        search_service=AlphaSearch(),
        scrape_service=scrape,
    )
    task = SubagentTask(task_id="t", focus="focus", search_queries=["q"], expected_output="out")
    request = ResearchRequest(query="q", max_pages_per_task=1, max_results_per_query=1)
    captured: dict[str, object] = {}

    async def on_trace(trace_type: str, payload: dict[str, object]) -> None:
        if trace_type == "extract_completed":
            captured.update(payload)

    asyncio.run(subagent.execute_task("run:1", task, request, progress_callback=on_trace))

    assert captured.get("credibility") == 0.88


class _DisjointSearch:
    async def search(self, query: str, max_results: int):
        del max_results
        return [
            SearchHit(
                query=query,
                url=f"https://{query}.example/p{index}",
                title=f"{query} {index}",
                snippet="s",
            )
            for index in range(5)
        ]


def test_execute_task_interleaves_one_page_per_query_under_cap() -> None:
    subagent = SearchSubagent(
        runtime=FakeRuntime(),
        search_service=_DisjointSearch(),
        scrape_service=EmptyScrapeService(),
    )
    task = SubagentTask(
        task_id="t",
        focus="focus",
        search_queries=["q1", "q2", "q3"],
        expected_output="out",
    )
    request = ResearchRequest(query="q", max_pages_per_task=3, max_results_per_query=5)

    evidence = asyncio.run(subagent.execute_task("run:1", task, request))

    assert [item.requested_url for item in evidence[:3]] == [
        "https://q1.example/p0",
        "https://q2.example/p0",
        "https://q3.example/p0",
    ]
    assert [item.search_query for item in evidence[:3]] == ["q1", "q2", "q3"]
    assert all(item.query == "focus" for item in evidence)


def test_execute_task_skips_already_extracted_urls() -> None:
    subagent = SearchSubagent(
        runtime=FakeRuntime(),
        search_service=_DisjointSearch(),
        scrape_service=EmptyScrapeService(),
    )
    task = SubagentTask(
        task_id="t",
        focus="focus",
        search_queries=["q1", "q2", "q3"],
        expected_output="out",
    )
    request = ResearchRequest(query="q", max_pages_per_task=3, max_results_per_query=5)

    evidence = asyncio.run(
        subagent.execute_task(
            "run:1",
            task,
            request,
            extracted_urls={
                "https://q1.example/p0",
                "https://q2.example/p0",
                "https://q3.example/p0",
            },
        )
    )

    assert [item.requested_url for item in evidence[:3]] == [
        "https://q1.example/p1",
        "https://q2.example/p1",
        "https://q3.example/p1",
    ]


def test_execute_task_scrapes_model_ranked_urls_first() -> None:
    from shandu.agents.search_subagent import _SelectionPayload

    subagent = SearchSubagent(
        runtime=_ModelRuntime(_StaticDesk(_SelectionPayload(ranked_ids=[14, 4, 99, 4, 9]))),
        search_service=_DisjointSearch(),
        scrape_service=EmptyScrapeService(),
    )
    task = SubagentTask(
        task_id="t",
        focus="focus",
        search_queries=["q1", "q2", "q3"],
        expected_output="out",
    )
    request = ResearchRequest(query="q", max_pages_per_task=3, max_results_per_query=5)

    evidence = asyncio.run(subagent.execute_task("run:1", task, request))

    assert [item.requested_url for item in evidence[:3]] == [
        "https://q3.example/p4",
        "https://q2.example/p1",
        "https://q1.example/p3",
    ]


class _BlockedPages:
    """Refuses the pages named in ``blocked`` and reads the rest."""

    def __init__(self, blocked: set[str] | None = None) -> None:
        self.blocked = blocked
        self.rounds: list[list[str]] = []

    async def scrape_many(self, urls: list[str]):
        self.rounds.append(list(urls))
        return [
            ScrapedPage(
                requested_url=url,
                url=url,
                title=url,
                text="page text",
                domain="example.com",
                fetch_error="blocked_403" if self.blocked is None or url in self.blocked else None,
            )
            for url in urls
        ], 0


def _three_page_task(scrape: _BlockedPages) -> list:
    extraction = _ExtractionPayload(
        snippet="s",
        extracted_text="body",
        confidence=0.7,
        source_class="unknown",
        authorship="anonymous",
        is_promotional=False,
        self_published=False,
        summarizes_inaccessible_source=False,
        claims=[],
    )
    subagent = SearchSubagent(
        runtime=_ModelRuntime(_StaticDesk(extraction)),
        search_service=_DisjointSearch(),
        scrape_service=scrape,
    )
    task = SubagentTask(
        task_id="t", focus="focus", search_queries=["q1", "q2", "q3"], expected_output="out"
    )
    request = ResearchRequest(query="q", max_pages_per_task=3, max_results_per_query=5)
    return asyncio.run(subagent.execute_task("run:1", task, request))


def test_execute_task_replaces_unreadable_pages_with_the_next_candidates() -> None:
    scrape = _BlockedPages({"https://q1.example/p0", "https://q2.example/p0"})

    evidence = _three_page_task(scrape)

    assert scrape.rounds == [
        ["https://q1.example/p0", "https://q2.example/p0", "https://q3.example/p0"],
        ["https://q1.example/p1", "https://q2.example/p1"],
    ]
    assert sum(1 for item in evidence if item.fetch_error is None) == 3


def test_execute_task_stops_replacing_pages_after_three_rounds() -> None:
    scrape = _BlockedPages()

    _three_page_task(scrape)

    assert [len(urls) for urls in scrape.rounds] == [3, 3, 3]


def test_execute_task_caps_queries_per_task_at_six() -> None:
    class CapturingSearch:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def search(self, query: str, max_results: int):
            del max_results
            self.queries.append(query)
            return []

    search = CapturingSearch()
    subagent = SearchSubagent(
        runtime=FakeRuntime(),
        search_service=search,
        scrape_service=EmptyScrapeService(),
    )
    task = SubagentTask(
        task_id="t",
        focus="focus",
        search_queries=[f"q{index}" for index in range(8)],
        expected_output="out",
    )
    request = ResearchRequest(query="q", max_pages_per_task=3, max_results_per_query=5)

    asyncio.run(subagent.execute_task("run:1", task, request))

    assert sorted(search.queries) == [f"q{index}" for index in range(6)]


def test_extraction_calls_share_one_bounded_semaphore() -> None:
    class TrackingDesk:
        def __init__(self) -> None:
            self.active = 0
            self.peak = 0

        async def arun(self, worker, job):
            del worker, job
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                await asyncio.sleep(0.02)
            finally:
                self.active -= 1
            return SimpleNamespace(
                status="completed",
                data=_ExtractionPayload(
                    snippet="s",
                    extracted_text="t" * 60,
                    confidence=0.5,
                    source_class="unknown",
                    authorship="anonymous",
                    is_promotional=False,
                    self_published=False,
                    summarizes_inaccessible_source=False,
                    claims=[],
                ),
            )

    desk = TrackingDesk()
    subagent = SearchSubagent(
        runtime=_ModelRuntime(desk),
        search_service=_DisjointSearch(),
        scrape_service=EmptyScrapeService(),
    )
    task = SubagentTask(task_id="t", focus="f", search_queries=["q"], expected_output="o")

    async def run_all() -> None:
        await asyncio.gather(
            *(
                subagent._extract(task, f"https://x.example/{index}", "T", "text")
                for index in range(12)
            )
        )

    asyncio.run(run_all())

    assert desk.peak == 8


def test_extraction_uses_constant_worker_name_across_tasks() -> None:
    names: list[str] = []

    class NameCapturingDesk:
        async def arun(self, worker, job):
            del job
            names.append(worker.name)
            return SimpleNamespace(
                status="completed",
                data=_ExtractionPayload(
                    snippet="s",
                    extracted_text="t" * 60,
                    confidence=0.5,
                    source_class="unknown",
                    authorship="anonymous",
                    is_promotional=False,
                    self_published=False,
                    summarizes_inaccessible_source=False,
                    claims=[],
                ),
            )

    subagent = SearchSubagent(
        runtime=_ModelRuntime(NameCapturingDesk()),
        search_service=_DisjointSearch(),
        scrape_service=EmptyScrapeService(),
    )

    async def run_all() -> None:
        for task_id in ("task-a", "task-b"):
            task = SubagentTask(
                task_id=task_id, focus="f", search_queries=["q"], expected_output="o"
            )
            await subagent._extract(task, "https://x.example/a", "T", "text")

    asyncio.run(run_all())

    assert names == ["SubagentExtractor", "SubagentExtractor"]


def test_extraction_semaphore_works_across_event_loops_and_cancels_on_rejection() -> None:
    import json

    import pytest

    from shandu.agents.search_subagent import _SelectionPayload
    from shandu.runtime.calls import ProviderRejectedError

    class LoopDesk:
        async def arun(self, worker, job):
            del worker, job
            await asyncio.sleep(0.01)
            return SimpleNamespace(
                status="completed",
                data=_ExtractionPayload(
                    snippet="s",
                    extracted_text="t" * 60,
                    confidence=0.5,
                    source_class="unknown",
                    authorship="anonymous",
                    is_promotional=False,
                    self_published=False,
                    summarizes_inaccessible_source=False,
                    claims=[],
                ),
            )

    subagent = SearchSubagent(
        runtime=_ModelRuntime(LoopDesk()),
        search_service=_DisjointSearch(),
        scrape_service=EmptyScrapeService(),
    )
    task = SubagentTask(task_id="t", focus="f", search_queries=["q"], expected_output="o")

    async def contended() -> None:
        await asyncio.gather(
            *(subagent._extract(task, f"https://x.example/{i}", "T", "text") for i in range(10))
        )

    asyncio.run(contended())
    asyncio.run(contended())

    # Ranking passes published_at and today to the selector.
    seen_payloads: list[dict] = []

    class CapturingSelectorDesk:
        async def arun(self, worker, job):
            del worker
            seen_payloads.append(json.loads(job.input.split("Input JSON:\n", 1)[1]))
            return SimpleNamespace(status="completed", data=_SelectionPayload(ranked_ids=[0]))

    class DatedSearch:
        async def search(self, query: str, max_results: int):
            del max_results
            return [
                SearchHit(
                    query=query,
                    url=f"https://example.com/{i}",
                    title=f"T{i}",
                    snippet="s",
                    published_at=f"2026-01-0{i + 1}",
                )
                for i in range(3)
            ]

    rank_subagent = SearchSubagent(
        runtime=_ModelRuntime(CapturingSelectorDesk()),
        search_service=DatedSearch(),
        scrape_service=EmptyScrapeService(),
    )
    asyncio.run(
        rank_subagent.execute_task(
            "run:1",
            task,
            ResearchRequest(query="q", max_pages_per_task=1, max_results_per_query=3),
        )
    )
    assert "today" in seen_payloads[0]
    assert [c["published_at"] for c in seen_payloads[0]["candidates"]] == [
        "2026-01-01",
        "2026-01-02",
        "2026-01-03",
    ]

    # A ProviderRejectedError in one extraction cancels sibling tasks cleanly.
    sibling_cancelled = False

    class RejectFirstDesk:
        def __init__(self) -> None:
            self.calls = 0

        async def arun(self, worker, job):
            nonlocal sibling_cancelled
            del worker, job
            self.calls += 1
            if self.calls == 1:
                raise ProviderRejectedError("key", "bad key")
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                sibling_cancelled = True
                raise

    class TwoPageScrape:
        async def scrape_many(self, urls):
            return [
                ScrapedPage(
                    requested_url=u, url=u, title="T", text="body", domain="example.com"
                )
                for u in urls
            ], 0

    reject_subagent = SearchSubagent(
        runtime=_ModelRuntime(RejectFirstDesk()),
        search_service=FakeSearchService(),
        scrape_service=TwoPageScrape(),
    )
    with pytest.raises(ProviderRejectedError):
        asyncio.run(
            reject_subagent.execute_task(
                "run:1",
                task,
                ResearchRequest(query="q", max_pages_per_task=2, max_results_per_query=2),
            )
        )
    assert sibling_cancelled is True


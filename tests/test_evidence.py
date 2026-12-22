from __future__ import annotations

import asyncio
from typing import get_args

import pytest
from fakes import EXTRACTION, FakeScraper, FakeSearch, ScriptedRuntime, hit, page
from pydantic_ai.exceptions import ModelAuthenticationError
from research_fakes import assignment, traces

from shandu.agents.evidence import Researcher
from shandu.agents.pipeline import PipelineResearcher
from shandu.contracts import SourceClass
from shandu.runtime.models import ProviderRejectedError

_URL = "https://example.com/a"


def read_one(tmp_path, *, published_at="2026-01-01", events=None, runtime=None, **extraction):
    runtime = runtime or ScriptedRuntime(extractor={**EXTRACTION, **extraction})
    agent = Researcher(runtime, FakeSearch(), FakeSearch(), FakeScraper())
    job = assignment(tmp_path, events=events)
    return asyncio.run(agent.read(job, page(_URL, published_at=published_at), None))


def pipeline(runtime, hits, scraper=None) -> PipelineResearcher:
    return PipelineResearcher(runtime, FakeSearch(hits), FakeSearch(), scraper or FakeScraper())


def numbered(count: int):
    return [hit(f"https://example.com/{index}") for index in range(count)]


def test_evidence_carries_the_extraction_and_only_claims_the_page_states(tmp_path) -> None:
    claims = [
        {"statement": "stated", "quote": "memory fell by 2.6x overall", "sub_question": 1},
        {"statement": "invented", "quote": "it doubles the throughput", "sub_question": 1},
    ]
    runtime = ScriptedRuntime(extractor={**EXTRACTION, "claims": claims})
    agent = Researcher(runtime, FakeSearch(), FakeSearch(), FakeScraper())

    record = asyncio.run(
        agent.read(
            assignment(tmp_path),
            page(_URL, text="Peak memory fell by 2.6x overall."),
            hit(_URL, query="kivi"),
        )
    )

    assert (record.snippet, record.extracted_text) == ("snippet", "extracted")
    assert (record.confidence, record.source_class) == (0.9, "primary")
    assert (record.query, record.search_query) == ("focus", "kivi")
    assert [claim.statement for claim in record.claims] == ["stated"]


def test_every_source_class_has_a_score_and_better_sources_score_higher(tmp_path) -> None:
    scores = {
        source_class: read_one(tmp_path, source_class=source_class).credibility_score
        for source_class in get_args(SourceClass)
    }

    assert all(0 < score <= 1 for score in scores.values())
    assert (
        scores["peer_reviewed"]
        > scores["journalism"]
        > scores["corporate"]
        > scores["personal_blog"]
        > scores["social_profile"]
    )
    assert scores["primary"] > scores["community"]


@pytest.mark.parametrize(
    ("weakness", "flag"),
    [
        ({"published_at": None}, "undated"),
        ({"authorship": "anonymous"}, "no_author"),
        ({"is_promotional": True}, "promotional"),
        ({"summarizes_inaccessible_source": True}, "secondhand"),
    ],
)
def test_weak_provenance_lowers_the_score(tmp_path, weakness, flag) -> None:
    sound = read_one(tmp_path, source_class="journalism")
    weak = read_one(tmp_path, source_class="journalism", **weakness)

    assert sound.quality_flags == []
    assert weak.quality_flags == [flag]
    assert weak.credibility_score < sound.credibility_score


def test_the_score_never_goes_below_zero(tmp_path) -> None:
    record = read_one(
        tmp_path,
        published_at=None,
        source_class="social_profile",
        authorship="anonymous",
        is_promotional=True,
        summarizes_inaccessible_source=True,
    )

    assert record.credibility_score == 0.0


def test_a_publisher_writing_about_itself_is_flagged_not_scored_down(tmp_path) -> None:
    independent = read_one(tmp_path)
    own = read_one(tmp_path, self_published=True)

    assert own.credibility_score == independent.credibility_score
    assert own.quality_flags == ["self_published"]


def test_the_extraction_event_carries_confidence_and_credibility(tmp_path) -> None:
    events = []

    read_one(tmp_path, events=events, source_class="official")

    assert traces(events, "extract_started")
    metrics = traces(events, "extract_completed")[0].metrics
    assert (metrics["confidence"], metrics["credibility"]) == (0.9, 0.88)


def test_a_page_that_cannot_be_read_leaves_its_search_snippet(tmp_path) -> None:
    scraper = FakeScraper(page(_URL, fetch_error="timeout"))
    runtime = ScriptedRuntime()
    events = []

    [record] = asyncio.run(
        pipeline(runtime, [hit(_URL, title="Alpha", snippet="Alpha snippet")], scraper).gather(
            assignment(tmp_path, events=events)
        )
    ).evidence

    assert (record.title, record.snippet, record.extracted_text) == (
        "Alpha",
        "Alpha snippet",
        "Alpha snippet",
    )
    assert (record.confidence, record.credibility_score) == (0.33, 0.2)
    assert (record.quality_flags, record.fetch_error) == (["snippet_only"], "timeout")
    assert record.source_class is None
    assert runtime.payloads("extractor") == []
    assert traces(events, "fallback_evidence")[0].payload["fetch_error"] == "timeout"


def test_a_failed_extraction_keeps_the_page_unassessed(tmp_path) -> None:
    runtime = ScriptedRuntime(extractor="not an extraction")
    job = assignment(tmp_path)
    agent = Researcher(runtime, FakeSearch(), FakeSearch(), FakeScraper())

    record = asyncio.run(agent.read(job, page(_URL, text="The page opens here."), None))

    assert record.extracted_text == "The page opens here."
    assert (record.confidence, record.quality_flags) == (0.45, ["unassessed"])
    assert record.credibility_score is None and record.source_class is None
    assert job.log.fallback_reasons[0].startswith("extraction:")


def test_a_title_in_capitals_takes_the_search_hits_casing(tmp_path) -> None:
    titles = {
        "https://arxiv.org/abs/2309.17453": (
            "EFFICIENT STREAMING LANGUAGE MODELS WITH ATTENTION SINKS",
            "Efficient Streaming Language Models with Attention Sinks",
        ),
        "https://arxiv.org/abs/2407.21118": (
            "PALU: KV-CACHE COMPRESSION WITH LOW-RANK PROJECTION",
            "[2407.21118v2] Palu: Compressing KV-Cache with Low-Rank Projection",
        ),
        "https://example.org/b": ("A DIFFERENT TITLE", "Another page"),
    }
    hits = [hit(url, title=listed) for url, (_, listed) in titles.items()]
    scraper = FakeScraper(*(page(url, title=printed) for url, (printed, _) in titles.items()))

    gathered = asyncio.run(
        pipeline(ScriptedRuntime(), hits, scraper).gather(assignment(tmp_path))
    )

    assert [record.title for record in gathered.evidence] == [
        "Efficient Streaming Language Models with Attention Sinks",
        "Palu: Compressing KV-Cache with Low-Rank Projection",
        "A DIFFERENT TITLE",
    ]


class _SlowExtraction(ScriptedRuntime):
    """Holds each extraction for a moment, the first pages the longest."""

    def __init__(self) -> None:
        super().__init__()
        self.active = self.peak = 0

    async def call(self, agent, prompt, **options):
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            number = int(prompt.split('"url": "https://example.com/')[1].split('"')[0])
            await asyncio.sleep(0.001 * (12 - number))
            return await super().call(agent, prompt, **options)
        finally:
            self.active -= 1


def test_extractions_of_parallel_tasks_share_eight_slots_and_keep_page_order(tmp_path) -> None:
    runtime = _SlowExtraction()
    agent = pipeline(runtime, numbered(12))
    pages = [f"https://example.com/{n}" for n in range(12)]

    async def two_tasks():
        # Each task finds the other's half already claimed, so it reads six.
        return await asyncio.gather(
            *(
                agent.gather(assignment(tmp_path, claimed=set(other), max_results_per_query=12))
                for other in (pages[6:], pages[:6])
            )
        )

    for _ in range(2):  # the slots must serve a second event loop too
        first, second = asyncio.run(two_tasks())
        assert [record.requested_url for record in first.evidence + second.evidence] == pages
    assert runtime.peak == 8


class _RejectsFirstPage(ScriptedRuntime):
    def __init__(self) -> None:
        super().__init__(extractor=ModelAuthenticationError("test:model", "bad key"))
        self.cancelled = False

    async def call(self, agent, prompt, **options):
        if '"url": "https://example.com/1"' in prompt:
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return await super().call(agent, prompt, **options)


def test_a_rejected_key_cancels_the_other_reads(tmp_path) -> None:
    runtime = _RejectsFirstPage()

    with pytest.raises(ProviderRejectedError):
        asyncio.run(pipeline(runtime, numbered(2)).gather(assignment(tmp_path)))

    assert runtime.cancelled

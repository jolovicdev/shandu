from __future__ import annotations

import asyncio
import logging

import pytest
from fakes import (
    EXTRACTION,
    PLAN,
    REPORT,
    SYNTHESIS,
    FakeScraper,
    FakeSearch,
    ScriptedRuntime,
    hit,
    page,
)
from orchestrator_fakes import (
    BAD_KEY,
    OUTAGE,
    new_pages,
    only_run,
    orchestrator,
    plan_for_iteration,
    planned,
    run,
    web_for,
)
from pydantic_ai.messages import ToolCallPart

from shandu.contracts import ResearchRequest
from shandu.orchestrator import FilteredOutError, NoEvidenceError
from shandu.runtime.models import ProviderRejectedError
from shandu.services.run_store import RunStore
from shandu.services.search import SearchService


def test_a_run_goes_from_brief_to_audited_report(tmp_path) -> None:
    runtime = ScriptedRuntime(cost="0.01")
    events = []

    result = run(tmp_path, runtime, events.append)

    assert [name for name, _ in runtime.calls] == [
        "brief_writer",
        "planner",
        "extractor",
        "synthesizer",
        "reporter",
        "auditor",
    ]
    assert result.report_markdown.startswith("# Report\n\nThe claim holds [1].\n\n## References")
    assert result.run_stats["agent_model_calls"] == 6
    assert result.run_stats["usd_spent"] == 0.06
    assert result.run_stats["llm_tokens"] == 660
    assert result.run_stats["citation_audit"]["supported"] == 1
    assert result.run_stats["source_class_counts"] == {"primary": 1}
    assert result.run_stats["dated_evidence_fraction"] == 0.0
    assert result.run_stats["agent_fallbacks"] == 0
    assert events[-1].stage == "complete"
    store, run_id = only_run(tmp_path)
    assert store.load(run_id).status["status"] == "completed"
    assert store.settings(run_id)["model"] == "test:model"
    assert store.load_result(run_id).report_markdown == result.report_markdown


def test_each_agent_runs_on_the_model_of_its_role(tmp_path) -> None:
    roles = {}

    class Recording(ScriptedRuntime):
        def check(self, roles):
            pass

        def model_for(self, role):
            roles[self._running.get()[0]] = role
            return super().model_for(role)

    run(tmp_path, Recording())

    assert roles == {
        "brief_writer": "planner",
        "planner": "planner",
        "extractor": "extractor",
        "synthesizer": "synthesizer",
        "reporter": "writer",
        "auditor": "auditor",
    }


def test_events_follow_the_tasks_and_the_model_calls(tmp_path) -> None:
    events = []

    result = run(
        tmp_path,
        ScriptedRuntime(planner=planned("one", "two")),
        events.append,
        web=web_for(one="https://a.org/1", two="https://b.org/2"),
    )

    messages = [event.message for event in events]
    assert {"Task task_1 started", "Task task_2 completed"} <= set(messages)
    traced = {event.metrics.get("trace_type") for event in events if event.stage == "search"}
    assert {"query_started", "query_completed", "scrape_completed", "extract_completed"} <= traced
    counts = [e.metrics["agent_model_calls"] for e in events if "agent_model_calls" in e.metrics]
    assert counts == sorted(counts)
    assert counts[0] == 1
    assert counts[-1] == result.run_stats["agent_model_calls"]


def test_the_tasks_of_a_plan_run_together(tmp_path) -> None:
    both = asyncio.Barrier(2)

    class Meeting(FakeScraper):
        async def scrape_many(self, urls):
            async with asyncio.timeout(1):
                await both.wait()
            return await super().scrape_many(urls)

    result = run(
        tmp_path,
        ScriptedRuntime(planner=planned("one", "two")),
        web=web_for(one="https://a.org/1", two="https://b.org/2"),
        scraper=Meeting(),
    )

    assert len(result.evidence) == 2


@pytest.mark.parametrize("broken", [True, False])
def test_a_failing_progress_callback_does_not_fail_the_run(tmp_path, broken) -> None:
    async def on_event(event) -> None:
        if broken or event.stage == "complete":
            raise BrokenPipeError("pipe closed")

    result = run(tmp_path, ScriptedRuntime(), on_event)

    assert result.citations
    store, run_id = only_run(tmp_path)
    assert store.load(run_id).status["status"] == "completed"


@pytest.mark.parametrize(
    ("agent", "step"),
    [
        ("brief_writer", "brief"),
        ("planner", "plan"),
        ("extractor", "extraction"),
        ("synthesizer", "synthesis"),
        ("reporter", "report"),
        ("auditor", "citation_audit"),
    ],
)
def test_a_failed_model_call_falls_back_and_says_why(tmp_path, caplog, agent, step) -> None:
    events = []

    with caplog.at_level(logging.WARNING, logger="shandu"):
        result = run(tmp_path, ScriptedRuntime(**{agent: OUTAGE}), events.append, parallelism=1)

    (event,) = [event for event in events if event.stage == "error"]
    assert event.payload["method"] == step
    assert "upstream down" in event.payload["reason"]
    (reason,) = result.run_stats["fallback_reasons"]
    assert reason.startswith(f"{step}: upstream down")
    assert result.run_stats["agent_fallbacks"] == 1
    assert "upstream down" in caplog.text
    assert result.evidence and result.report_markdown.startswith("#")
    store, run_id = only_run(tmp_path)
    assert store.load(run_id).status["status"] == "completed"
    assert store.load(run_id).fallback_reasons == [reason]


def test_a_failed_search_reaches_the_events_with_its_reason(tmp_path, monkeypatch) -> None:
    class Down:
        def text(self, **_):
            raise ConnectionError("network down")

    monkeypatch.setattr("shandu.services.search._SEARCH_RETRY_DELAY_SECONDS", 0)
    web = SearchService()
    web._ddgs = lambda *, timeout: Down()
    events = []

    with pytest.raises(NoEvidenceError):
        run(tmp_path, ScriptedRuntime(), events.append, web=web)

    (failed,) = [event for event in events if event.message.endswith("search failed")]
    assert "network down" in failed.payload["reason"]


@pytest.mark.parametrize(
    ("agent", "request_fields"),
    [
        ("brief_writer", {}),
        ("planner", {}),
        ("extractor", {}),
        ("synthesizer", {}),
        ("reporter", {}),
        ("auditor", {}),
        ("researcher", {"researcher": "agentic"}),
        ("selector", {"max_pages_per_task": 1}),
    ],
)
def test_a_rejection_from_any_agent_stops_the_run(tmp_path, agent, request_fields) -> None:
    web = FakeSearch([hit("https://example.com/a"), hit("https://example.com/b")])
    runtime = ScriptedRuntime(**{agent: BAD_KEY})

    with pytest.raises(ProviderRejectedError):
        run(tmp_path, runtime, web=web, **request_fields)

    assert runtime.requests[-1] == agent
    store, run_id = only_run(tmp_path)
    status = store.load(run_id).status
    assert status["status"] == "failed"
    assert "rejected the API key: bad key" in status["error"]
    assert not store.report_path(run_id).exists()


def test_a_rejection_inside_parallel_tool_calls_stops_the_run(tmp_path) -> None:
    reads = [
        ToolCallPart("read_page", {"url": f"https://example.com/{name}"}) for name in ("a", "b")
    ]
    runtime = ScriptedRuntime(researcher=[reads, "memo"], extractor=BAD_KEY)

    with pytest.raises(ProviderRejectedError):
        run(tmp_path, runtime, researcher="agentic")

    assert "synthesizer" not in runtime.requests


def test_a_rejected_task_cancels_its_siblings(tmp_path) -> None:
    cancelled = []

    class Stalled(FakeScraper):
        async def scrape_many(self, urls):
            if "slow" not in urls[0]:
                return await super().scrape_many(urls)
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.extend(urls)
                raise

    with pytest.raises(ProviderRejectedError):
        run(
            tmp_path,
            ScriptedRuntime(planner=planned("slow", "rejected"), extractor=BAD_KEY),
            web=web_for(slow="https://a.org/slow", rejected="https://b.org/2"),
            scraper=Stalled(),
        )

    assert cancelled == ["https://a.org/slow"]


def test_a_task_that_crashes_leaves_the_others(tmp_path) -> None:
    class Flaky(FakeScraper):
        async def scrape_many(self, urls):
            if "broken" in urls[0]:
                raise RuntimeError("scraper bug")
            return await super().scrape_many(urls)

    events = []

    result = run(
        tmp_path,
        ScriptedRuntime(planner=planned("broken", "fine")),
        events.append,
        web=web_for(broken="https://a.org/broken", fine="https://b.org/fine"),
        scraper=Flaky(),
    )

    assert [record.task_id for record in result.evidence] == ["task_2"]
    (failed,) = [event for event in events if event.message == "Task task_1 failed"]
    assert failed.payload["error"] == "scraper bug"
    (done,) = [e for e in events if e.message == "Iteration 1 subagents completed"]
    assert done.metrics["task_errors"] == 1


def test_a_snippet_cut_inside_an_emoji_is_stored_without_the_half(tmp_path) -> None:
    web = FakeSearch([hit("https://a.org/x", "Launch \ud83d", "Launch day is here \ud83d")])
    scraper = FakeScraper(page("https://a.org/x", "", fetch_error="403"))

    result = run(tmp_path, ScriptedRuntime(), web=web, scraper=scraper)

    (record,) = result.evidence
    assert "Launch day is here" in record.extracted_text
    store, run_id = only_run(tmp_path)
    assert store.load(run_id).status["status"] == "completed"
    assert "\ud83d" not in store.report_path(run_id).read_text(encoding="utf-8")


def test_a_task_whose_evidence_cannot_be_stored_leaves_the_others(tmp_path, monkeypatch) -> None:
    append = RunStore.append_evidence

    def failing(self, run_id, iteration, records):
        if records[0].task_id == "task_1":
            raise UnicodeEncodeError("utf-8", "\ud83d", 0, 1, "surrogates not allowed")
        append(self, run_id, iteration, records)

    monkeypatch.setattr(RunStore, "append_evidence", failing)

    result = run(
        tmp_path,
        ScriptedRuntime(planner=planned("bad", "fine")),
        web=web_for(bad="https://a.org/bad", fine="https://b.org/fine"),
    )

    assert [record.task_id for record in result.evidence] == ["task_2"]


def test_a_page_is_read_once_and_a_failed_fetch_is_tried_again(tmp_path) -> None:
    web = FakeSearch([hit("https://example.com/a"), hit("https://example.com/blocked")])
    scraper = FakeScraper(page("https://example.com/blocked", "", fetch_error="403"))
    # Both tasks of both iterations find the same two pages.
    runtime = ScriptedRuntime(planner=planned("one", "two"))

    run(tmp_path, runtime, web=web, scraper=scraper, max_iterations=2, depth_policy="fixed")

    assert scraper.batches == [
        ["https://example.com/a", "https://example.com/blocked"],
        ["https://example.com/blocked"],
    ]


def test_the_lead_sees_what_the_run_has_done(tmp_path) -> None:
    read = [ToolCallPart("read_page", {"url": "https://example.com/a"})]
    runtime = ScriptedRuntime(researcher=[read, "The memo."])

    run(tmp_path, runtime, max_iterations=2, depth_policy="fixed", researcher="agentic")

    first, second = runtime.payloads("planner")
    assert (first["prior_task_focuses"], first["queries_run"]) == ([], [])
    assert (second["prior_task_focuses"], second["queries_run"]) == (["focus"], ["query"])
    assert [summary["summary"] for summary in second["prior_summaries"]] == ["summary"]
    memos = runtime.payloads("synthesizer")[0]["task_memos"]
    assert memos == [{"task_id": "task_1", "focus": "focus", "memo": "The memo."}]


def test_an_empty_first_plan_still_researches_the_query(tmp_path) -> None:
    runtime = ScriptedRuntime(planner={**PLAN, "subagent_tasks": [], "continue_loop": False})

    result = run(tmp_path, runtime, parallelism=1)

    assert [record.query for record in result.evidence] == ["q"]
    assert result.run_stats["agent_fallbacks"] == 0


def test_an_empty_later_plan_ends_the_research(tmp_path) -> None:
    empty = {**PLAN, "subagent_tasks": [], "continue_loop": False}
    runtime = ScriptedRuntime(planner=[PLAN, empty])

    result = run(tmp_path, runtime, max_iterations=4, depth_policy="fixed")

    assert result.run_stats["iterations"] == 1
    assert len(runtime.payloads("planner")) == 2


@pytest.mark.parametrize(
    ("plan_goes_on", "synthesis_goes_on", "iterations"),
    [(True, True, 3), (True, False, 1), (False, True, 1)],
)
def test_fixed_depth_stops_when_the_planner_or_synthesizer_says_so(
    tmp_path, plan_goes_on, synthesis_goes_on, iterations
) -> None:
    runtime = ScriptedRuntime(
        planner=lambda payload: {**plan_for_iteration(payload), "continue_loop": plan_goes_on},
        synthesizer={**SYNTHESIS, "continue_loop": synthesis_goes_on},
    )

    result = run(
        tmp_path, runtime, web=new_pages(3), max_iterations=3, depth_policy="fixed"
    )

    assert result.run_stats["iterations"] == iterations


def test_fixed_depth_stops_when_an_iteration_reads_nothing_new(tmp_path) -> None:
    result = run(tmp_path, ScriptedRuntime(), max_iterations=4, depth_policy="fixed")

    assert result.run_stats["iterations"] == 2


_CLAIMS = (
    "Rust compiles ahead of time",
    "Penguins cannot fly anywhere",
    "Basalt forms from lava",
    "Violins have four strings",
    "Honey rarely ever spoils",
)


def adaptive_run(tmp_path, *, sources, pages_per_iteration=1, conflicts=0, iterations=5):
    """A run in which iteration N reads ``pages_per_iteration`` new pages,
    each on its own site, stating one claim as a source of class ``sources(N)``.
    The synthesizer always asks to stop."""

    def extract(payload):
        number = int(payload["url"].rsplit("/", 1)[1])
        claim = _CLAIMS[number - 1] if pages_per_iteration == 1 else _CLAIMS[0]
        quote = "the quoted words of this page"
        return {
            **EXTRACTION,
            "source_class": sources(number),
            "claims": [{"statement": claim, "quote": quote, "sub_question": 1}],
        }

    class Quoting(FakeScraper):
        async def scrape_many(self, urls):
            return [page(url, "the quoted words of this page") for url in urls], 0

    runtime = ScriptedRuntime(
        planner=plan_for_iteration,
        extractor=extract,
        synthesizer={**SYNTHESIS, "continue_loop": False, "contradiction_count": conflicts},
    )
    web = new_pages(iterations, pages_per_iteration)
    return run(tmp_path, runtime, web=web, scraper=Quoting(), max_iterations=iterations)


def test_adaptive_depth_goes_on_past_the_synthesizer_while_coverage_grows(tmp_path) -> None:
    result = adaptive_run(tmp_path, sources=lambda _: "community", iterations=3)

    assert result.run_stats["iterations"] == 3
    assert result.run_stats["sub_question_coverage"] == {
        "strong": 0,
        "moderate": 0,
        "weak": 1,
        "none": 0,
    }
    assert result.iteration_summaries[-1].open_sub_questions == [1]


def test_adaptive_depth_stops_once_every_sub_question_is_well_supported(tmp_path) -> None:
    result = adaptive_run(tmp_path, sources=lambda _: "primary", pages_per_iteration=2)

    assert result.run_stats["iterations"] == 1
    assert result.run_stats["sub_question_coverage"]["strong"] == 1


@pytest.mark.parametrize("conflicts", [0, 2])
def test_adaptive_depth_stops_when_an_iteration_adds_nothing(tmp_path, conflicts) -> None:
    runtime = ScriptedRuntime(synthesizer={**SYNTHESIS, "contradiction_count": conflicts})

    result = run(tmp_path, runtime, max_iterations=4)

    assert result.run_stats["iterations"] == 2


def test_research_stops_at_the_cost_budget_and_still_reports(tmp_path) -> None:
    result = run(
        tmp_path,
        ScriptedRuntime(cost="0.5", planner=plan_for_iteration),
        web=new_pages(3),
        max_iterations=3,
        depth_policy="fixed",
        max_cost_usd=1.0,
    )

    assert result.run_stats["iterations"] == 1
    assert result.run_stats["stopped_at_cost_budget"] is True
    assert result.citations


def test_a_budget_spent_before_any_research_still_gathers_evidence(tmp_path) -> None:
    result = run(
        tmp_path,
        ScriptedRuntime(cost="0.5"),
        max_iterations=3,
        depth_policy="fixed",
        max_cost_usd=0.1,
    )

    assert result.run_stats["iterations"] == 1
    assert result.citations


def test_a_budget_warns_once_when_the_model_has_no_prices(tmp_path) -> None:
    events = []

    result = run(
        tmp_path,
        ScriptedRuntime(planner=plan_for_iteration),
        events.append,
        web=new_pages(2),
        max_iterations=2,
        depth_policy="fixed",
        max_cost_usd=0.01,
    )

    assert sum("not enforced" in event.message for event in events) == 1
    assert result.run_stats["iterations"] == 2


class _FreePlanner(ScriptedRuntime):
    """The planner's model reports no price; the others cost what the script says."""

    async def _respond(self, messages, info):
        response = await super()._respond(messages, info)
        if self.requests[-1] in ("brief_writer", "planner"):
            response.usage.cost = None
        return response


def test_a_budget_says_when_it_sees_only_part_of_the_spend(tmp_path) -> None:
    events = []

    result = run(
        tmp_path,
        _FreePlanner(cost="0.01", planner=plan_for_iteration),
        events.append,
        web=new_pages(3),
        max_iterations=3,
        depth_policy="fixed",
        max_cost_usd=5.0,
    )

    assert [event.message for event in events if "budget" in event.message] == [
        "Cost budget not enforced: no model call so far reports a price",
        "Cost budget counts only part of the spend: some model calls report no price",
    ]
    # The brief and three plans.
    assert result.run_stats["unpriced_model_calls"] == 4


def test_the_budget_holds_once_a_later_model_reports_prices(tmp_path) -> None:
    result = run(
        tmp_path,
        _FreePlanner(cost="0.5", planner=plan_for_iteration),
        web=new_pages(3),
        max_iterations=3,
        depth_policy="fixed",
        max_cost_usd=0.5,
    )

    assert result.run_stats["iterations"] == 1
    assert result.run_stats["stopped_at_cost_budget"] is True


def test_a_budget_spent_to_the_cent_is_spent(tmp_path) -> None:
    # The first iteration makes four calls: brief, plan, extraction, synthesis.
    result = run(
        tmp_path,
        ScriptedRuntime(cost="0.025", planner=plan_for_iteration),
        web=new_pages(3),
        max_iterations=3,
        depth_policy="fixed",
        max_cost_usd=0.1,
    )

    assert result.run_stats["iterations"] == 1


def test_runs_sharing_a_runtime_count_their_own_spend(tmp_path) -> None:
    runtime = ScriptedRuntime(cost="0.01")
    shared = orchestrator(tmp_path, runtime)
    request = ResearchRequest(query="q", max_iterations=1)

    async def both():
        return await asyncio.gather(shared.run(request), shared.run(request))

    for result in asyncio.run(both()):
        assert result.run_stats["agent_model_calls"] == 6
        assert result.run_stats["usd_spent"] == 0.06


def _down(web: FakeSearch) -> None:
    web.errors = {"query": "backend down"}


def _crashing(web: FakeSearch) -> None:
    async def search(query, max_results):
        raise RuntimeError("no network")

    web.search = search


@pytest.mark.parametrize("filters", [{"include_domains": ["a.org"]}, {"since": "2020-01-01"}])
@pytest.mark.parametrize(
    ("breaks", "error"),
    [(lambda web: None, FilteredOutError), (_down, NoEvidenceError), (_crashing, NoEvidenceError)],
    ids=["nothing found", "search down", "task crashed"],
)
def test_filters_are_blamed_only_when_nothing_else_failed(tmp_path, filters, breaks, error) -> None:
    web = FakeSearch()
    breaks(web)
    # The site filter adds the site to the query.
    web.errors |= {f"{query} site:a.org": text for query, text in web.errors.items()}

    with pytest.raises(NoEvidenceError) as caught:
        run(tmp_path, ScriptedRuntime(), web=web, **filters)

    assert type(caught.value) is error


@pytest.mark.parametrize("fails", ["page", "model", None])
def test_an_agentic_task_left_empty_by_a_failure_does_not_blame_the_filters(tmp_path, fails) -> None:
    url = "https://a.org/x"
    turns = [[ToolCallPart("read_page", {"url": url})], "Memo."]
    runtime = ScriptedRuntime(
        researcher={"page": turns, "model": OUTAGE, None: "Memo."}[fails],
        planner=planned("query"),
    )

    with pytest.raises(NoEvidenceError) as caught:
        run(
            tmp_path,
            runtime,
            scraper=FakeScraper(page(url, fetch_error="timeout")),
            researcher="agentic",
            include_domains=["a.org"],
        )

    assert (type(caught.value) is FilteredOutError) == (fails is None)


def test_a_run_that_is_cancelled_says_so(tmp_path) -> None:
    async def main() -> None:
        started = asyncio.Event()

        class Stalled(FakeScraper):
            async def scrape_many(self, urls):
                started.set()
                await asyncio.sleep(60)

        task = asyncio.create_task(
            orchestrator(tmp_path, ScriptedRuntime(), scraper=Stalled()).run(
                ResearchRequest(query="q", max_iterations=1)
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())

    store, run_id = only_run(tmp_path)
    assert store.load(run_id).status["status"] == "cancelled"
    assert store.events(run_id)


def test_the_report_keeps_only_the_sources_it_cites_and_renumbers_them(tmp_path) -> None:
    web = FakeSearch([hit("https://a.org/unused"), hit("https://b.org/used")])
    report = REPORT.replace("[1]", "[2]")

    result = run(tmp_path, ScriptedRuntime(reporter=report), web=web)

    assert result.run_stats["candidate_citation_count"] == 2
    assert result.run_stats["citation_count"] == 1
    assert [(c.citation_id, c.url) for c in result.citations] == [(1, "https://b.org/used")]
    assert "The claim holds [1]." in result.report_markdown


def test_a_report_the_audit_cannot_judge_keeps_its_references(tmp_path) -> None:
    result = run(tmp_path, ScriptedRuntime(auditor={"units": []}))

    assert result.run_stats["citation_audit"]["unchecked"] == 1
    assert "## References" in result.report_markdown
    assert result.citations

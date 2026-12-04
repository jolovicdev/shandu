from __future__ import annotations

import asyncio

import pytest

from shandu.contracts import (
    Claim,
    ResearchBrief,
    CitationEntry,
    CoverageAssessment,
    EvidenceRecord,
    IterationPlan,
    IterationSynthesis,
    ResearchRequest,
    SubagentTask,
)
from shandu.orchestration.lead_orchestrator import LeadOrchestrator
from shandu.services.run_store import RunStore
from shandu.services.report import ReportService


class FakeLeadAgent:
    fallback_count = 0

    async def create_brief(self, request):
        return ResearchBrief(scope=request.query, sub_questions=[request.query])

    async def create_iteration_plan(
        self, request, iteration, prior_summaries, memory_context, brief=None
    ):
        del request, prior_summaries, memory_context
        return IterationPlan(
            iteration_index=iteration,
            goals=[f"goal-{iteration}"],
            subagent_tasks=[
                SubagentTask(
                    task_id=f"task-{iteration}",
                    focus="focus",
                    search_queries=["q"],
                    expected_output="out",
                )
            ],
            continue_loop=True,
        )

    async def synthesize_iteration(
        self, request, iteration, iteration_evidence, prior_summaries, brief=None, task_memos=None
    ):
        del request, iteration_evidence, prior_summaries
        return IterationSynthesis(
            summary=f"summary-{iteration}",
            key_findings=[f"finding-{iteration}"],
            open_questions=[],
            continue_loop=iteration == 0,
            stop_reason="enough evidence" if iteration > 0 else None,
        )

    async def build_final_report(
        self, request, iteration_summaries, evidence_payload, citations_payload, brief=None
    ):
        del request, evidence_payload, citations_payload
        from shandu.contracts import FinalReportDraft, ReportSection

        return FinalReportDraft(
            title="Synthetic Final",
            executive_summary="done",
            sections=[
                ReportSection(
                    heading="Body",
                    content="\n".join(item.summary for item in iteration_summaries),
                )
            ],
        )


class FakeSearchSubagent:
    async def execute_task(self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None):
        del run_scope, request, progress_callback, extracted_urls
        return [
            EvidenceRecord(
                evidence_id=f"e-{task.task_id}",
                task_id=task.task_id,
                query=task.focus,
                requested_url=f"https://example.com/{task.task_id}",
                title=f"Title {task.task_id}",
                snippet="snippet",
                extracted_text="text",
                confidence=0.8,
            )
        ]


class FakeCitationAgent:
    async def build_citations(self, query, evidence):
        del query
        return [
            CitationEntry(
                citation_id=1,
                evidence_ids=[entry.evidence_id for entry in evidence],
                url="https://example.com/ref",
                title="Ref",
                publisher="example.com",
                accessed_at="2026-02-21",
            )
        ]


class ExtraCitationAgent:
    async def build_citations(self, query, evidence):
        del query, evidence
        return [
            CitationEntry(
                citation_id=1,
                evidence_ids=["unused"],
                url="https://example.com/unused",
                title="Unused",
                publisher="example.com",
                accessed_at="2026-02-21",
            ),
            CitationEntry(
                citation_id=2,
                evidence_ids=["used"],
                url="https://example.com/used",
                title="Used",
                publisher="example.com",
                accessed_at="2026-02-21",
            ),
        ]


class FakeReportService(ReportService):
    def render_result(self, request, draft, citations):
        del request
        from shandu.services.report import RenderedReport

        return RenderedReport(
            markdown=f"# {draft.title}\n\n{draft.executive_summary}",
            citations=citations,
        )


class FilteringReportService(ReportService):
    def render_result(self, request, draft, citations):
        del request, draft
        from shandu.services.report import RenderedReport

        return RenderedReport(
            markdown="# Synthetic Final\n\nOnly one citation [1].",
            citations=[citations[1].model_copy(update={"citation_id": 1})],
        )


def test_orchestrator_returns_report_normalized_citation_ledger(tmp_path) -> None:
    orchestrator = LeadOrchestrator(
        lead_agent=FakeLeadAgent(),
        search_subagent=FakeSearchSubagent(),
        citation_agent=ExtraCitationAgent(),
        run_store=RunStore(tmp_path),
        report_service=FilteringReportService(),
    )

    request = ResearchRequest(query="test", max_iterations=1, parallelism=1)
    result = asyncio.run(orchestrator.run(request))

    assert result.run_stats["candidate_citation_count"] == 2
    assert result.run_stats["citation_count"] == 1
    assert [item.citation_id for item in result.citations] == [1]
    assert result.citations[0].title == "Used"


class ParallelLeadAgent(FakeLeadAgent):
    async def create_iteration_plan(
        self, request, iteration, prior_summaries, memory_context, brief=None
    ):
        del request, prior_summaries, memory_context
        if iteration > 0:
            return IterationPlan(
                iteration_index=iteration,
                goals=[],
                subagent_tasks=[],
                continue_loop=False,
                stop_reason="done",
            )
        return IterationPlan(
            iteration_index=iteration,
            goals=["parallel"],
            subagent_tasks=[
                SubagentTask(
                    task_id="task-1",
                    focus="q1",
                    search_queries=["q1"],
                    expected_output="out",
                ),
                SubagentTask(
                    task_id="task-2",
                    focus="q2",
                    search_queries=["q2"],
                    expected_output="out",
                ),
                SubagentTask(
                    task_id="task-3",
                    focus="q3",
                    search_queries=["q3"],
                    expected_output="out",
                ),
                SubagentTask(
                    task_id="task-4",
                    focus="q4",
                    search_queries=["q4"],
                    expected_output="out",
                ),
            ],
            continue_loop=False,
        )

    async def synthesize_iteration(
        self, request, iteration, iteration_evidence, prior_summaries, brief=None, task_memos=None
    ):
        del request, iteration_evidence, prior_summaries
        return IterationSynthesis(
            summary=f"summary-{iteration}",
            key_findings=[],
            open_questions=[],
            continue_loop=False,
            stop_reason="done",
        )


class SlowSearchSubagent(FakeSearchSubagent):
    async def execute_task(self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None):
        del run_scope, request, progress_callback, extracted_urls
        await asyncio.sleep(0.2)
        return [
            EvidenceRecord(
                evidence_id=f"e-{task.task_id}",
                task_id=task.task_id,
                query=task.focus,
                requested_url=f"https://example.com/{task.task_id}",
                title=f"Title {task.task_id}",
                snippet="snippet",
                extracted_text="text",
                confidence=0.8,
            )
        ]


class TrackingSearchSubagent(FakeSearchSubagent):
    def __init__(self) -> None:
        self.active = 0
        self.peak = 0

    async def execute_task(
        self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None
    ):
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0.01)
        finally:
            self.active -= 1
        return await super().execute_task(
            run_scope,
            task,
            request,
            progress_callback=progress_callback,
            extracted_urls=extracted_urls,
        )


def _peak_concurrency(parallelism: int, store: RunStore) -> int:
    subagent = TrackingSearchSubagent()
    orchestrator = LeadOrchestrator(
        lead_agent=ParallelLeadAgent(),
        search_subagent=subagent,
        citation_agent=FakeCitationAgent(),
        run_store=store,
        report_service=FakeReportService(),
    )
    asyncio.run(
        orchestrator.run(
            ResearchRequest(
                query="parallel-test", max_iterations=1, parallelism=parallelism
            )
        )
    )
    return subagent.peak


def test_orchestrator_parallelism_controls_task_concurrency(tmp_path) -> None:
    assert _peak_concurrency(1, RunStore(tmp_path)) == 1
    assert _peak_concurrency(2, RunStore(tmp_path)) == 2


def test_orchestrator_emits_task_level_search_progress_events(tmp_path) -> None:
    orchestrator = LeadOrchestrator(
        lead_agent=ParallelLeadAgent(),
        search_subagent=SlowSearchSubagent(),
        citation_agent=FakeCitationAgent(),
        run_store=RunStore(tmp_path),
        report_service=FakeReportService(),
    )
    request = ResearchRequest(query="parallel-test", max_iterations=1, parallelism=2)
    events = []

    async def on_event(event):
        events.append(event)

    asyncio.run(orchestrator.run(request, progress_callback=on_event))

    search_messages = [event.message for event in events if event.stage == "search"]
    assert any(message == "Task task-1 started" for message in search_messages)
    assert any(message == "Task task-4 completed" for message in search_messages)


def test_orchestrator_emits_live_model_call_count(tmp_path) -> None:
    orchestrator = LeadOrchestrator(
        lead_agent=FakeLeadAgent(),
        search_subagent=FakeSearchSubagent(),
        citation_agent=FakeCitationAgent(),
        run_store=RunStore(tmp_path),
        report_service=FakeReportService(),
    )
    request = ResearchRequest(query="model-call-test", max_iterations=1, parallelism=1)
    events = []

    async def on_event(event):
        events.append(event)

    result = asyncio.run(orchestrator.run(request, progress_callback=on_event))

    live_counts = [
        event.metrics["agent_model_calls"]
        for event in events
        if "agent_model_calls" in event.metrics
    ]
    assert live_counts
    assert live_counts[0] == 1
    assert live_counts[-1] == result.run_stats["agent_model_calls"]


class TraceSearchSubagent(FakeSearchSubagent):
    async def execute_task(self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None):
        del run_scope, extracted_urls
        if progress_callback is not None:
            await progress_callback(
                "query_started",
                {"task_id": task.task_id, "query": "q", "max_results": 5},
            )
            await progress_callback(
                "query_completed",
                {"task_id": task.task_id, "query": "q", "hits": 2},
            )
            await progress_callback(
                "scrape_completed",
                {"task_id": task.task_id, "scraped": 1, "missed": 1},
            )
        return await super().execute_task("x", task, request, progress_callback=None)


def test_orchestrator_forwards_subagent_trace_events(tmp_path) -> None:
    orchestrator = LeadOrchestrator(
        lead_agent=ParallelLeadAgent(),
        search_subagent=TraceSearchSubagent(),
        citation_agent=FakeCitationAgent(),
        run_store=RunStore(tmp_path),
        report_service=FakeReportService(),
    )
    request = ResearchRequest(query="parallel-test", max_iterations=1, parallelism=2)
    events = []

    async def on_event(event):
        events.append(event)

    asyncio.run(orchestrator.run(request, progress_callback=on_event))

    trace_events = [
        event
        for event in events
        if event.stage == "search" and event.metrics.get("trace_type")
    ]
    assert any(
        event.metrics.get("trace_type") == "query_started" for event in trace_events
    )
    assert any(
        event.metrics.get("trace_type") == "query_completed" for event in trace_events
    )
    assert any(
        event.metrics.get("trace_type") == "scrape_completed" for event in trace_events
    )


def test_run_persists_effective_settings(tmp_path) -> None:
    store = RunStore(tmp_path)
    orchestrator = LeadOrchestrator(
        lead_agent=FakeLeadAgent(),
        search_subagent=FakeSearchSubagent(),
        citation_agent=FakeCitationAgent(),
        run_store=store,
        report_service=FakeReportService(),
        runtime_settings={"model": "m", "max_tokens": 4096},
    )
    result = asyncio.run(
        orchestrator.run(
            ResearchRequest(query="settings-test", max_iterations=1, parallelism=1)
        )
    )

    assert store.settings(result.run_id) == {"model": "m", "max_tokens": 4096}


def test_orchestrator_adds_cost_stats_when_available(tmp_path) -> None:
    lead = FakeLeadAgent()
    lead.last_llm_usage = {
        "prompt_tokens": 2000,
        "completion_tokens": 1000,
        "total_tokens": 3000,
        "cost_usd": 0.02,
        "llm_calls": 2,
        "cost_events": 1,
    }
    orchestrator = LeadOrchestrator(
        lead_agent=lead,
        search_subagent=FakeSearchSubagent(),
        citation_agent=FakeCitationAgent(),
        run_store=RunStore(tmp_path),
        report_service=FakeReportService(),
    )
    request = ResearchRequest(query="cost-test", max_iterations=1, parallelism=1)
    result = asyncio.run(orchestrator.run(request))

    assert result.run_stats["agent_model_calls"] == 4
    assert result.run_stats["metered_calls"] == 8
    assert result.run_stats["cost_coverage"] == "full"
    assert result.run_stats["llm_tokens"] == 12000
    assert result.run_stats["usd_spent"] == 0.08


def test_run_stats_include_source_class_and_dated_summary(tmp_path) -> None:
    orchestrator = LeadOrchestrator(
        lead_agent=FakeLeadAgent(),
        search_subagent=FakeSearchSubagent(),
        citation_agent=FakeCitationAgent(),
        run_store=RunStore(tmp_path),
        report_service=FakeReportService(),
    )
    request = ResearchRequest(query="quality-test", max_iterations=1, parallelism=1)
    result = asyncio.run(orchestrator.run(request))

    assert "source_class_counts" in result.run_stats
    assert "dated_evidence_fraction" in result.run_stats
    assert result.run_stats["dated_evidence_fraction"] == 0.0


def test_compact_evidence_carries_source_quality_fields() -> None:
    from shandu.agents.lead import LeadAgent

    compact = LeadAgent._compact_evidence(
        [
            {
                "task_id": "t1",
                "query": "q",
                "requested_url": "https://example.com/a",
                "domain": "example.com",
                "title": "Alpha",
                "snippet": "s",
                "extracted_text": "body",
                "confidence": 0.8,
                "published_at": "2026-01-01",
                "source_class": "journalism",
                "credibility_score": 0.72,
                "quality_flags": ["undated"],
            }
        ],
        [],
    )

    entry = compact[0]
    assert entry["domain"] == "example.com"
    assert entry["published_at"] == "2026-01-01"
    assert entry["source_class"] == "journalism"
    assert entry["credibility_score"] == 0.72
    assert entry["quality_flags"] == ["undated"]
    assert entry["citation_id"] is None


def test_compact_evidence_attaches_citation_id_per_record() -> None:
    from shandu.agents.lead import LeadAgent

    compact = LeadAgent._compact_evidence(
        [
            {"evidence_id": "e1", "task_id": "t1"},
            {"evidence_id": "e2", "task_id": "t1"},
            {"evidence_id": "e3", "task_id": "t2"},
        ],
        [
            {"citation_id": 1, "evidence_ids": ["e1", "e2"]},
            {"citation_id": 2, "evidence_ids": ["e9"]},
        ],
    )

    assert [entry["citation_id"] for entry in compact] == [1, 1, None]


def test_compact_evidence_applies_budget_lowest_score_first() -> None:
    import json

    from shandu.agents.lead import LeadAgent, _REPORTER_EVIDENCE_BUDGET

    payload = [
        {
            "evidence_id": f"e{index}",
            "task_id": "t",
            "query": "q",
            "requested_url": f"https://x.example/{index}",
            "title": f"T{index}",
            "snippet": "s",
            "extracted_text": "x" * 2200,
            "confidence": 1.0,
            "credibility_score": (index + 1) / 150,
        }
        for index in range(150)
    ]
    citations = [{"citation_id": 1, "evidence_ids": ["e0"]}]

    compact = LeadAgent._compact_evidence(payload, citations)

    total = sum(
        len(json.dumps(record, ensure_ascii=False, default=str)) for record in compact
    )
    assert total <= _REPORTER_EVIDENCE_BUDGET
    assert len(compact) < 150
    urls = [record["url"] for record in compact]
    assert "https://x.example/0" in urls
    kept_scores = [
        record["credibility_score"]
        for record in compact
        if record["citation_id"] is None
    ]
    dropped_scores = [
        (index + 1) / 150
        for index in range(1, 150)
        if f"https://x.example/{index}" not in urls
    ]
    assert dropped_scores
    assert min(kept_scores) >= max(dropped_scores)
    assert urls == sorted(urls, key=lambda url: int(url.rsplit("/", 1)[1]))


def test_compact_evidence_gives_small_corpus_full_text() -> None:
    from shandu.agents.lead import LeadAgent

    def payload(count: int) -> list[dict]:
        return [
            {
                "evidence_id": f"e{index}",
                "requested_url": f"https://x.example/{index}",
                "extracted_text": "x" * 9000,
            }
            for index in range(count)
        ]

    small = LeadAgent._compact_evidence(payload(10), [])
    large = LeadAgent._compact_evidence(payload(150), [])

    assert {len(record["extracted_text"]) for record in small} == {9000}
    assert max(len(record["extracted_text"]) for record in large) == 2200


def test_adaptive_continues_while_sub_questions_are_open_or_sources_conflict() -> None:
    confident = CoverageAssessment(coverage_score=0.9, should_continue=False)
    should = LeadOrchestrator._adaptive_should_continue

    assert should(IterationSynthesis(summary="s", coverage=confident)) is False
    assert should(IterationSynthesis(summary="s", coverage=None)) is False
    assert (
        should(IterationSynthesis(summary="s", coverage=confident, open_sub_questions=[2]))
        is True
    )
    assert (
        should(IterationSynthesis(summary="s", coverage=CoverageAssessment(contradiction_count=1)))
        is True
    )


class CapturingSearchSubagent(FakeSearchSubagent):
    def __init__(self) -> None:
        self.seen_calls: list[set[str]] = []

    async def execute_task(
        self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None
    ):
        self.seen_calls.append(set(extracted_urls or ()))
        return await super().execute_task(
            run_scope,
            task,
            request,
            progress_callback=progress_callback,
            extracted_urls=extracted_urls,
        )


def test_orchestrator_passes_already_extracted_urls_per_iteration(tmp_path) -> None:
    subagent = CapturingSearchSubagent()
    orchestrator = LeadOrchestrator(
        lead_agent=FakeLeadAgent(),
        search_subagent=subagent,
        citation_agent=FakeCitationAgent(),
        run_store=RunStore(tmp_path),
        report_service=FakeReportService(),
    )
    request = ResearchRequest(query="q", max_iterations=2, parallelism=1)

    asyncio.run(orchestrator.run(request))

    assert subagent.seen_calls[0] == set()
    assert subagent.seen_calls[1] == {"https://example.com/task-0"}


class _StoppingLead(FakeLeadAgent):
    def __init__(self, coverage: CoverageAssessment | None) -> None:
        self._coverage = coverage

    async def synthesize_iteration(
        self, request, iteration, iteration_evidence, prior_summaries, brief=None, task_memos=None
    ):
        del request, iteration, iteration_evidence, prior_summaries
        return IterationSynthesis(
            summary="s",
            key_findings=[],
            open_questions=[],
            continue_loop=False,
            stop_reason="model stop",
            coverage=self._coverage,
        )


class _RichSearchSubagent(FakeSearchSubagent):
    async def execute_task(
        self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None
    ):
        del run_scope, request, progress_callback, extracted_urls
        return [
            EvidenceRecord(
                evidence_id=f"e-{task.task_id}-{index}",
                task_id=task.task_id,
                query=task.focus,
                requested_url=f"https://d{index}.example/a",
                domain=f"d{index}.example",
                title="T",
                snippet="s",
                extracted_text="x",
                confidence=0.8,
                credibility_score=0.8,
                claims=[Claim(statement="the fact", quote="x", sub_question=1)],
            )
            for index in range(3)
        ]


class _WeakFindingSubagent(FakeSearchSubagent):
    """Each iteration adds a non-credible page with a new claim for sub-question 1."""

    async def execute_task(
        self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None
    ):
        del run_scope, request, progress_callback, extracted_urls
        return [
            EvidenceRecord(
                evidence_id=f"e-{task.task_id}",
                task_id=task.task_id,
                query=task.focus,
                requested_url=f"https://example.com/{task.task_id}",
                title="T",
                snippet="s",
                extracted_text="x",
                confidence=0.8,
                claims=[
                    Claim(statement=f"claim {task.task_id}", quote="x", sub_question=1)
                ],
            )
        ]


class _LaterCredibleSubagent(FakeSearchSubagent):
    """One claim for sub-question 1: first on a non-credible page, then on a
    credible page of one site, which later iterations only repeat."""

    async def execute_task(
        self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None
    ):
        del run_scope, request, progress_callback, extracted_urls
        first = task.task_id == "task-0"
        return [
            EvidenceRecord(
                evidence_id=f"e-{task.task_id}",
                task_id=task.task_id,
                query=task.focus,
                requested_url=f"https://example.com/{task.task_id}",
                domain="first.example" if first else "later.example",
                title="T",
                snippet="s",
                extracted_text="x",
                confidence=0.8,
                credibility_score=None if first else 0.8,
                claims=[Claim(statement="the same fact", quote="x", sub_question=1)],
            )
        ]


def _run_with(lead, subagent, max_iterations: int, store: RunStore):
    orchestrator = LeadOrchestrator(
        lead_agent=lead,
        search_subagent=subagent,
        citation_agent=FakeCitationAgent(),
        run_store=store,
        report_service=FakeReportService(),
    )
    return asyncio.run(
        orchestrator.run(
            ResearchRequest(query="q", max_iterations=max_iterations, parallelism=1)
        )
    )


def test_adaptive_ignores_model_stop_on_weak_coverage(tmp_path) -> None:
    lead = _StoppingLead(
        CoverageAssessment(
            coverage_score=0.1,
            open_question_severity=0.9,
            contradiction_count=0,
            recency_score=0.5,
            should_continue=False,
        )
    )

    result = _run_with(lead, _WeakFindingSubagent(), 3, RunStore(tmp_path))

    assert result.run_stats["iterations"] == 3


def test_adaptive_stops_on_strong_corpus(tmp_path) -> None:
    lead = _StoppingLead(
        CoverageAssessment(
            coverage_score=0.9,
            open_question_severity=0.1,
            contradiction_count=0,
            recency_score=0.9,
            should_continue=False,
        )
    )

    result = _run_with(lead, _RichSearchSubagent(), 5, RunStore(tmp_path))

    assert result.run_stats["iterations"] == 1


def test_adaptive_without_coverage_follows_open_sub_questions(tmp_path) -> None:
    result = _run_with(_StoppingLead(None), _WeakFindingSubagent(), 3, RunStore(tmp_path))

    assert result.run_stats["iterations"] == 3


def test_adaptive_stops_when_an_iteration_adds_nothing_to_the_checklist(tmp_path) -> None:
    result = _run_with(_StoppingLead(None), FakeSearchSubagent(), 4, RunStore(tmp_path))

    assert result.run_stats["iterations"] == 2


def test_adaptive_stops_without_gain_even_while_sources_conflict(tmp_path) -> None:
    lead = _StoppingLead(CoverageAssessment(contradiction_count=2))

    result = _run_with(lead, FakeSearchSubagent(), 4, RunStore(tmp_path))

    assert result.run_stats["iterations"] == 2


def test_adaptive_counts_a_new_credible_source_as_gain(tmp_path) -> None:
    result = _run_with(_StoppingLead(None), _LaterCredibleSubagent(), 5, RunStore(tmp_path))

    assert result.run_stats["iterations"] == 3


class _PlanStoppingLead(FakeLeadAgent):
    async def create_iteration_plan(
        self, request, iteration, prior_summaries, memory_context, brief=None
    ):
        del request, prior_summaries, memory_context
        return IterationPlan(
            iteration_index=iteration,
            goals=[f"goal-{iteration}"],
            subagent_tasks=[
                SubagentTask(
                    task_id=f"task-{iteration}",
                    focus="focus",
                    search_queries=["q"],
                    expected_output="out",
                )
            ],
            continue_loop=iteration == 0,
        )


class _CountingSearchSubagent(FakeSearchSubagent):
    def __init__(self) -> None:
        self.calls = 0

    async def execute_task(
        self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None
    ):
        self.calls += 1
        return await super().execute_task(
            run_scope,
            task,
            request,
            progress_callback=progress_callback,
            extracted_urls=extracted_urls,
        )


def test_orchestrator_runs_final_plan_tasks_then_stops(tmp_path) -> None:
    subagent = _CountingSearchSubagent()
    result = _run_with(_PlanStoppingLead(), subagent, 3, RunStore(tmp_path))

    assert result.run_stats["iterations"] == 2
    assert subagent.calls == 2


class _ContextCapturingLead(FakeLeadAgent):
    def __init__(self) -> None:
        self.contexts: list[list[tuple[str, object]]] = []

    async def create_iteration_plan(
        self, request, iteration, prior_summaries, memory_context, brief=None
    ):
        self.contexts.append(list(memory_context))
        return await super().create_iteration_plan(
            request, iteration, prior_summaries, memory_context
        )


def test_planner_context_lists_prior_focuses_and_queries_only(tmp_path) -> None:
    import json

    lead = _ContextCapturingLead()
    _run_with(lead, FakeSearchSubagent(), 2, RunStore(tmp_path))

    assert lead.contexts[0] == [("prior_task_focuses", []), ("queries_run", [])]
    assert lead.contexts[1] == [
        ("prior_task_focuses", ["focus"]),
        ("queries_run", ["q"]),
    ]
    assert "max_iterations" not in json.dumps(lead.contexts[1])


class _RaisingLead(FakeLeadAgent):
    async def create_iteration_plan(
        self, request, iteration, prior_summaries, memory_context, brief=None
    ):
        raise RuntimeError("plan boom")


def test_failed_run_persists_failed_status_and_events(tmp_path) -> None:
    store = RunStore(tmp_path)
    orchestrator = LeadOrchestrator(
        lead_agent=_RaisingLead(),
        search_subagent=FakeSearchSubagent(),
        citation_agent=FakeCitationAgent(),
        run_store=store,
        report_service=FakeReportService(),
    )
    seen: dict[str, str] = {}

    async def on_event(event) -> None:
        if event.stage == "bootstrap":
            seen["run_id"] = event.metrics["run_id"]

    with pytest.raises(RuntimeError, match="plan boom"):
        asyncio.run(
            orchestrator.run(
                ResearchRequest(
                    query="fail-test", max_iterations=1, parallelism=1
                ),
                progress_callback=on_event,
            )
        )

    status = store.load(seen["run_id"]).status
    assert status["status"] == "failed"
    assert "plan boom" in status["error"]
    events = store.events(seen["run_id"])
    assert events and events[0]["stage"] == "bootstrap"


class _BlockingLead(FakeLeadAgent):
    async def create_iteration_plan(
        self, request, iteration, prior_summaries, memory_context, brief=None
    ):
        await asyncio.sleep(3600)


def test_cancelled_run_persists_cancelled_status(tmp_path) -> None:
    store = RunStore(tmp_path)
    orchestrator = LeadOrchestrator(
        lead_agent=_BlockingLead(),
        search_subagent=FakeSearchSubagent(),
        citation_agent=FakeCitationAgent(),
        run_store=store,
        report_service=FakeReportService(),
    )
    seen: dict[str, str] = {}
    started = asyncio.Event()

    async def on_event(event) -> None:
        if event.stage == "bootstrap":
            seen["run_id"] = event.metrics["run_id"]
            started.set()

    async def main() -> None:
        task = asyncio.create_task(
            orchestrator.run(
                ResearchRequest(
                    query="cancel-test", max_iterations=1, parallelism=1
                ),
                progress_callback=on_event,
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())

    assert store.load(seen["run_id"]).status["status"] == "cancelled"
    assert store.events(seen["run_id"])


class _PartlyMeteredWriter(FakeLeadAgent):
    last_llm_usage = {"cost_usd": 0.01, "total_tokens": 10}
    last_call_count = 3


def test_unmetered_writer_calls_make_cost_coverage_partial(tmp_path) -> None:
    orchestrator = LeadOrchestrator(
        lead_agent=_PartlyMeteredWriter(),
        search_subagent=FakeSearchSubagent(),
        citation_agent=FakeCitationAgent(),
        run_store=RunStore(tmp_path),
        report_service=FakeReportService(),
    )

    result = asyncio.run(
        orchestrator.run(ResearchRequest(query="q", max_iterations=1, parallelism=1))
    )

    assert result.run_stats["agent_model_calls"] == 6
    assert result.run_stats["cost_coverage"] == "partial"


def test_orchestrator_empty_audit_preserves_citations_and_isolates_callback(tmp_path) -> None:
    from types import SimpleNamespace

    from shandu.agents.auditor import AuditOutcome
    from shandu.contracts import FinalReportDraft, RunEvent

    class StubLead:
        fallback_count = 0
        last_fallback_reason = None
        last_llm_usage = None
        last_call_count = 1

        async def create_brief(self, request):
            return ResearchBrief(scope=request.query, sub_questions=[request.query])

        async def create_iteration_plan(self, **kwargs):
            del kwargs
            return IterationPlan(iteration_index=0, subagent_tasks=[], continue_loop=False)

        async def build_final_report(self, **kwargs):
            del kwargs
            return FinalReportDraft(
                title="R",
                executive_summary="S",
                sections=[],
                markdown="# R\n\nUncited body paragraph.",
            )

    class StubCitation:
        async def build_citations(self, query, evidence):
            del query, evidence
            return [
                CitationEntry(
                    citation_id=1,
                    evidence_ids=["e1"],
                    url="https://example.com",
                    title="Example",
                    publisher="example.com",
                    accessed_at="2026-11-27",
                )
            ]

    class EmptyAuditor:
        async def audit(self, markdown, citations, evidence):
            del citations, evidence
            return AuditOutcome(markdown=markdown, verdicts=[], llm_usage=None, calls=0)

    store = RunStore(tmp_path / "runs")
    orch = LeadOrchestrator(
        lead_agent=StubLead(),  # type: ignore[arg-type]
        search_subagent=SimpleNamespace(),  # type: ignore[arg-type]
        citation_agent=StubCitation(),
        run_store=store,
        report_service=ReportService(),
        auditor=EmptyAuditor(),
    )

    def broken_callback(event: RunEvent) -> None:
        if event.stage == "complete":
            raise BrokenPipeError("pipe closed")

    result = asyncio.run(
        orch.run(ResearchRequest(query="q", max_iterations=1, audit=True), progress_callback=broken_callback)
    )
    assert len(result.citations) == 1
    assert "## References" in result.report_markdown
    assert store.load(result.run_id).status["status"] == "completed"


def test_resume_at_report_stage_and_rewrite_report_validation(tmp_path) -> None:
    from shandu.contracts import RunEvent
    from shandu.runtime.calls import ProviderRejectedError, _rejection
    from shandu.services.run_store import CompletedIteration

    rejected = _rejection(
        'litellm.NotFoundError: {"error": {"message": "The model \\"gpt-9\\" does not exist"}}'
    )
    assert rejected is not None
    assert 'The model "gpt-9" does not exist' in str(rejected)

    store = RunStore(tmp_path / "runs")
    request = ResearchRequest(query="q", max_iterations=1, parallelism=1)
    store.create("run1", request, None)
    store.save_brief("run1", ResearchBrief(scope="q", sub_questions=["q"]))
    store.save_iteration(
        "run1",
        CompletedIteration(
            index=0,
            plan=IterationPlan(iteration_index=0, subagent_tasks=[], continue_loop=False),
            synthesis=IterationSynthesis(summary="done", continue_loop=False),
            counters={},
            ends_research=True,
        ),
    )

    events: list[RunEvent] = []
    orch = LeadOrchestrator(
        lead_agent=FakeLeadAgent(),
        search_subagent=FakeSearchSubagent(),
        citation_agent=FakeCitationAgent(),
        run_store=store,
        report_service=FakeReportService(),
    )
    asyncio.run(orch.resume("run1", progress_callback=events.append))
    assert events[0].message == "Resuming run at report stage"

    with pytest.raises(ValueError, match="Unknown rewrite_report override"):
        asyncio.run(orch.rewrite_report("run1", overrides={"writer": "openai/gpt-4o"}))

    with pytest.raises(ValueError):
        asyncio.run(orch.rewrite_report("run1", overrides={"detail_level": "bogus"}))

    # Parallel fatal errors in one batch must not leak unretrieved task exceptions.
    loop_errors: list[dict] = []

    class DualRejectSubagent:
        async def execute_task(self, *args, **kwargs):
            del args, kwargs
            raise ProviderRejectedError("key", "bad key")

    async def run_parallel_fatal() -> None:
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: loop_errors.append(context)
        )
        fatal_orch = LeadOrchestrator(
            lead_agent=ParallelLeadAgent(),
            search_subagent=DualRejectSubagent(),
            citation_agent=FakeCitationAgent(),
            run_store=RunStore(tmp_path / "fatal"),
            report_service=FakeReportService(),
        )
        with pytest.raises(ProviderRejectedError):
            await fatal_orch.run(ResearchRequest(query="q", max_iterations=1, parallelism=4))
        await asyncio.sleep(0)

    asyncio.run(run_parallel_fatal())
    assert loop_errors == []


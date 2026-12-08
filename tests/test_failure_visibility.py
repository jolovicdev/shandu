from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from shandu.agents.lead import _REPORTER_EVIDENCE_BUDGET, LeadAgent
from shandu.agents.search_subagent import SearchSubagent
from shandu.contracts import (
    ResearchBrief,
    IterationPlan,
    IterationSynthesis,
    ResearchRequest,
    SubagentTask,
)
from shandu.orchestration.lead_orchestrator import LeadOrchestrator
from shandu.runtime.calls import ProviderRejectedError, _rejection
from shandu.services.run_store import RunStore
from shandu.services.report import ReportService
from shandu.services.scrape import ScrapedPage
from shandu.services.search import SearchHit, SearchService


class _FailedDesk:
    async def arun(self, worker, job):
        del worker, job
        return SimpleNamespace(status="failed", errors=["401 Unauthorized"], data=None)


class _ModelRuntime:
    def __init__(self, desk: object) -> None:
        self.settings = SimpleNamespace(model="m")
        self.desk = desk


def _request() -> ResearchRequest:
    return ResearchRequest(query="q", max_iterations=1, parallelism=1)


@pytest.mark.parametrize(
    "method",
    ["create_brief", "create_iteration_plan", "synthesize_iteration", "build_final_report"],
)
def test_lead_failure_logs_and_exposes_reason(caplog, method) -> None:
    agent = LeadAgent(runtime=_ModelRuntime(_FailedDesk()))
    with caplog.at_level(logging.WARNING, logger="shandu.agents.lead"):
        if method == "create_brief":
            brief = asyncio.run(agent.create_brief(_request()))
            assert brief.sub_questions == ["q"]
        elif method == "create_iteration_plan":
            plan = asyncio.run(agent.create_iteration_plan(_request(), 0, [], []))
            assert isinstance(plan, IterationPlan)
        elif method == "synthesize_iteration":
            synthesis = asyncio.run(
                agent.synthesize_iteration(_request(), 0, [], [])
            )
            assert isinstance(synthesis, IterationSynthesis)
        else:
            draft = asyncio.run(agent.build_final_report(_request(), [], [], []))
            assert draft.title

    assert any("401" in record.message for record in caplog.records)
    assert agent.last_fallback_reason is not None
    assert "401" in agent.last_fallback_reason


class _EmptyThenReportDesk:
    def __init__(self, empty_calls: int, filler: str = "") -> None:
        self.calls = 0
        self._empty_calls = empty_calls
        self._filler = filler

    async def arun(self, worker, job):
        del worker, job
        self.calls += 1
        content = self._filler if self.calls <= self._empty_calls else "# Title\n\nBody [1]."
        return SimpleNamespace(
            status="completed",
            content=content,
            metrics={"usage": {"total_tokens": 10}, "cost_usd": 0.01},
        )


def test_reporter_retries_empty_content_and_sums_usage() -> None:
    desk = _EmptyThenReportDesk(empty_calls=2)
    agent = LeadAgent(runtime=_ModelRuntime(desk))

    draft = asyncio.run(agent.build_final_report(_request(), [], [], []))

    assert draft.markdown == "# Title\n\nBody [1]."
    assert agent.fallback_count == 0
    assert agent.last_llm_usage == {"total_tokens": 30, "cost_usd": 0.03, "llm_calls": 3}


class _RecordingDesk:
    def __init__(self) -> None:
        self.inputs: list[str] = []

    async def arun(self, worker, job):
        del worker
        self.inputs.append(job.input)
        return SimpleNamespace(status="completed", content="# Title\n\nBody [1].", metrics={})


@pytest.mark.parametrize(
    ("detail_level", "sources", "limit"),
    [("auto", 0, 400), ("auto", 2, 600), ("auto", 30, 9000), ("concise", 30, 1200), ("high", 2, 600)],
)
def test_report_length_follows_the_cited_sources(detail_level, sources, limit) -> None:
    # Two copies of each work share one citation, so copies do not add length.
    evidence = [
        {"evidence_id": f"e{index}{copy}", "confidence": 0.9, "credibility_score": 0.9}
        for index in range(sources)
        for copy in "ab"
    ]
    citations = [
        {"citation_id": index + 1, "evidence_ids": [f"e{index}a", f"e{index}b"]}
        for index in range(sources)
    ]
    desk = _RecordingDesk()
    agent = LeadAgent(runtime=_ModelRuntime(desk))
    request = ResearchRequest(query="q", detail_level=detail_level)

    asyncio.run(agent.build_final_report(request, [], evidence, citations))

    assert f"Keep the body under {limit} words" in desk.inputs[0]


@pytest.mark.parametrize(("records", "chars"), [(1, 130_000), (2, 70_000), (20, 7_000)])
def test_every_record_of_a_corpus_that_fits_reaches_the_writer(records, chars) -> None:
    line = 'a "quoted" line of text\n'
    evidence = [
        {
            "evidence_id": f"e{index}",
            "requested_url": f"https://example.org/{index}",
            "title": f"Title {index}",
            "snippet": "snippet " * 20,
            "extracted_text": (line * (chars // len(line) + 1))[:chars],
            "confidence": 0.9,
            "credibility_score": 0.9,
        }
        for index in range(records)
    ]
    citations = [
        {"citation_id": index + 1, "evidence_ids": [f"e{index}"]} for index in range(records)
    ]
    desk = _RecordingDesk()
    agent = LeadAgent(runtime=_ModelRuntime(desk))

    asyncio.run(agent.build_final_report(_request(), [], evidence, citations))

    job_input = desk.inputs[0]
    sent = json.loads(job_input.split("Input JSON:\n", 1)[1])["evidence"]
    assert len(sent) == records
    assert (
        sum(len(json.dumps(record, ensure_ascii=False)) for record in sent)
        <= _REPORTER_EVIDENCE_BUDGET
    )
    assert f"Keep the body under {max(400, 300 * records)} words" in job_input


@pytest.mark.parametrize(
    ("entry", "sent"),
    [
        ({"confidence": 0.0}, 0.0),
        ({"confidence": 0.8}, 0.8),
        ({"confidence": None}, 0.5),
        ({"confidence": "n/a"}, 0.5),
        ({}, 0.5),
    ],
)
def test_confidence_reaches_the_writer_as_recorded(entry, sent) -> None:
    compact = LeadAgent._compact_evidence([{"evidence_id": "e1", **entry}], [])

    assert compact[0]["confidence"] == sent


def test_zero_confidence_ranks_last_for_the_evidence_budget() -> None:
    evidence = [
        {
            "evidence_id": f"e{index}",
            "requested_url": f"https://x.example/{index}",
            "extracted_text": "x" * 3000,
            "confidence": 0.0 if index == 0 else 0.3,
            "credibility_score": 0.9,
        }
        for index in range(100)
    ]

    compact = LeadAgent._compact_evidence(evidence, [])

    assert len(compact) < len(evidence)
    assert "https://x.example/0" not in [record["url"] for record in compact]


def test_reporter_falls_back_after_repeated_empty_content() -> None:
    desk = _EmptyThenReportDesk(empty_calls=99)
    agent = LeadAgent(runtime=_ModelRuntime(desk))

    asyncio.run(agent.build_final_report(_request(), [], [], []))

    assert desk.calls == 3
    assert agent.last_fallback_reason == "reporter returned empty content"


class _HangingDesk:
    async def arun(self, worker, job):
        del worker, job
        await asyncio.sleep(3600)


def test_planner_falls_back_when_the_model_call_never_returns(monkeypatch) -> None:
    monkeypatch.setattr("shandu.runtime.calls.STRUCTURED_CALL_SECONDS", 0.01)
    agent = LeadAgent(runtime=_ModelRuntime(_HangingDesk()))

    plan = asyncio.run(agent.create_iteration_plan(_request(), 0, [], []))

    assert agent.fallback_count == 1
    assert plan.subagent_tasks


class _HangOnceDesk:
    def __init__(self) -> None:
        self.calls = 0

    async def arun(self, worker, job):
        del worker, job
        self.calls += 1
        if self.calls == 1:
            await asyncio.sleep(3600)
        return SimpleNamespace(
            status="completed",
            content="# Title\n\nBody [1].",
            metrics={"usage": {"total_tokens": 10}, "cost_usd": 0.01},
        )


def test_reporter_retries_a_call_that_never_returns(monkeypatch) -> None:
    monkeypatch.setattr("shandu.runtime.calls.WRITER_CALL_SECONDS", 0.01)
    desk = _HangOnceDesk()
    agent = LeadAgent(runtime=_ModelRuntime(desk))

    draft = asyncio.run(agent.build_final_report(_request(), [], [], []))

    assert draft.markdown == "# Title\n\nBody [1]."
    assert desk.calls == 2


def test_reporter_falls_back_when_every_call_times_out(monkeypatch) -> None:
    monkeypatch.setattr("shandu.runtime.calls.WRITER_CALL_SECONDS", 0.01)
    agent = LeadAgent(runtime=_ModelRuntime(_HangingDesk()))

    draft = asyncio.run(agent.build_final_report(_request(), [], [], []))

    assert draft.markdown is None
    assert agent.last_fallback_reason == "reporter timed out"


_REFUSAL = "The request was rejected because it was considered high risk"


def test_reporter_retries_a_refusal_returned_in_place_of_the_report() -> None:
    desk = _EmptyThenReportDesk(empty_calls=1, filler=_REFUSAL)
    agent = LeadAgent(runtime=_ModelRuntime(desk))

    draft = asyncio.run(agent.build_final_report(_request(), [], [], []))

    assert draft.markdown == "# Title\n\nBody [1]."
    assert desk.calls == 2


def test_reporter_falls_back_when_every_attempt_is_a_refusal() -> None:
    desk = _EmptyThenReportDesk(empty_calls=99, filler=_REFUSAL)
    agent = LeadAgent(runtime=_ModelRuntime(desk))

    draft = asyncio.run(agent.build_final_report(_request(), [], [], []))

    assert draft.markdown is None
    assert agent.last_fallback_reason == f"reporter returned no report: {_REFUSAL}"


class _AlphaSearch:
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


class _SinglePageScrape:
    def __init__(self, page: ScrapedPage) -> None:
        self._page = page

    async def scrape_many(self, urls):
        del urls
        return [self._page], 0


def test_extractor_failure_logs_and_traces_reason(caplog) -> None:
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
        runtime=_ModelRuntime(_FailedDesk()),
        search_service=_AlphaSearch(),
        scrape_service=scrape,
    )
    task = SubagentTask(
        task_id="t", focus="focus", search_queries=["q"], expected_output="out"
    )
    request = ResearchRequest(
        query="q", max_pages_per_task=1, max_results_per_query=1
    )
    traces: list[tuple[str, dict]] = []

    async def run():
        return await subagent.execute_task(
            "run:1", task, request, progress_callback=lambda *a: traces.append(a)
        )

    with caplog.at_level(logging.WARNING, logger="shandu.agents.search_subagent"):
        evidence = asyncio.run(run())

    assert len(evidence) == 1
    assert any("401" in record.message for record in caplog.records)
    fallbacks = [p for t, p in traces if t == "extraction_fallback"]
    assert len(fallbacks) == 1
    assert "401" in str(fallbacks[0].get("reason", ""))


class _FailingLead:
    fallback_count = 0
    last_fallback_reason: str | None = None

    async def create_brief(self, request):
        return ResearchBrief(scope=request.query, sub_questions=[request.query])

    async def create_iteration_plan(
        self, request, iteration, prior_summaries, memory_context, brief=None
    ):
        del request, prior_summaries, memory_context
        type(self).fallback_count += 1
        type(self).last_fallback_reason = "planner 401 Unauthorized"
        return IterationPlan(
            iteration_index=iteration,
            goals=["q"],
            subagent_tasks=[],
            continue_loop=False,
        )

    async def synthesize_iteration(
        self, request, iteration, iteration_evidence, prior_summaries, brief=None, task_memos=None
    ):
        raise AssertionError("unreachable")

    async def build_final_report(
        self, request, iteration_summaries, evidence_payload, citations_payload, brief=None
    ):
        from shandu.contracts import FinalReportDraft

        del request, iteration_summaries, evidence_payload, citations_payload
        return FinalReportDraft(title="t", executive_summary="s")


class _EmptySearchSubagent:
    async def execute_task(
        self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None
    ):
        del run_scope, task, request, progress_callback, extracted_urls
        return []


class _EmptyCitationAgent:
    async def build_citations(self, query, evidence):
        del query, evidence
        return []


def test_orchestrator_carries_fallback_reason_in_event_and_stats(tmp_path) -> None:
    _FailingLead.fallback_count = 0
    _FailingLead.last_fallback_reason = None
    orchestrator = LeadOrchestrator(
        lead_agent=_FailingLead(),
        search_subagent=_EmptySearchSubagent(),
        citation_agent=_EmptyCitationAgent(),
        run_store=RunStore(tmp_path),
        report_service=ReportService(),
    )
    events: list = []

    async def run():
        return await orchestrator.run(_request(), progress_callback=events.append)

    result = asyncio.run(run())

    error_events = [e for e in events if e.stage == "error"]
    assert error_events
    assert "401" in str(error_events[0].payload.get("reason", ""))
    assert "fallback_reasons" in result.run_stats
    assert any("401" in str(r) for r in result.run_stats["fallback_reasons"])


class _RaisingClient:
    def text(self, *, query, region, safesearch, max_results, backend):
        del query, region, safesearch, max_results, backend
        raise ConnectionError("network down")


class _EmptyClient:
    def text(self, *, query, region, safesearch, max_results, backend):
        del query, region, safesearch, max_results, backend
        return []


def test_search_all_backends_failed_reports_failure(caplog) -> None:
    service = SearchService()
    service._ddgs = lambda *, timeout: _RaisingClient()

    with caplog.at_level(logging.WARNING, logger="shandu.services.search"):
        hits = asyncio.run(service.search("q", 5))

    assert hits == []
    assert any("backend" in record.message.lower() for record in caplog.records)
    assert service.last_error is not None
    assert "network down" in service.last_error


def test_search_zero_hits_is_not_a_backend_failure() -> None:
    service = SearchService()
    service._ddgs = lambda *, timeout: _EmptyClient()

    hits = asyncio.run(service.search("q", 5))

    assert hits == []
    assert service.last_error is None


class _PlanDesk:
    def __init__(self, payload: object) -> None:
        self._payload = payload

    async def arun(self, worker, job):
        del worker, job
        return SimpleNamespace(status="completed", data=self._payload)


def test_planner_success_keeps_short_task_list_unpadded() -> None:
    from shandu.agents.lead import _PlannedTask, _PlanPayload

    desk = _PlanDesk(
        _PlanPayload(
            goals=["g"],
            subagent_tasks=[
                _PlannedTask(
                    task_id="t1",
                    focus="physics question",
                    search_queries=["physics q"],
                    expected_output="out",
                    sub_questions=[],
                    scholarly=False,
                )
            ],
            continue_loop=True,
            stop_reason=None,
        )
    )
    agent = LeadAgent(runtime=_ModelRuntime(desk))
    request = ResearchRequest(query="physics q", max_iterations=2, parallelism=3)

    plan = asyncio.run(agent.create_iteration_plan(request, 0, [], []))

    assert [task.task_id for task in plan.subagent_tasks] == ["t1"]


def test_planner_success_caps_overlong_task_list() -> None:
    from shandu.agents.lead import _PlannedTask, _PlanPayload

    desk = _PlanDesk(
        _PlanPayload(
            goals=["g"],
            subagent_tasks=[
                _PlannedTask(
                    task_id=f"t{index}",
                    focus=f"focus {index}",
                    search_queries=[f"q{index}"],
                    expected_output="out",
                    sub_questions=[],
                    scholarly=False,
                )
                for index in range(5)
            ],
            continue_loop=True,
            stop_reason=None,
        )
    )
    agent = LeadAgent(runtime=_ModelRuntime(desk))
    request = ResearchRequest(query="q", max_iterations=2, parallelism=2)

    plan = asyncio.run(agent.create_iteration_plan(request, 0, [], []))

    assert [task.task_id for task in plan.subagent_tasks] == ["t0", "t1"]


def test_planner_failure_pads_to_parallelism() -> None:
    agent = LeadAgent(runtime=_ModelRuntime(_FailedDesk()))
    request = ResearchRequest(query="q", max_iterations=2, parallelism=3)

    plan = asyncio.run(agent.create_iteration_plan(request, 0, [], []))

    assert len(plan.subagent_tasks) == 3


def test_normalize_tasks_drops_empty_focus_and_repairs_ids() -> None:
    request = ResearchRequest(query="q", max_iterations=2, parallelism=3)

    tasks = LeadAgent._normalize_tasks(
        [
            SubagentTask(task_id="t1", focus="  ", search_queries=["q"]),
            SubagentTask(task_id="dup", focus="first lane", search_queries=[]),
            SubagentTask(task_id="dup", focus="second lane", search_queries=["q2"]),
        ],
        request,
        0,
    )

    assert [task.focus for task in tasks] == ["first lane", "second lane"]
    assert tasks[0].task_id == "dup"
    assert tasks[0].search_queries == ["first lane"]
    assert tasks[1].task_id != "dup"
    assert tasks[1].task_id.startswith("iter_1_task_")


def test_normalize_tasks_keeps_only_existing_sub_question_indices() -> None:
    request = ResearchRequest(query="q", max_iterations=2, parallelism=3)

    tasks = LeadAgent._normalize_tasks(
        [SubagentTask(task_id="t1", focus="lane", sub_questions=[3, 0, 2, 9, 2])],
        request,
        0,
        sub_question_count=3,
    )

    assert tasks[0].sub_questions == [2, 3]


def test_fallback_tasks_cover_parallelism_with_unique_ids() -> None:
    request = ResearchRequest(query="physics question", max_iterations=2, parallelism=3)

    tasks = LeadAgent._fallback_tasks(request, 1)

    assert len(tasks) == 3
    assert len({task.task_id for task in tasks}) == 3
    assert tasks[0].focus == "physics question"
    assert all(task.search_queries for task in tasks)


def test_extract_title_prefers_h1_then_query() -> None:
    assert (
        LeadAgent._extract_title("# Real Title\n\nBody", "fallback query")
        == "Real Title"
    )
    assert LeadAgent._extract_title("no heading here", "fallback query") == (
        "fallback query"
    )
    assert LeadAgent._extract_title("", "") == "Research Report"


def test_extract_summary_reads_executive_section_then_prose() -> None:
    markdown = (
        "# Title\n\n## Executive Summary\n\nFirst line.\nSecond line.\n\n"
        "## Details\n\nLater."
    )
    assert LeadAgent._extract_summary(markdown) == "First line. Second line."
    assert LeadAgent._extract_summary("# Title\n\nBody prose here.") == (
        "Body prose here."
    )
    assert LeadAgent._extract_summary("# Only Headings\n\n## Sub") == (
        "Summary unavailable."
    )


_REJECTED_KEY = (
    'litellm.BadRequestError: DeepseekException - {"error":{"message":"Authentication Fails, '
    'Your api key: ****0000 is invalid (request_id: 35ac)","type":"authentication_error"}}'
)


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        (_REJECTED_KEY, "key"),
        ("litellm.AuthenticationError: OpenAIException - Incorrect API key provided", "key"),
        ('litellm.BadRequestError: VertexAIException - {"status": "PERMISSION_DENIED"}', "key"),
        ("litellm.BadRequestError: AnthropicException - invalid x-api-key", "key"),
        ("litellm.AuthenticationError: ", "key"),
        ("litellm.BadRequestError: LLM Provider NOT provided. You passed model=bogus/x", "model"),
        (
            'litellm.BadRequestError: DeepseekException - {"error":{"message":"The supported API '
            'model names are deepseek-flash, but you passed deepseek-x."}}',
            "model",
        ),
        ("litellm.NotFoundError: OpenAIException - The model `gpt-9` does not exist", "model"),
        ("litellm.RateLimitError: OpenAIException - insufficient_quota", "credit"),
        ('litellm.APIError: DeepseekException - {"error":{"message":"Insufficient Balance"}}', "credit"),
        ("litellm.RateLimitError: DeepseekException - Rate limit reached for api key", None),
        ("litellm.InternalServerError: DeepseekException - Service unavailable", None),
        ("1 validation error for Payload\n  input_value='Rotate your API key'", None),
        ("401 Unauthorized", None),
    ],
)
def test_provider_replies_that_no_retry_fixes_are_told_apart(text, kind) -> None:
    rejected = _rejection(text)
    assert (rejected.kind if rejected else None) == kind


def test_a_rejection_names_the_provider_message_without_request_ids() -> None:
    rejected = _rejection(_REJECTED_KEY)
    assert str(rejected) == (
        "The model provider rejected the API key: "
        "Authentication Fails, Your api key: ****0000 is invalid"
    )


class _RejectingDesk:
    async def arun(self, worker, job):
        del worker, job
        return SimpleNamespace(status="failed", errors=[_REJECTED_KEY], data=None, metrics={})


@pytest.mark.parametrize(
    "method",
    [
        "create_brief",
        "clarifying_questions",
        "create_iteration_plan",
        "synthesize_iteration",
        "build_final_report",
    ],
)
def test_a_rejected_lead_call_stops_instead_of_falling_back(method) -> None:
    agent = LeadAgent(runtime=_ModelRuntime(_RejectingDesk()))
    calls = {
        "create_brief": lambda: agent.create_brief(_request()),
        "clarifying_questions": lambda: agent.clarifying_questions("q"),
        "create_iteration_plan": lambda: agent.create_iteration_plan(_request(), 0, [], []),
        "synthesize_iteration": lambda: agent.synthesize_iteration(_request(), 0, [], []),
        "build_final_report": lambda: agent.build_final_report(_request(), [], [], []),
    }
    with pytest.raises(ProviderRejectedError):
        asyncio.run(calls[method]())


class _TwoHitSearch:
    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        del query, max_results
        return [
            SearchHit(query="q", url=f"https://example.com/{name}", title=name, snippet="s")
            for name in ("a", "b")
        ]


class _RejectsOneWorkerDesk:
    """Rejects the named worker's calls; any other call fails as an ordinary error."""

    def __init__(self, worker_name: str) -> None:
        self.worker_name = worker_name

    async def arun(self, worker, job):
        del job
        errors = [_REJECTED_KEY if worker.name == self.worker_name else "boom"]
        return SimpleNamespace(status="failed", errors=errors, data=None, metrics={})


@pytest.mark.parametrize(
    ("search", "worker_name"),
    [(_AlphaSearch(), "SubagentExtractor"), (_TwoHitSearch(), "SubagentSelector")],
    ids=["extract", "select"],
)
def test_a_rejected_subagent_call_stops_the_task(search, worker_name) -> None:
    page = ScrapedPage(
        requested_url="https://example.com/a",
        url="https://example.com/a",
        title="Alpha",
        text="page text body",
        domain="example.com",
    )
    subagent = SearchSubagent(
        runtime=_ModelRuntime(_RejectsOneWorkerDesk(worker_name)),
        search_service=search,
        scrape_service=_SinglePageScrape(page),
    )
    task = SubagentTask(task_id="t", focus="focus", search_queries=["q"], expected_output="out")
    request = ResearchRequest(query="q", max_pages_per_task=1, max_results_per_query=2)

    with pytest.raises(ProviderRejectedError):
        asyncio.run(subagent.execute_task("run:1", task, request))


class _OneTaskLead(_FailingLead):
    async def create_iteration_plan(
        self, request, iteration, prior_summaries, memory_context, brief=None
    ):
        del request, prior_summaries, memory_context
        return IterationPlan(
            iteration_index=iteration,
            goals=["q"],
            subagent_tasks=[SubagentTask(task_id="t", focus="f", search_queries=["q"])],
            continue_loop=False,
        )


class _RejectedSubagent:
    async def execute_task(
        self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None
    ):
        raise ProviderRejectedError("key", "invalid")


def test_a_rejected_task_stops_the_run_and_marks_it_failed(tmp_path) -> None:
    store = RunStore(tmp_path)
    orchestrator = LeadOrchestrator(
        lead_agent=_OneTaskLead(),
        search_subagent=_RejectedSubagent(),
        citation_agent=_EmptyCitationAgent(),
        run_store=store,
        report_service=ReportService(),
    )

    with pytest.raises(ProviderRejectedError):
        asyncio.run(orchestrator.run(_request()))

    (run,) = store.list_runs()
    status = store.load(run.run_id).status
    assert status["status"] == "failed"
    assert "rejected the API key" in status["error"]


def test_calls_rejection_handles_instructor_wrapper_and_ignores_transient_5xx() -> None:
    from shandu.runtime.calls import _rejection

    wrapped = (
        "<failed_attempts>\n<last_exception>\n"
        "    litellm.AuthenticationError: Invalid API key\n</last_exception>"
    )
    rejected = _rejection(wrapped)
    assert rejected is not None and rejected.kind == "key"

    transient = "litellm.ServiceUnavailableError: Authentication service temporarily unavailable"
    assert _rejection(transient) is None

    quota = "litellm.RateLimitError: You exceeded your current quota, please check your plan."
    q_rej = _rejection(quota)
    assert q_rej is not None and q_rej.kind == "credit"

    openrouter_model = "litellm.BadRequestError: foo/bar is not a valid model ID"
    m_rej = _rejection(openrouter_model)
    assert m_rej is not None and m_rej.kind == "model"


def test_async_runner_rejects_same_thread_reentry() -> None:
    from shandu.runtime.async_runner import AsyncRunner

    runner = AsyncRunner()

    async def nested() -> None:
        with pytest.raises(RuntimeError):
            runner.run(asyncio.sleep(0))

    runner.run(nested())


def test_lead_planner_empty_plan_guard_today_field_and_empty_evidence_stop_reason() -> None:
    import json

    from shandu.agents.lead import _PlanPayload
    from shandu.contracts import IterationSynthesis

    captured: list[dict] = []

    class EmptyPlanDesk:
        def __init__(self, continue_loop: bool) -> None:
            self.continue_loop = continue_loop

        async def arun(self, worker, job):
            del worker
            captured.append(json.loads(job.input.split("Input JSON:\n", 1)[1]))
            return SimpleNamespace(
                status="completed",
                data=_PlanPayload(
                    goals=[],
                    subagent_tasks=[],
                    continue_loop=self.continue_loop,
                    stop_reason="done" if not self.continue_loop else None,
                ),
                metrics={},
            )

    # Empty plan with continue_loop=True falls back instead of aborting research.
    lead1 = LeadAgent(runtime=_ModelRuntime(EmptyPlanDesk(continue_loop=True)))
    plan1 = asyncio.run(
        lead1.create_iteration_plan(_request(), 0, [], [])
    )
    assert lead1.fallback_count == 1
    assert plan1.subagent_tasks
    assert "today" in captured[-1]

    # Empty plan with continue_loop=False is accepted as a stop signal.
    lead2 = LeadAgent(runtime=_ModelRuntime(EmptyPlanDesk(continue_loop=False)))
    plan2 = asyncio.run(
        lead2.create_iteration_plan(_request(), 1, [IterationSynthesis(summary="s")], [])
    )
    assert lead2.fallback_count == 0
    assert plan2.subagent_tasks == []

    # Synthesizer payload includes today, and fallback names empty evidence accurately.
    synth_lead = LeadAgent(runtime=_ModelRuntime(_FailedDesk()))
    synth = asyncio.run(
        synth_lead.synthesize_iteration(
            ResearchRequest(query="q", max_iterations=3), 0, [], []
        )
    )
    assert synth.continue_loop is False
    assert synth.stop_reason == "No evidence collected"


from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from shandu.contracts import (
    Claim,
    ResearchBrief,
    EvidenceRecord,
    FinalReportDraft,
    IterationPlan,
    IterationSynthesis,
    ResearchRequest,
    SubagentTask,
)
from shandu.engine import ShanduEngine
from shandu.orchestration.lead_orchestrator import LeadOrchestrator
from shandu.services.findings import build_findings
from shandu.services.report import ReportService
from shandu.services.run_store import RunNotFoundError, RunStore


class _Lead:
    fallback_count = 0

    def __init__(self, fail_synthesis_at: int | None = None) -> None:
        self.fail_synthesis_at = fail_synthesis_at
        self.briefs_written = 0
        self.briefs_seen: list[ResearchBrief | None] = []
        self.planned: list[int] = []
        self.report_request: ResearchRequest | None = None
        self.report_summaries: list[str] = []
        self.report_evidence_ids: list[str] = []

    async def create_brief(self, request):
        self.briefs_written += 1
        return ResearchBrief(scope=request.query, sub_questions=["sq one", "sq two"])

    async def create_iteration_plan(
        self, request, iteration, prior_summaries, memory_context, brief=None
    ):
        del request, prior_summaries, memory_context
        self.briefs_seen.append(brief)
        self.planned.append(iteration)
        return IterationPlan(
            iteration_index=iteration,
            subagent_tasks=[
                SubagentTask(
                    task_id=f"t{iteration}",
                    focus=f"focus {iteration}",
                    search_queries=[f"query {iteration}"],
                )
            ],
        )

    async def synthesize_iteration(
        self, request, iteration, iteration_evidence, prior_summaries, brief=None, task_memos=None
    ):
        del request, iteration_evidence, prior_summaries
        self.briefs_seen.append(brief)
        if iteration == self.fail_synthesis_at:
            raise RuntimeError("synthesis boom")
        return IterationSynthesis(summary=f"summary {iteration}")

    async def build_final_report(
        self, request, iteration_summaries, evidence_payload, citations_payload, brief=None
    ):
        del citations_payload
        self.briefs_seen.append(brief)
        self.report_request = request
        self.report_summaries = [item.summary for item in iteration_summaries]
        self.report_evidence_ids = [item["evidence_id"] for item in evidence_payload]
        return FinalReportDraft(
            title="T", executive_summary="E", markdown="# T\n\nBody [1]."
        )


class _Subagent:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix

    async def execute_task(
        self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None
    ):
        del run_scope, request, progress_callback, extracted_urls
        return [
            EvidenceRecord(
                evidence_id=f"{self.prefix}-{task.task_id}",
                task_id=task.task_id,
                query=task.focus,
                requested_url=f"https://example.com/{self.prefix}/{task.task_id}",
                title="Title",
                snippet="s",
                extracted_text="x",
            )
        ]


class _NoSearch:
    async def execute_task(self, *args, **kwargs):
        raise AssertionError("report rewrite must not search")


class _Citations:
    async def build_citations(self, query, evidence):
        del query, evidence
        return []


def _orchestrator(store: RunStore, lead, subagent) -> LeadOrchestrator:
    return LeadOrchestrator(
        lead_agent=lead,
        search_subagent=subagent,
        citation_agent=_Citations(),
        run_store=store,
        report_service=ReportService(),
    )


def _crashed_run(store: RunStore) -> str:
    """A two-iteration run that dies in the second synthesis."""
    seen: dict[str, str] = {}

    def on_event(event) -> None:
        if event.stage == "bootstrap":
            seen["run_id"] = event.metrics["run_id"]

    request = ResearchRequest(
        query="q", max_iterations=2, parallelism=1, depth_policy="fixed"
    )
    orchestrator = _orchestrator(store, _Lead(fail_synthesis_at=1), _Subagent("old"))
    with pytest.raises(RuntimeError, match="synthesis boom"):
        asyncio.run(orchestrator.run(request, progress_callback=on_event))
    return seen["run_id"]


def test_resume_continues_after_last_completed_iteration(tmp_path) -> None:
    store = RunStore(tmp_path)
    run_id = _crashed_run(store)
    lead = _Lead()

    result = asyncio.run(_orchestrator(store, lead, _Subagent("new")).resume(run_id))

    assert lead.planned == [1]
    assert lead.report_summaries == ["summary 0", "summary 1"]
    assert lead.report_evidence_ids == ["old-t0", "new-t1"]
    assert result.run_id == run_id
    assert store.load(run_id).status["status"] == "completed"
    assert store.report_path(run_id).read_text(encoding="utf-8").startswith("# T")


def test_brief_reaches_every_lead_call_and_survives_resume(tmp_path) -> None:
    store = RunStore(tmp_path)
    run_id = _crashed_run(store)
    lead = _Lead()

    result = asyncio.run(_orchestrator(store, lead, _Subagent("new")).resume(run_id))

    assert lead.briefs_written == 0
    assert [brief.sub_questions for brief in lead.briefs_seen] == [["sq one", "sq two"]] * 3
    assert result.brief is not None
    assert result.brief.sub_questions == ["sq one", "sq two"]


def test_rewrite_report_uses_stored_evidence_without_searching(tmp_path) -> None:
    store = RunStore(tmp_path)
    run_id = _crashed_run(store)
    lead = _Lead()

    asyncio.run(
        _orchestrator(store, lead, _NoSearch()).rewrite_report(
            run_id, {"detail_level": "concise"}
        )
    )

    assert lead.planned == []
    assert lead.report_evidence_ids == ["old-t0", "old-t1"]
    assert lead.report_request is not None
    assert lead.report_request.detail_level == "concise"
    assert store.report_path(run_id).is_file()


def test_load_result_carries_the_findings_of_the_stored_evidence(tmp_path) -> None:
    store = RunStore(tmp_path)
    store.create("a", ResearchRequest(query="q"), None)
    record = EvidenceRecord(
        evidence_id="e1",
        task_id="t",
        query="q",
        requested_url="https://example.com/a",
        title="T",
        snippet="s",
        extracted_text="The outage began at 04:09 UTC on July 19.",
        claims=[
            Claim(
                statement="The outage began at 04:09 UTC.",
                quote="The outage began at 04:09 UTC on July 19.",
            )
        ],
    )
    store.append_evidence("a", 0, [record])

    result = store.load_result("a")

    assert [finding.statement for finding in result.findings] == [
        "The outage began at 04:09 UTC."
    ]
    assert result.findings == build_findings([record])


def test_list_runs_newest_first_and_rejects_path_ids(tmp_path) -> None:
    store = RunStore(tmp_path)
    store.create("a", ResearchRequest(query="first"), None)
    store.create("b", ResearchRequest(query="second"), None)
    store.save_report("b", "# Second", [], {"citation_count": 3, "usd_spent": 0.5})

    runs = store.list_runs()

    assert [run.run_id for run in runs] == ["b", "a"]
    assert runs[0].citation_count == 3
    assert runs[0].report_path == tmp_path / "b" / "report.md"
    assert runs[1].report_path is None
    with pytest.raises(RunNotFoundError):
        store.report_path("../a")


def test_engine_inspect_reads_run_store(tmp_path) -> None:
    store = RunStore(tmp_path)
    store.create("r1", ResearchRequest(query="stored question"), {"model": "m"})
    store.save_report("r1", "# R", [], {"iterations": 2})
    store.set_status("r1", "completed")
    engine = ShanduEngine(
        runtime=SimpleNamespace(inspect_run=lambda run_id: {"exists": False}),
        orchestrator=SimpleNamespace(),
        ai_search_service=SimpleNamespace(),
        run_store=store,
    )

    payload = engine.inspect_run("r1")

    assert payload["status"] == "completed"
    assert payload["input"]["query"] == "stored question"
    assert payload["output_json"] == {"run_stats": {"iterations": 2}}
    assert engine.inspect_run("missing") == {"exists": False}


class _PricedLead(_Lead):
    last_llm_usage = {"cost_usd": 0.5}


def test_cost_budget_stops_research_before_the_next_iteration(tmp_path) -> None:
    lead = _PricedLead()
    request = ResearchRequest(
        query="q", max_iterations=3, parallelism=1, depth_policy="fixed", max_cost_usd=1.0
    )

    result = asyncio.run(_orchestrator(RunStore(tmp_path), lead, _Subagent("new")).run(request))

    assert lead.planned == [0]
    assert result.run_stats["stopped_at_cost_budget"] is True
    assert result.report_markdown.startswith("# T")


def test_rewriting_an_interrupted_run_leaves_it_resumable(tmp_path) -> None:
    store = RunStore(tmp_path)
    run_id = _crashed_run(store)

    asyncio.run(_orchestrator(store, _Lead(), _NoSearch()).rewrite_report(run_id))
    assert store.load(run_id).status["status"] == "failed"

    lead = _Lead()
    asyncio.run(_orchestrator(store, lead, _Subagent("new")).resume(run_id))
    assert lead.planned == [1]


class _BrokenWriter(_Lead):
    async def build_final_report(self, *args, **kwargs):
        raise RuntimeError("writer down")


def test_failed_rewrite_keeps_a_completed_run_completed(tmp_path) -> None:
    store = RunStore(tmp_path)
    request = ResearchRequest(query="q", max_iterations=1, parallelism=1)
    result = asyncio.run(_orchestrator(store, _Lead(), _Subagent("a")).run(request))

    with pytest.raises(RuntimeError, match="writer down"):
        asyncio.run(
            _orchestrator(store, _BrokenWriter(), _NoSearch()).rewrite_report(result.run_id)
        )

    assert store.load(result.run_id).status["status"] == "completed"


def test_resume_discards_the_crashed_attempts_evidence_for_good(tmp_path) -> None:
    store = RunStore(tmp_path)
    run_id = _crashed_run(store)

    asyncio.run(_orchestrator(store, _Lead(), _Subagent("new")).resume(run_id))

    assert [record.evidence_id for _, record in store.load(run_id).evidence] == [
        "old-t0",
        "new-t1",
    ]


class _UnpricedLead(_Lead):
    last_llm_usage = {"total_tokens": 10}


def test_cost_budget_warns_when_the_model_reports_no_prices(tmp_path) -> None:
    events = []
    request = ResearchRequest(
        query="q", max_iterations=2, parallelism=1, depth_policy="fixed", max_cost_usd=0.01
    )

    asyncio.run(
        _orchestrator(RunStore(tmp_path), _UnpricedLead(), _Subagent("a")).run(
            request, progress_callback=events.append
        )
    )

    warnings = [event for event in events if "not enforced" in event.message]
    assert len(warnings) == 1


class _PricedCrashingLead(_PricedLead):
    def __init__(self) -> None:
        super().__init__(fail_synthesis_at=1)


def test_resume_counts_spend_from_the_interrupted_iteration(tmp_path) -> None:
    store = RunStore(tmp_path)
    seen: dict[str, str] = {}
    request = ResearchRequest(query="q", max_iterations=2, parallelism=1, depth_policy="fixed")

    def on_event(event) -> None:
        if event.stage == "bootstrap":
            seen["run_id"] = event.metrics["run_id"]

    with pytest.raises(RuntimeError):
        asyncio.run(
            _orchestrator(store, _PricedCrashingLead(), _Subagent("old")).run(
                request, progress_callback=on_event
            )
        )
    result = asyncio.run(
        _orchestrator(store, _PricedLead(), _Subagent("new")).resume(seen["run_id"])
    )

    # Brief, plan 0, synthesis 0, and plan 1 before the crash; plan 1,
    # synthesis 1, and the report after it: seven calls at $0.50.
    assert result.run_stats["usd_spent"] == 3.5


def test_run_store_recovers_from_truncated_utf8_and_non_dict_json(tmp_path) -> None:
    from shandu.contracts import RunEvent

    store = RunStore(tmp_path / "runs")
    store.create("run1", ResearchRequest(query="hello"), None)
    events_file = store.run_dir("run1") / "events.jsonl"
    events_file.write_bytes(
        b'{"stage":"bootstrap","message":"ok"}\n{"stage":"search","message":"\xe2\x80'
    )
    assert len(store.events("run1")) == 1
    store.append_event("run1", RunEvent(stage="complete", message="done"))
    assert [e["message"] for e in store.events("run1")] == ["ok", "done"]

    store.create("run2", ResearchRequest(query="corrupt"), None)
    (store.run_dir("run2") / "status.json").write_text("[]", encoding="utf-8")
    (store.root / ".hidden").mkdir()
    assert {r.run_id for r in store.list_runs()} == {"run1", "run2"}


class _StoppingLead(_Lead):
    """Plans one iteration and says the research ends there."""

    async def create_iteration_plan(self, request, iteration, *args, **kwargs):
        plan = await super().create_iteration_plan(request, iteration, *args, **kwargs)
        return plan.model_copy(update={"continue_loop": False})


def test_resume_after_the_loop_decided_to_stop_does_not_research_further(tmp_path) -> None:
    # Found by model checking the run lifecycle: the decision to end the loop
    # was held only in memory between save_iteration and mark_research_done,
    # so a run interrupted there resumed into an iteration it had ruled out.
    store = RunStore(tmp_path)
    seen: dict[str, str] = {}
    request = ResearchRequest(query="q", max_iterations=3, parallelism=1, depth_policy="fixed")

    async def on_event(event) -> None:
        if event.stage == "bootstrap":
            seen["run_id"] = event.metrics["run_id"]
        if event.message == "Iteration 1 synthesized":
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            _orchestrator(store, _StoppingLead(), _Subagent("old")).run(
                request, progress_callback=on_event
            )
        )
    lead = _Lead()

    result = asyncio.run(_orchestrator(store, lead, _NoSearch()).resume(seen["run_id"]))

    assert lead.planned == []
    assert lead.report_summaries == ["summary 0"]
    assert result.run_stats["iterations"] == 1
    assert store.load(seen["run_id"]).status["status"] == "completed"



class _NoModelCalls(_Lead):
    async def build_final_report(self, *args, **kwargs):
        raise AssertionError("resuming a completed run must not write a new report")


def test_resuming_a_completed_run_returns_it_without_model_calls(tmp_path) -> None:
    store = RunStore(tmp_path)
    request = ResearchRequest(query="q", max_iterations=1, parallelism=1)
    finished = asyncio.run(_orchestrator(store, _Lead(), _Subagent("a")).run(request))
    report = store.report_path(finished.run_id).read_text(encoding="utf-8")

    resumed = asyncio.run(
        _orchestrator(store, _NoModelCalls(), _NoSearch()).resume(finished.run_id)
    )

    assert resumed.run_id == finished.run_id
    assert resumed.report_markdown == report
    assert store.report_path(finished.run_id).read_text(encoding="utf-8") == report
    assert store.load(finished.run_id).status["status"] == "completed"

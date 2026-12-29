from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any, Literal
from uuid import uuid4

from pydantic_ai import RunUsage

from .agents.auditor import CitationAuditor
from .agents.evidence import Assignment, Gathered, Researcher, page_key
from .agents.lead import (
    LeadAgent,
    fallback_brief,
    fallback_plan,
    fallback_report,
    fallback_synthesis,
)
from .config import Role
from .contracts import (
    CitationVerdict,
    EvidenceRecord,
    IterationPlan,
    IterationSynthesis,
    ResearchBrief,
    ResearchRequest,
    ResearchRunResult,
    SubagentTask,
)
from .runtime.gather import gather_all
from .runtime.models import ModelCallError, ModelRuntime, ProviderRejectedError
from .runtime.run_log import ProgressCallback, RunLog
from .services.citations import build_citations
from .services.findings import build_findings, coverage_matrix
from .services.report import render_report
from .services.run_store import UNPRICED, CompletedIteration, RunStore, StoredRun

logger = logging.getLogger(__name__)


class NoEvidenceError(RuntimeError):
    """An iteration ended with nothing to write a report from."""


class FilteredOutError(NoEvidenceError):
    """The same, under a site or date filter: running again finds no more."""


@dataclass(slots=True)
class _State:
    """How far a run's research has come."""

    brief: ResearchBrief | None = None
    evidence: list[EvidenceRecord] = field(default_factory=list)
    summaries: list[IterationSynthesis] = field(default_factory=list)
    plans: list[IterationPlan] = field(default_factory=list)
    next_iteration: int = 0
    research_done: bool = False
    stopped_at_budget: bool = False

    @classmethod
    def from_stored(cls, stored: StoredRun, *, include_partial: bool) -> _State:
        """Evidence from an iteration that never reached synthesis is kept only
        with ``include_partial``: a resumed run plans that iteration again,
        while a report rewrite uses everything that was read."""
        completed = {item.index for item in stored.iterations}
        last = stored.iterations[-1] if stored.iterations else None
        return cls(
            brief=stored.brief,
            evidence=[
                record
                for iteration, record in stored.evidence
                if include_partial or iteration in completed
            ],
            summaries=[item.synthesis for item in stored.iterations],
            plans=[item.plan for item in stored.iterations],
            next_iteration=last.index + 1 if last else 0,
            research_done=bool(stored.status.get("research_done"))
            or (last is not None and last.ends_research),
            stopped_at_budget=bool(stored.status.get("stopped_at_budget")),
        )


class Orchestrator:
    """Drives a run: brief, research iterations, report, and citation audit."""

    def __init__(
        self,
        lead: LeadAgent,
        researchers: dict[Literal["pipeline", "agentic"], Researcher],
        auditor: CitationAuditor,
        store: RunStore,
        runtime: ModelRuntime,
    ) -> None:
        self._lead = lead
        self._researchers = researchers
        self._auditor = auditor
        self._store = store
        self._runtime = runtime

    async def run(
        self, request: ResearchRequest, on_event: ProgressCallback | None = None
    ) -> ResearchRunResult:
        self._runtime.check(_roles(request, research=True))
        run_id = uuid4().hex
        self._store.create(run_id, request, asdict(self._runtime.settings))
        return await self._execute(
            RunLog(run_id, self._store, on_event), request, _State(), "Initializing run"
        )

    async def resume(
        self, run_id: str, on_event: ProgressCallback | None = None
    ) -> ResearchRunResult:
        stored = self._store.load(run_id)
        log = RunLog(run_id, self._store, on_event, stored.usage, _research_fallbacks(stored))
        if stored.status.get("status") == "completed" and self._store.report_path(run_id).is_file():
            # Nothing is left to continue; `rewrite_report` writes it again.
            result = self._store.load_result(run_id)
            await log.emit("complete", "Run already completed", result.run_stats, run_id=run_id)
            return result
        state = _State.from_stored(stored, include_partial=False)
        at_report = state.research_done or state.next_iteration >= stored.request.max_iterations
        self._runtime.check(_roles(stored.request, research=not at_report))
        # The interrupted iteration runs again from its plan, so the pages it
        # read before the interruption must not survive into later loads.
        self._store.drop_evidence_from(run_id, state.next_iteration)
        return await self._execute(
            log,
            stored.request,
            state,
            "Resuming run at report stage"
            if at_report
            else f"Resuming run at iteration {state.next_iteration + 1}",
        )

    async def rewrite_report(
        self,
        run_id: str,
        overrides: dict[str, Any] | None = None,
        on_event: ProgressCallback | None = None,
    ) -> ResearchRunResult:
        """Write the report again from stored evidence, with request fields
        such as ``detail_level`` or ``audit`` overridden."""
        unknown = set(overrides or {}) - set(ResearchRequest.model_fields)
        if unknown:
            raise ValueError(f"Unknown rewrite_report override(s): {', '.join(sorted(unknown))}")
        stored = self._store.load(run_id)
        request = ResearchRequest.model_validate(
            {**stored.request.model_dump(), **(overrides or {})}
        )
        state = _State.from_stored(stored, include_partial=True)
        if not state.evidence:
            raise NoEvidenceError("This run stored no evidence to write a report from.")
        self._runtime.check(_roles(request, research=False))
        state.research_done = True
        return await self._execute(
            RunLog(run_id, self._store, on_event, stored.usage, _research_fallbacks(stored)),
            request,
            state,
            "Rewriting report from stored evidence",
            rewrite=True,
        )

    async def _execute(
        self,
        log: RunLog,
        request: ResearchRequest,
        state: _State,
        start_message: str,
        *,
        rewrite: bool = False,
    ) -> ResearchRunResult:
        """Research as far as the state allows, then write and audit the report.

        A rewrite leaves the run's status and research progress as stored:
        rewriting an interrupted run must not stop it from being resumed, and
        a failed rewrite must not mark a finished run failed.
        """
        started = time.perf_counter()
        try:
            if not rewrite:
                self._store.set_status(log.run_id, "running")
            await log.emit(
                "bootstrap",
                start_message,
                {"run_id": log.run_id},
                sub_questions=state.brief.sub_questions if state.brief else [],
                labels=state.brief.labels if state.brief else [],
                coverage=_coverage_payload(state.summaries[-1]) if state.summaries else [],
            )
            if not state.research_done:
                await self._research(log, request, state)
                self._store.mark_research_done(
                    log.run_id, stopped_at_budget=state.stopped_at_budget
                )
            result = await self._write_up(log, request, state, started)
            if not rewrite:
                self._store.set_status(log.run_id, "completed")
        except BaseException as exc:
            # Calls made since the last event were billed too.
            self._store.save_spend(log.run_id, log.usage, log.fallback_reasons)
            if not rewrite:
                status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
                self._store.set_status(log.run_id, status, f"{type(exc).__name__}: {exc}"[:300])
            raise
        await log.emit("complete", "Run completed", result.run_stats, run_id=log.run_id)
        return result

    async def _research(self, log: RunLog, request: ResearchRequest, state: _State) -> None:
        if state.brief is None:
            try:
                state.brief = await self._lead.brief(request, log.usage)
            except ModelCallError as exc:
                await log.fell_back("brief", "Lead brief writer fell back to the raw query", exc)
                state.brief = fallback_brief(request)
            self._store.save_brief(log.run_id, state.brief)
            questions = state.brief.sub_questions
            await log.emit(
                "plan",
                "Research brief ready",
                {"sub_questions": len(questions)},
                sub_questions=questions,
                labels=state.brief.labels,
            )

        # Spend is metered in decimals, and a float budget of 0.1 is above 0.10.
        budget = None if request.max_cost_usd is None else Decimal(str(request.max_cost_usd))
        warning = ""
        for iteration in range(state.next_iteration, request.max_iterations):
            if budget is not None and log.usage.requests:
                previous, warning = warning, _budget_warning(log.usage)
                if warning not in ("", previous):
                    await log.scoped(iteration).emit("error", warning)
                if log.usage.cost is not None and log.usage.cost >= budget and state.evidence:
                    state.stopped_at_budget = True
                    await log.scoped(iteration).emit(
                        "synthesize",
                        "Cost budget reached; writing the report",
                        {"max_cost_usd": request.max_cost_usd},
                    )
                    return
            if not await self._iterate(log.scoped(iteration), request, state, state.brief):
                return

    async def _iterate(
        self, log: RunLog, request: ResearchRequest, state: _State, brief: ResearchBrief
    ) -> bool:
        """Plan, research, and judge one iteration; tell whether another should follow."""
        assert log.iteration is not None
        iteration = log.iteration
        plan = await self._plan(log, request, state, brief)
        await log.emit(
            "plan", f"Iteration {iteration + 1} plan ready", {"tasks": len(plan.subagent_tasks)}
        )
        if not plan.subagent_tasks:
            return False

        failures: list[str] = []
        gathered = await self._run_tasks(
            log, request, state, brief, plan.subagent_tasks, failures
        )
        evidence = [record for task in gathered if task for record in task.evidence]
        state.evidence += evidence
        state.plans.append(plan)
        await log.emit(
            "search",
            f"Iteration {iteration + 1} subagents completed",
            {
                "tasks": len(plan.subagent_tasks),
                "evidence": len(evidence),
                "task_errors": gathered.count(None),
            },
        )
        if not state.evidence:
            filtered = request.include_domains or request.exclude_domains or request.since
            if filtered and not failures:
                raise FilteredOutError("Nothing was found within the site and date filters.")
            # The iteration is not saved, so a resume runs it again.
            raise NoEvidenceError(
                "No search result or page could be gathered. Check the search backend and the network."
            )

        memos = [
            {"task_id": task.task_id, "focus": task.focus, "memo": result.memo}
            for task, result in zip(plan.subagent_tasks, gathered)
            if result and result.memo
        ]
        try:
            synthesis = await self._lead.synthesize(
                request, iteration, brief, evidence, memos, state.summaries, log.usage
            )
        except ModelCallError as exc:
            await log.fell_back(
                "synthesis", "Lead synthesizer fell back to deterministic synthesis", exc
            )
            synthesis = fallback_synthesis(evidence)
        synthesis.coverage_matrix = coverage_matrix(brief, state.evidence)
        gaps = {item.index for item in synthesis.coverage_matrix if item.strength != "strong"}
        synthesis.open_sub_questions = sorted(gaps | set(synthesis.open_sub_questions))

        # Planned tasks always run; continue_loop=False ends the loop after them.
        goes_on = plan.continue_loop and bool(evidence)
        if request.depth_policy == "adaptive":
            previous = state.summaries[-1] if state.summaries else None
            goes_on = goes_on and _worth_another_iteration(synthesis, previous)
        else:
            goes_on = goes_on and synthesis.continue_loop
        state.summaries.append(synthesis)
        self._store.save_iteration(
            log.run_id,
            CompletedIteration(iteration, plan, synthesis, ends_research=not goes_on),
        )
        await log.emit(
            "synthesize",
            f"Iteration {iteration + 1} synthesized",
            {"continue_loop": synthesis.continue_loop, "depth_policy": request.depth_policy},
            stop_reason=synthesis.stop_reason or "",
            coverage=_coverage_payload(synthesis),
        )
        return goes_on

    async def _plan(
        self, log: RunLog, request: ResearchRequest, state: _State, brief: ResearchBrief
    ) -> IterationPlan:
        assert log.iteration is not None
        tasks = [task for plan in state.plans for task in plan.subagent_tasks]
        queries = dict.fromkeys(query for task in tasks for query in task.search_queries)
        try:
            plan = await self._lead.plan(
                request,
                log.iteration,
                brief,
                state.summaries,
                [task.focus for task in tasks],
                list(queries),
                log.usage,
            )
        except ModelCallError as exc:
            await log.fell_back("plan", "Lead planner fell back to deterministic plan", exc)
            return fallback_plan(request, log.iteration)
        if not plan.subagent_tasks and not state.evidence:
            # A planner that sees no need to search has nothing to cite yet.
            return fallback_plan(request, log.iteration)
        return plan

    async def _run_tasks(
        self,
        log: RunLog,
        request: ResearchRequest,
        state: _State,
        brief: ResearchBrief,
        tasks: list[SubagentTask],
        failures: list[str],
    ) -> list[Gathered | None]:
        """What each task gathered, or None for a task that failed."""
        assert log.iteration is not None
        iteration = log.iteration
        # A failed fetch leaves snippet-only evidence; its URL stays eligible
        # for another attempt.
        claimed = {
            page_key(url)
            for record in state.evidence
            if not record.fetch_error
            for url in (record.requested_url, record.final_url)
            if url
        }
        researcher = self._researchers[request.researcher]
        finished = 0

        async def run_task(index: int, task: SubagentTask) -> Gathered | None:
            nonlocal finished
            position = {"task_index": index, "task_total": len(tasks)}
            task_log = log.scoped(iteration, task.task_id)
            await task_log.emit(
                "search", "started", position, focus=task.focus, serves=task.sub_questions
            )
            try:
                gathered = await researcher.gather(
                    Assignment(task, request, brief, task_log, claimed, failures)
                )
                self._store.append_evidence(log.run_id, iteration, gathered.evidence)
            except ProviderRejectedError:
                raise
            except Exception as exc:
                logger.warning("Task %s failed", task.task_id, exc_info=True)
                failures.append(str(exc))
                await task_log.emit("error", "failed", error=str(exc))
                return None
            finished += 1
            await task_log.emit(
                "search",
                "completed",
                {**position, "tasks_completed": finished, "evidence": len(gathered.evidence)},
            )
            return gathered

        return await gather_all(run_task(index, task) for index, task in enumerate(tasks, start=1))

    async def _write_up(
        self, log: RunLog, request: ResearchRequest, state: _State, started: float
    ) -> ResearchRunResult:
        ledger = build_citations(state.evidence)
        await log.emit("cite", "Reference list ready", {"citations": len(ledger)})
        try:
            markdown = await self._lead.report(
                request, state.brief, state.summaries, state.evidence, ledger, log.usage
            )
        except ModelCallError as exc:
            await log.fell_back("report", "Lead reporter fell back to deterministic report", exc)
            markdown = fallback_report(request, state.summaries, state.evidence, ledger)
        report = render_report(markdown, ledger)
        await log.emit("report", "Report written", {"report_words": len(report.markdown.split())})

        verdicts: list[CitationVerdict] = []
        if request.audit and report.citations:
            markdown, verdicts = await self._auditor.audit(
                report.markdown, report.citations, state.evidence, log
            )
            if verdicts:
                # Rendering again drops references that lost their last marker
                # and renumbers the rest. With no marker left, it would list
                # every source as uncited reading, so it gets none.
                survivors = any(verdict.verdict != "unsupported" for verdict in verdicts)
                report = render_report(markdown, report.citations if survivors else [])
            await log.emit(
                "report", "Citation audit completed", {"citation_audit": _audit_counts(verdicts)}
            )

        findings = build_findings(state.evidence)
        stats = {
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "iterations": len(state.summaries),
            "evidence_count": len(state.evidence),
            "candidate_citation_count": len(ledger),
            "citation_count": len(report.citations),
            "findings": len(findings),
            "source_class_counts": Counter(
                record.source_class or "unclassified" for record in state.evidence
            ),
            "dated_evidence_fraction": round(
                sum(bool(record.published_at) for record in state.evidence)
                / max(1, len(state.evidence)),
                3,
            ),
            **log.spend(),
            "llm_tokens": log.usage.total_tokens,
            "agent_fallbacks": len(log.fallback_reasons),
        }
        if log.fallback_reasons:
            stats["fallback_reasons"] = log.fallback_reasons
        if state.stopped_at_budget:
            stats["stopped_at_cost_budget"] = True
        if verdicts:
            stats["citation_audit"] = _audit_counts(verdicts)
        if state.summaries:
            strengths: Counter[str] = Counter(item.strength for item in state.summaries[-1].coverage_matrix)
            stats["sub_question_coverage"] = {
                level: strengths[level] for level in ("strong", "moderate", "weak", "none")
            }
        self._store.save_report(log.run_id, report.markdown, report.citations, stats, verdicts)
        return ResearchRunResult(
            run_id=log.run_id,
            request=request,
            brief=state.brief,
            report_markdown=report.markdown,
            citations=report.citations,
            evidence=state.evidence,
            findings=findings,
            citation_audit=verdicts,
            iteration_summaries=state.summaries,
            run_stats=stats,
        )


def _budget_warning(usage: RunUsage) -> str:
    """What the budget cannot see, when models report no prices."""
    if usage.cost is None:
        return "Cost budget not enforced: no model call so far reports a price"
    if usage.details.get(UNPRICED):
        return "Cost budget counts only part of the spend: some model calls report no price"
    return ""


def _roles(request: ResearchRequest, *, research: bool) -> list[Role]:
    """The roles a run still calls: the writing ones, after the research ones if any is left."""
    roles: list[Role] = ["planner", "researcher", "extractor", "synthesizer"] if research else []
    roles.append("writer")
    if request.audit:
        roles.append("auditor")
    return roles


def _research_fallbacks(stored: StoredRun) -> list[str]:
    """The run's fallbacks without its last report's, which a new report replaces."""
    return [
        reason
        for reason in stored.fallback_reasons
        if not reason.startswith(("report:", "citation_audit:"))
    ]


def _coverage_payload(synthesis: IterationSynthesis) -> list[dict[str, Any]]:
    return [item.model_dump() for item in synthesis.coverage_matrix]


def _worth_another_iteration(
    synthesis: IterationSynthesis, previous: IterationSynthesis | None
) -> bool:
    """The brief's checklist decides, not the synthesizer's opinion.

    The loop goes on while any sub-question lacks two independent credible
    sources or sources conflict, but only while an iteration still moves the
    checklist. Claims without a sub-question tag and pages that yield no
    claims leave it where it was.
    """
    if previous is not None and not any(
        now.findings > then.findings or now.credible_sources > then.credible_sources
        for then, now in zip(previous.coverage_matrix, synthesis.coverage_matrix)
    ):
        return False
    conflicts = synthesis.coverage.contradiction_count if synthesis.coverage else 0
    return bool(synthesis.open_sub_questions) or conflicts > 0


def _audit_counts(verdicts: list[CitationVerdict]) -> dict[str, int]:
    counts: Counter[str] = Counter(verdict.verdict for verdict in verdicts)
    return {kind: counts[kind] for kind in ("supported", "partial", "unsupported", "unchecked")}

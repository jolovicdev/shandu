from __future__ import annotations

import asyncio
import contextvars
import json
import logging
from collections.abc import Sequence
from datetime import date
from typing import Any, TypeVar

from blackgeorge import Job, Worker
from pydantic import BaseModel, Field

from ..contracts import (
    CoverageAssessment,
    FinalReportDraft,
    IterationPlan,
    IterationSynthesis,
    ReportSection,
    ResearchBrief,
    ResearchRequest,
    SubagentTask,
)
from ..interfaces import RuntimeExecutionLike
from ..prompts import (
    brief_instructions,
    brief_job,
    clarifier_instructions,
    clarifier_job,
    planner_instructions,
    planner_job,
    reporter_expected_output,
    reporter_instructions,
    reporter_job,
    synthesizer_instructions,
    synthesizer_job,
)
from ..runtime.calls import (
    ProviderRejectedError,
    report_failure_reason,
    structured_call,
    writer_call,
)
from ..runtime.costing import add_usage, collect_llm_usage
from ..runtime.roles import role_model

logger = logging.getLogger(__name__)

# Reporter evidence budget in characters (~30k tokens), leaving room for
# instructions, prior summaries, and output inside typical context windows.
_REPORTER_EVIDENCE_BUDGET = 120_000
_SYNTHESIS_EVIDENCE_BUDGET = 80_000
_UNSET: Any = object()
_T = TypeVar("_T")


def _context_value(var: contextvars.ContextVar[Any], initial: _T, last: _T) -> _T:
    value = var.get()
    if value is not _UNSET:
        return value
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return last
    return initial
# Floor for one record's extracted text. A record gets an equal share of the
# budget when that is larger, so a small corpus reaches the reporter whole.
_MIN_EVIDENCE_TEXT_CHARS = 2200
# Report length follows the evidence. Reports that read well carry 100 to 215
# words per cited source; reports padded past their evidence ran 660 to 1,050.
# 300 per source leaves the first untouched and stops the second.
_WORDS_PER_SOURCE = 300
# A report with one citable source or none still states its answer and limits.
_MIN_REPORT_WORDS = 400
# A detail level other than "auto" also caps the length.
_LENGTH_CEILINGS = {"concise": 1200, "standard": 2200, "high": 3600}
_REPORTER_ATTEMPTS = 3
_MAX_SUB_QUESTIONS = 8
_MAX_CLARIFYING_QUESTIONS = 3


# The schemas a model fills carry no defaults: some providers fill only the
# fields a schema marks required, and a default would turn every omission into
# a plausible value (no search queries, a 0.5 score) that nothing downstream
# can tell from a real answer.
class _BriefPayload(BaseModel):
    scope: str
    sub_questions: list[str]
    time_window: str | None
    region: str | None
    source_types: list[str]
    deliverable: str


class _PlannedTask(BaseModel):
    task_id: str
    focus: str
    search_queries: list[str]
    expected_output: str
    sub_questions: list[int]
    scholarly: bool


class _PlanPayload(BaseModel):
    goals: list[str]
    subagent_tasks: list[_PlannedTask]
    continue_loop: bool
    stop_reason: str | None


class _ClarifierPayload(BaseModel):
    questions: list[str]


class _SynthesisPayload(BaseModel):
    summary: str
    key_findings: list[str]
    open_questions: list[str]
    continue_loop: bool
    stop_reason: str | None
    coverage_score: float = Field(ge=0.0, le=1.0)
    open_question_severity: float = Field(ge=0.0, le=1.0)
    contradiction_count: int = Field(ge=0)
    recency_score: float = Field(ge=0.0, le=1.0)
    coverage_should_continue: bool
    open_sub_questions: list[int]


def _brief_payload(brief: ResearchBrief | None) -> dict[str, Any] | None:
    return brief.model_dump(mode="json") if brief is not None else None


def _record_size(record: dict[str, Any]) -> int:
    return len(json.dumps(record, ensure_ascii=False, default=str))


class LeadAgent:
    def __init__(
        self, runtime: RuntimeExecutionLike, writer_model: str | None = None
    ) -> None:
        self._runtime = runtime
        self._writer_model = writer_model
        tag = id(self)
        self._fallback_count_last = 0
        self._last_fallback_reason_last: str | None = None
        self._last_llm_usage_last: dict[str, Any] | None = None
        self._last_call_count_last = 0
        self._fallback_count_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
            f"lead_fallback_count_{tag}", default=_UNSET
        )
        self._last_fallback_reason_var: contextvars.ContextVar[Any] = (
            contextvars.ContextVar(f"lead_last_fallback_reason_{tag}", default=_UNSET)
        )
        self._last_llm_usage_var: contextvars.ContextVar[Any] = (
            contextvars.ContextVar(f"lead_last_llm_usage_{tag}", default=_UNSET)
        )
        # Writing calls made by the last build_final_report, including calls
        # that reported no usage, which last_llm_usage cannot count.
        self._last_call_count_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
            f"lead_last_call_count_{tag}", default=_UNSET
        )

    @property
    def fallback_count(self) -> int:
        return _context_value(self._fallback_count_var, 0, self._fallback_count_last)

    @fallback_count.setter
    def fallback_count(self, value: int) -> None:
        self._fallback_count_last = value
        self._fallback_count_var.set(value)

    @property
    def last_fallback_reason(self) -> str | None:
        return _context_value(
            self._last_fallback_reason_var, None, self._last_fallback_reason_last
        )

    @last_fallback_reason.setter
    def last_fallback_reason(self, value: str | None) -> None:
        self._last_fallback_reason_last = value
        self._last_fallback_reason_var.set(value)

    @property
    def last_llm_usage(self) -> dict[str, Any] | None:
        return _context_value(
            self._last_llm_usage_var, None, self._last_llm_usage_last
        )

    @last_llm_usage.setter
    def last_llm_usage(self, value: dict[str, Any] | None) -> None:
        self._last_llm_usage_last = value
        self._last_llm_usage_var.set(value)

    @property
    def last_call_count(self) -> int:
        return _context_value(self._last_call_count_var, 0, self._last_call_count_last)

    @last_call_count.setter
    def last_call_count(self, value: int) -> None:
        self._last_call_count_last = value
        self._last_call_count_var.set(value)

    async def create_brief(self, request: ResearchRequest) -> ResearchBrief:
        payload = {
            "query": request.query,
            "clarifications": request.clarifications,
            "since": request.since.isoformat() if request.since else None,
            "include_domains": request.include_domains,
            "exclude_domains": request.exclude_domains,
            "today": date.today().isoformat(),
        }
        worker = Worker(
            name="LeadBriefWriter",
            model=role_model(self._runtime.settings, "planner"),
            instructions=brief_instructions(),
        )
        job = Job(input=brief_job(payload), response_schema=_BriefPayload)
        self.last_llm_usage = None
        try:
            report = await structured_call(self._runtime, worker, job)
            self.last_llm_usage = collect_llm_usage(report)
            if report.status == "completed" and isinstance(
                report.data, (_BriefPayload, ResearchBrief)
            ):
                sub_questions = [
                    question.strip()
                    for question in report.data.sub_questions
                    if question.strip()
                ][:_MAX_SUB_QUESTIONS]
                if sub_questions:
                    return ResearchBrief(
                        scope=report.data.scope,
                        sub_questions=sub_questions,
                        time_window=report.data.time_window,
                        region=report.data.region,
                        source_types=list(report.data.source_types),
                        deliverable=report.data.deliverable,
                    )
                reason = "brief writer returned no sub-questions"
            else:
                reason = report_failure_reason(report, "brief writer")
            logger.warning("Lead brief call did not complete: %s", reason)
        except ProviderRejectedError:
            raise
        except Exception:
            reason = "brief writer raised before completing"
            logger.warning("Lead brief call failed", exc_info=True)

        self.fallback_count += 1
        self.last_fallback_reason = reason
        return ResearchBrief(scope=request.query, sub_questions=[request.query])

    async def clarifying_questions(self, query: str) -> list[str]:
        worker = Worker(
            name="LeadClarifier",
            model=role_model(self._runtime.settings, "planner"),
            instructions=clarifier_instructions(),
        )
        job = Job(input=clarifier_job(query), response_schema=_ClarifierPayload)
        try:
            report = await structured_call(self._runtime, worker, job)
        except ProviderRejectedError:
            raise
        except Exception:
            logger.warning("Clarifier call failed", exc_info=True)
            return []
        if report.status != "completed" or not isinstance(report.data, _ClarifierPayload):
            logger.warning(
                "Clarifier call did not complete: %s", report_failure_reason(report, "clarifier")
            )
            return []
        questions = [item.strip() for item in report.data.questions if item.strip()]
        return questions[:_MAX_CLARIFYING_QUESTIONS]

    async def create_iteration_plan(
        self,
        request: ResearchRequest,
        iteration: int,
        prior_summaries: list[IterationSynthesis],
        memory_context: list[tuple[str, Any]],
        brief: ResearchBrief | None = None,
    ) -> IterationPlan:
        payload = {
            "query": request.query,
            "brief": _brief_payload(brief),
            "iteration": iteration + 1,
            "max_iterations": request.max_iterations,
            "parallelism": request.parallelism,
            "detail_level": request.detail_level,
            "prior_summaries": [summary.model_dump(mode="json") for summary in prior_summaries],
            "memory_context": memory_context,
            "today": date.today().isoformat(),
        }
        worker = Worker(
            name="LeadPlanner",
            model=role_model(self._runtime.settings, "planner"),
            instructions=planner_instructions(),
        )
        job = Job(
            input=planner_job(payload),
            response_schema=_PlanPayload,
        )
        self.last_llm_usage = None
        try:
            report = await structured_call(self._runtime, worker, job)
            self.last_llm_usage = collect_llm_usage(report)
            if report.status == "completed" and isinstance(report.data, _PlanPayload):
                tasks = self._normalize_tasks(
                    report.data.subagent_tasks,
                    request=request,
                    iteration=iteration,
                    sub_question_count=len(brief.sub_questions) if brief else 0,
                )
                # An empty plan is the planner's stop signal only when it also
                # asked to stop; empty tasks with continue_loop=True or tasks
                # that all lack a focus are a malformed plan.
                if tasks or (not report.data.subagent_tasks and not report.data.continue_loop):
                    return IterationPlan(
                        iteration_index=iteration,
                        goals=report.data.goals,
                        subagent_tasks=tasks,
                        continue_loop=report.data.continue_loop,
                        stop_reason=report.data.stop_reason,
                    )
                reason = "planner returned no usable tasks"
            else:
                reason = report_failure_reason(report, "planner")
            logger.warning("Lead planner call did not complete: %s", reason)
        except ProviderRejectedError:
            raise
        except Exception:
            reason = "planner raised before completing"
            logger.warning("Lead planner call failed", exc_info=True)

        self.fallback_count += 1
        self.last_fallback_reason = reason

        return IterationPlan(
            iteration_index=iteration,
            goals=[request.query],
            subagent_tasks=self._fallback_tasks(request, iteration),
            continue_loop=True,
            stop_reason=None,
        )

    async def synthesize_iteration(
        self,
        request: ResearchRequest,
        iteration: int,
        iteration_evidence: list[dict[str, Any]],
        prior_summaries: list[IterationSynthesis],
        brief: ResearchBrief | None = None,
        task_memos: list[dict[str, str]] | None = None,
    ) -> IterationSynthesis:
        compacted_evidence = self._compact_evidence(
            iteration_evidence, [], budget=_SYNTHESIS_EVIDENCE_BUDGET
        )
        payload = {
            "query": request.query,
            "brief": _brief_payload(brief),
            "task_memos": task_memos or [],
            "iteration": iteration + 1,
            "max_iterations": request.max_iterations,
            "detail_level": request.detail_level,
            "iteration_evidence": compacted_evidence,
            "prior_summaries": [summary.model_dump(mode="json") for summary in prior_summaries],
            "today": date.today().isoformat(),
        }
        worker = Worker(
            name="LeadSynthesizer",
            model=role_model(self._runtime.settings, "synthesizer"),
            instructions=synthesizer_instructions(),
        )
        job = Job(
            input=synthesizer_job(payload),
            response_schema=_SynthesisPayload,
        )
        self.last_llm_usage = None
        try:
            report = await structured_call(self._runtime, worker, job)
            self.last_llm_usage = collect_llm_usage(report)
            if report.status == "completed" and isinstance(report.data, _SynthesisPayload):
                return IterationSynthesis(
                    summary=report.data.summary,
                    key_findings=report.data.key_findings,
                    open_questions=report.data.open_questions,
                    continue_loop=report.data.continue_loop,
                    stop_reason=report.data.stop_reason,
                    coverage=CoverageAssessment(
                        coverage_score=report.data.coverage_score,
                        open_question_severity=report.data.open_question_severity,
                        contradiction_count=report.data.contradiction_count,
                        recency_score=report.data.recency_score,
                        should_continue=report.data.coverage_should_continue,
                    ),
                    open_sub_questions=sorted(
                        {
                            index
                            for index in report.data.open_sub_questions
                            if brief is not None and 1 <= index <= len(brief.sub_questions)
                        }
                    ),
                )
            reason = report_failure_reason(report, "synthesizer")
            logger.warning("Lead synthesizer call did not complete: %s", reason)
        except ProviderRejectedError:
            raise
        except Exception:
            reason = "synthesizer raised before completing"
            logger.warning("Lead synthesizer call failed", exc_info=True)

        self.fallback_count += 1
        self.last_fallback_reason = reason

        fallback_summary = "No structured synthesis available; using deterministic fallback."
        continue_loop = iteration + 1 < request.max_iterations and bool(iteration_evidence)
        stop_reason = (
            None
            if continue_loop
            else ("No evidence collected" if not iteration_evidence else "Iteration budget reached")
        )
        return IterationSynthesis(
            summary=fallback_summary,
            key_findings=[entry.get("snippet", "") for entry in iteration_evidence[:5]],
            open_questions=[],
            continue_loop=continue_loop,
            stop_reason=stop_reason,
        )

    async def build_final_report(
        self,
        request: ResearchRequest,
        iteration_summaries: list[IterationSynthesis],
        evidence_payload: list[dict[str, Any]],
        citations_payload: list[dict[str, Any]],
        brief: ResearchBrief | None = None,
    ) -> FinalReportDraft:
        self.last_llm_usage = None
        self.last_call_count = 0
        evidence = self._compact_evidence(evidence_payload, citations_payload)
        payload = {
            "query": request.query,
            "brief": _brief_payload(brief),
            "detail_level": request.detail_level,
            "iterations": [summary.model_dump(mode="json") for summary in iteration_summaries],
            "evidence": evidence,
            "citations": self._compact_citations(citations_payload),
            "today": date.today().isoformat(),
        }
        sources = len({record["citation_id"] for record in evidence} - {None})
        max_words = self._word_limit(request.detail_level, sources)
        markdown, reason = await self._markdown_call(
            "LeadReporter", "reporter", reporter_instructions(), reporter_job(payload, max_words)
        )
        if markdown is not None:
            return self._draft_from_markdown(markdown, request.query)
        logger.warning("Lead reporter call did not complete: %s", reason)

        self.fallback_count += 1
        self.last_fallback_reason = reason

        findings = [
            item
            for summary in iteration_summaries
            for item in summary.key_findings
            if isinstance(item, str) and item.strip()
        ]
        sections = [
            ReportSection(
                heading="Key Findings",
                content="\n".join(f"- {item}" for item in findings[:24])
                or "\n".join(
                    f"- {summary.summary}" for summary in iteration_summaries if summary.summary
                )
                or "No detailed findings were captured.",
            ),
            ReportSection(
                heading="Detailed Analysis",
                content="\n".join(
                    (
                        f"{idx + 1}. {entry.get('title', 'Untitled')} "
                        f"({entry.get('requested_url') or entry.get('final_url') or entry.get('url', '')})\n"
                        f"{entry.get('extracted_text', '')[:900]}"
                    )
                    for idx, entry in enumerate(evidence_payload[:16])
                )
                or "No evidence records available.",
            ),
        ]
        return FinalReportDraft(
            title=request.query.strip()[:120],
            executive_summary="Model markdown generation failed; this deterministic report uses collected evidence and synthesized findings.",
            sections=sections,
        )

    async def _markdown_call(
        self, name: str, label: str, instructions: str, job_input: str
    ) -> tuple[str | None, str]:
        """Run a writing call and return its markdown, or None and the reason.

        A reasoning model sometimes drafts the whole text inside its reasoning
        channel and completes with empty content, and a provider filter can
        replace the text with a refusal sentence, so both cases are retried.
        """
        worker = Worker(
            name=name,
            model=self._writer_model or role_model(self._runtime.settings, "writer"),
            instructions=instructions,
        )
        reason = f"{label} returned empty content"
        try:
            for _ in range(_REPORTER_ATTEMPTS):
                job = Job(input=job_input, expected_output=reporter_expected_output())
                self.last_call_count += 1
                try:
                    report = await writer_call(self._runtime, worker, job)
                except TimeoutError:
                    logger.warning("%s call timed out", name)
                    reason = f"{label} timed out"
                    continue
                self.last_llm_usage = add_usage(
                    self.last_llm_usage, collect_llm_usage(report)
                )
                if report.status != "completed":
                    return None, report_failure_reason(report, label)
                content = getattr(report, "content", None)
                if not isinstance(content, str) or not content.strip():
                    reason = f"{label} returned empty content"
                    continue
                if self._is_report(content):
                    return content.strip(), ""
                reason = f"{label} returned no report: {' '.join(content.split())[:160]}"
        except ProviderRejectedError:
            raise
        except Exception:
            logger.warning("%s call failed", name, exc_info=True)
            return None, f"{label} raised before completing"
        return None, reason

    @staticmethod
    def _is_report(markdown: str) -> bool:
        # A provider's output filter can swap a finished report for one
        # refusal sentence and still report the call as completed. A report,
        # even one saying the sources answered nothing, opens with a heading.
        lines = [line.strip() for line in markdown.splitlines() if line.strip()]
        return any(line.startswith("#") for line in lines[:5])

    @classmethod
    def _draft_from_markdown(cls, markdown: str, query: str) -> FinalReportDraft:
        return FinalReportDraft(
            title=cls._extract_title(markdown, query),
            executive_summary=cls._extract_summary(markdown),
            sections=[],
            markdown=markdown,
        )

    @staticmethod
    def _citation_ids(citations_payload: list[dict[str, Any]]) -> dict[str, int]:
        citation_by_evidence: dict[str, int] = {}
        for candidate in citations_payload:
            try:
                citation_id = int(candidate.get("citation_id", 0))
            except (TypeError, ValueError):
                continue
            if citation_id <= 0:
                continue
            for evidence_id in candidate.get("evidence_ids") or []:
                if evidence_id:
                    citation_by_evidence.setdefault(str(evidence_id), citation_id)
        return citation_by_evidence

    @staticmethod
    def _compact_evidence(
        evidence_payload: list[dict[str, Any]],
        citations_payload: list[dict[str, Any]],
        budget: int = _REPORTER_EVIDENCE_BUDGET,
    ) -> list[dict[str, Any]]:
        citation_by_evidence = LeadAgent._citation_ids(citations_payload)
        compact: list[dict[str, Any]] = []
        scores: list[float] = []
        for entry in evidence_payload:
            raw_conf = entry.get("confidence")
            try:
                confidence = float(raw_conf) if raw_conf is not None else 0.5
            except (TypeError, ValueError):
                confidence = 0.5
            raw_cred = entry.get("credibility_score")
            try:
                credibility = float(raw_cred) if raw_cred is not None else 0.5
            except (TypeError, ValueError):
                credibility = 0.5
            scores.append(credibility * confidence)
            compact.append(
                {
                    "task_id": str(entry.get("task_id", "")),
                    "citation_id": citation_by_evidence.get(
                        str(entry.get("evidence_id", ""))
                    ),
                    "query": str(entry.get("query", "")),
                    "url": str(entry.get("requested_url", entry.get("url", ""))),
                    "domain": str(entry.get("domain", "") or ""),
                    "title": str(entry.get("title", "")),
                    "snippet": str(entry.get("snippet", "")),
                    "extracted_text": str(entry.get("extracted_text", "")),
                    "confidence": confidence,
                    "published_at": entry.get("published_at"),
                    "source_class": entry.get("source_class"),
                    "credibility_score": entry.get("credibility_score"),
                    "quality_flags": entry.get("quality_flags") or [],
                }
            )
        # The share is what the budget leaves after every record's own fields.
        overheads = [
            _record_size({**record, "extracted_text": ""}) for record in compact
        ]
        text_chars = max(
            _MIN_EVIDENCE_TEXT_CHARS,
            (budget - sum(overheads)) // max(1, len(compact)),
        )
        compact = [
            LeadAgent._fit_record(record, overhead + text_chars)
            for record, overhead in zip(compact, overheads)
        ]
        return LeadAgent._apply_evidence_budget(compact, scores, budget=budget)

    @staticmethod
    def _fit_record(record: dict[str, Any], room: int) -> dict[str, Any]:
        # JSON escaping makes a record serialize longer than its text, and every
        # cut character removes at least one serialized character, so cutting
        # the overflow brings the record within room. The text is clipped to
        # room first so a long page is not measured whole.
        text = record["extracted_text"][:room]
        overflow = _record_size({**record, "extracted_text": text}) - room
        if overflow > 0:
            text = text[: max(0, len(text) - overflow)]
        return {**record, "extracted_text": text}

    @staticmethod
    def _apply_evidence_budget(
        compact: list[dict[str, Any]],
        scores: list[float],
        budget: int = _REPORTER_EVIDENCE_BUDGET,
    ) -> list[dict[str, Any]]:
        # Cited records claim the budget first, then the rest by score.
        order = sorted(
            range(len(compact)),
            key=lambda index: (compact[index].get("citation_id") is None, -scores[index]),
        )
        kept: dict[int, dict[str, Any]] = {}
        used = 0
        for index in order:
            record = LeadAgent._fit_record(compact[index], budget - used)
            size = _record_size(record)
            if used + size <= budget:
                kept[index] = record
                used += size
        return [kept[index] for index in sorted(kept)]

    @staticmethod
    def _compact_citations(citations_payload: list[dict[str, Any]]) -> list[dict[str, Any]]:
        compact: list[dict[str, Any]] = []
        for entry in citations_payload:
            citation_id = entry.get("citation_id", 0)
            try:
                normalized_id = int(citation_id)
            except (TypeError, ValueError):
                normalized_id = 0
            compact.append(
                {
                    "citation_id": normalized_id,
                    "url": str(entry.get("url", "")),
                    "title": str(entry.get("title", "")),
                    "publisher": str(entry.get("publisher", "")),
                    "accessed_at": str(entry.get("accessed_at", "")),
                }
            )
        return compact

    @staticmethod
    def _normalize_tasks(
        tasks: Sequence[_PlannedTask | SubagentTask],
        request: ResearchRequest,
        iteration: int,
        sub_question_count: int = 0,
    ) -> list[SubagentTask]:
        target = max(1, min(request.parallelism, 8))
        normalized: list[SubagentTask] = []
        seen_ids: set[str] = set()

        for idx, task in enumerate(tasks, start=1):
            focus = task.focus.strip()
            if not focus:
                continue
            candidate_id = task.task_id.strip() or f"iter_{iteration + 1}_task_{idx}"
            suffix = len(normalized) + 1
            while candidate_id in seen_ids:
                candidate_id = f"iter_{iteration + 1}_task_{suffix}"
                suffix += 1
            seen_ids.add(candidate_id)
            queries = [query.strip() for query in task.search_queries if query.strip()]
            if not queries:
                queries = [focus]
            normalized.append(
                SubagentTask(
                    task_id=candidate_id,
                    focus=focus,
                    search_queries=queries,
                    expected_output=task.expected_output.strip()
                    or "High quality evidence with primary-source links",
                    sub_questions=sorted(
                        {
                            index
                            for index in task.sub_questions
                            if 1 <= index <= sub_question_count
                        }
                    ),
                    scholarly=task.scholarly,
                )
            )

        return normalized[:target]

    @staticmethod
    def _fallback_tasks(request: ResearchRequest, iteration: int) -> list[SubagentTask]:
        facets = [
            "overview",
            "current status",
            "primary sources",
            "expert commentary",
            "risks",
            "contrarian views",
            "regional angle",
            "implementation details",
        ]
        target = max(1, min(request.parallelism, 8))
        tasks: list[SubagentTask] = []
        for index in range(target):
            facet = facets[index % len(facets)]
            focus = request.query if index == 0 else f"{request.query} - {facet}"
            queries = [request.query] if index == 0 else [f"{request.query} {facet}", request.query]
            tasks.append(
                SubagentTask(
                    task_id=f"iter_{iteration + 1}_task_{index + 1}",
                    focus=focus,
                    search_queries=queries,
                    expected_output="High quality evidence with primary-source links",
                )
            )
        return tasks

    @staticmethod
    def _word_limit(detail_level: str, sources: int) -> int:
        limit = max(_MIN_REPORT_WORDS, _WORDS_PER_SOURCE * sources)
        return min(limit, _LENGTH_CEILINGS.get(detail_level, limit))

    @staticmethod
    def _extract_title(markdown: str, fallback_query: str) -> str:
        for line in markdown.splitlines():
            stripped = line.strip()
            if stripped.startswith("# ") and stripped[2:].strip():
                return stripped[2:].strip()[:180]
        return fallback_query.strip()[:180] or "Research Report"

    @staticmethod
    def _extract_summary(markdown: str) -> str:
        lines = [line.strip() for line in markdown.splitlines()]
        capture = False
        summary_lines: list[str] = []
        for line in lines:
            if line.lower().startswith("## executive summary"):
                capture = True
                continue
            if capture and line.startswith("## "):
                break
            if capture and line:
                summary_lines.append(line)
            if len(" ".join(summary_lines).split()) >= 120:
                break
        if summary_lines:
            return " ".join(summary_lines)
        for line in lines:
            if line and not line.startswith("#"):
                return line[:480]
        return "Summary unavailable."

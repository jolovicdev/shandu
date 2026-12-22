from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from datetime import date
from typing import Annotated, Any

from pydantic import BaseModel, Field, StringConstraints
from pydantic_ai import Agent, ModelRetry, RunUsage

from ..contracts import (
    CitationEntry,
    CoverageAssessment,
    EvidenceRecord,
    IterationPlan,
    IterationSynthesis,
    ResearchBrief,
    ResearchRequest,
    SubagentTask,
)
from ..prompts import (
    BRIEF_INSTRUCTIONS,
    CLARIFIER_INSTRUCTIONS,
    PLANNER_INSTRUCTIONS,
    REPORTER_INSTRUCTIONS,
    SYNTHESIZER_INSTRUCTIONS,
    brief_job,
    clarifier_job,
    planner_job,
    reporter_job,
    synthesizer_job,
)
from ..runtime.models import WRITER_SECONDS, ModelCallError, ModelRuntime

logger = logging.getLogger(__name__)

# Evidence budgets in characters (the report's is about 30k tokens), leaving
# room for instructions, prior summaries, and output in typical context windows.
_REPORT_EVIDENCE_CHARS = 120_000
_SYNTHESIS_EVIDENCE_CHARS = 80_000
# Floor for one record's extracted text. A record gets an equal share of the
# budget when that is larger, so a small corpus reaches the writer whole.
_MIN_EVIDENCE_TEXT_CHARS = 2200
# Report length follows the evidence. Reports that read well carry 100 to 215
# words per cited source; reports padded past their evidence ran 660 to 1,050.
# 300 per source leaves the first untouched and stops the second.
_WORDS_PER_SOURCE = 300
# A report with one citable source or none still states its answer and limits.
_MIN_REPORT_WORDS = 400
# A detail level other than "auto" also caps the length.
_LENGTH_CEILINGS = {"concise": 1200, "standard": 2200, "high": 3600}
_REPORT_ATTEMPTS = 2
_MAX_SUB_QUESTIONS = 8
_MAX_CLARIFYING_QUESTIONS = 3
_EXPECTED_OUTPUT = "High quality evidence with primary-source links"
_FALLBACK_FACETS = (
    "current status",
    "primary sources",
    "expert commentary",
    "risks",
    "contrarian views",
    "regional angle",
    "implementation details",
)
# Writers sometimes wrap the whole report in one code fence, even after a line
# of preamble.
_WHOLE_FENCE = re.compile(
    r"(?:(?![#`])[^\n]*\n)*?\s*```(?:markdown|md)?[ \t]*\n(.*)\n```\s*", re.DOTALL
)

_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


# The schemas a model fills carry no defaults: some providers fill only the
# fields a schema marks required, and a default would turn every omission into
# a plausible value (no search queries, a 0.5 score) that nothing downstream
# can tell from a real answer.
class _SubQuestion(BaseModel):
    question: _Text
    label: _Text


class _Brief(BaseModel):
    scope: str
    sub_questions: list[_SubQuestion] = Field(min_length=1)
    time_window: str | None
    region: str | None
    source_types: list[str]
    deliverable: str


class _PlannedTask(BaseModel):
    task_id: str
    focus: _Text
    search_queries: list[str]
    expected_output: str
    sub_questions: list[int]
    scholarly: bool


class _Plan(BaseModel):
    goals: list[str]
    subagent_tasks: list[_PlannedTask]
    continue_loop: bool
    stop_reason: str | None


class _Clarification(BaseModel):
    questions: list[str]


class _Synthesis(BaseModel):
    summary: str
    key_findings: list[str]
    open_questions: list[str]
    continue_loop: bool
    stop_reason: str | None
    coverage_score: float = Field(ge=0.0, le=1.0)
    open_question_severity: float = Field(ge=0.0, le=1.0)
    contradiction_count: int = Field(ge=0)
    recency_score: float = Field(ge=0.0, le=1.0)
    open_sub_questions: list[int]


_brief_writer = Agent(name="brief_writer", output_type=_Brief, instructions=BRIEF_INSTRUCTIONS)
_clarifier = Agent(
    name="clarifier", output_type=_Clarification, instructions=CLARIFIER_INSTRUCTIONS
)
_planner = Agent(name="planner", output_type=_Plan, instructions=PLANNER_INSTRUCTIONS)
_synthesizer = Agent(
    name="synthesizer", output_type=_Synthesis, instructions=SYNTHESIZER_INSTRUCTIONS
)
_reporter = Agent(name="reporter", instructions=REPORTER_INSTRUCTIONS)


@_planner.output_validator
def _plans_or_stops(plan: _Plan) -> _Plan:
    if not plan.subagent_tasks and plan.continue_loop:
        raise ModelRetry("Return at least one task, or set continue_loop to false to stop.")
    return plan


@_reporter.output_validator
def _report_body(text: str) -> str:
    """The report from its first heading on.

    A provider's output filter can swap a finished report for one refusal
    sentence and still complete the call. A report, even one saying the
    sources answered nothing, opens with a heading.
    """
    if fenced := _WHOLE_FENCE.fullmatch(text):
        text = fenced[1]
    lines = text.strip().splitlines()
    opening = next((index for index, line in enumerate(lines[:8]) if line.startswith("#")), None)
    if opening is None:
        raise ModelRetry("Return the whole report in markdown, starting with its # title.")
    return "\n".join(lines[opening:])


class LeadAgent:
    """Frames the question, plans and judges each iteration, and writes the report.

    Every method raises ModelCallError when its model call fails; the
    ``fallback_*`` functions below stand in for the answer.
    """

    def __init__(self, runtime: ModelRuntime) -> None:
        self._runtime = runtime

    async def brief(self, request: ResearchRequest, usage: RunUsage) -> ResearchBrief:
        payload = {
            "query": request.query,
            "clarifications": request.clarifications,
            "since": request.since.isoformat() if request.since else None,
            "include_domains": request.include_domains,
            "exclude_domains": request.exclude_domains,
            "today": date.today().isoformat(),
        }
        brief = await self._runtime.call(
            _brief_writer, brief_job(payload), role="planner", usage=usage
        )
        sub_questions = brief.sub_questions[:_MAX_SUB_QUESTIONS]
        return ResearchBrief(
            **brief.model_dump(exclude={"sub_questions"}),
            sub_questions=[item.question for item in sub_questions],
            labels=[item.label for item in sub_questions],
        )

    async def clarifying_questions(self, query: str, usage: RunUsage) -> list[str]:
        clarification = await self._runtime.call(
            _clarifier, clarifier_job(query), role="planner", usage=usage
        )
        questions = [question.strip() for question in clarification.questions if question.strip()]
        return questions[:_MAX_CLARIFYING_QUESTIONS]

    async def plan(
        self,
        request: ResearchRequest,
        iteration: int,
        brief: ResearchBrief,
        summaries: list[IterationSynthesis],
        focuses: list[str],
        queries: list[str],
        usage: RunUsage,
    ) -> IterationPlan:
        payload = {
            "query": request.query,
            "brief": brief.model_dump(exclude={"labels"}),
            "iteration": iteration + 1,
            "max_iterations": request.max_iterations,
            "parallelism": request.parallelism,
            "detail_level": request.detail_level,
            "prior_summaries": [summary.model_dump(mode="json") for summary in summaries],
            "prior_task_focuses": focuses,
            "queries_run": queries,
            "today": date.today().isoformat(),
        }
        plan = await self._runtime.call(_planner, planner_job(payload), role="planner", usage=usage)
        return IterationPlan(
            iteration_index=iteration,
            goals=plan.goals,
            subagent_tasks=_unique_tasks(plan.subagent_tasks, iteration, len(brief.sub_questions))[
                : request.parallelism
            ],
            continue_loop=plan.continue_loop,
            stop_reason=plan.stop_reason,
        )

    async def synthesize(
        self,
        request: ResearchRequest,
        iteration: int,
        brief: ResearchBrief,
        evidence: list[EvidenceRecord],
        memos: list[dict[str, str]],
        summaries: list[IterationSynthesis],
        usage: RunUsage,
    ) -> IterationSynthesis:
        payload = {
            "query": request.query,
            "brief": brief.model_dump(exclude={"labels"}),
            "task_memos": memos,
            "iteration": iteration + 1,
            "max_iterations": request.max_iterations,
            "detail_level": request.detail_level,
            "iteration_evidence": compact_evidence(evidence, [], _SYNTHESIS_EVIDENCE_CHARS),
            "prior_summaries": [summary.model_dump(mode="json") for summary in summaries],
            "today": date.today().isoformat(),
        }
        synthesis = await self._runtime.call(
            _synthesizer, synthesizer_job(payload), role="synthesizer", usage=usage
        )
        return IterationSynthesis(
            summary=synthesis.summary,
            key_findings=synthesis.key_findings,
            open_questions=synthesis.open_questions,
            continue_loop=synthesis.continue_loop,
            stop_reason=synthesis.stop_reason,
            coverage=CoverageAssessment(
                coverage_score=synthesis.coverage_score,
                open_question_severity=synthesis.open_question_severity,
                contradiction_count=synthesis.contradiction_count,
                recency_score=synthesis.recency_score,
            ),
            open_sub_questions=_existing(synthesis.open_sub_questions, len(brief.sub_questions)),
        )

    async def report(
        self,
        request: ResearchRequest,
        brief: ResearchBrief | None,
        summaries: list[IterationSynthesis],
        evidence: list[EvidenceRecord],
        citations: list[CitationEntry],
        usage: RunUsage,
    ) -> str:
        """The report in markdown, citing by the ledger's numbers."""
        records = compact_evidence(evidence, citations, _REPORT_EVIDENCE_CHARS)
        payload = {
            "query": request.query,
            "brief": brief.model_dump(exclude={"labels"}) if brief else None,
            "detail_level": request.detail_level,
            "iterations": [summary.model_dump(mode="json") for summary in summaries],
            "evidence": records,
            "citations": [entry.model_dump(exclude={"evidence_ids"}) for entry in citations],
            "today": date.today().isoformat(),
        }
        sources = len({record["citation_id"] for record in records} - {None})
        prompt = reporter_job(payload, word_limit(request.detail_level, sources))
        # The research is paid for by now, so a failed call gets a second one.
        for attempt in range(1, _REPORT_ATTEMPTS + 1):
            try:
                return await self._runtime.call(
                    _reporter, prompt, role="writer", usage=usage, seconds=WRITER_SECONDS
                )
            except ModelCallError as exc:
                logger.warning("Report attempt %d failed: %s", attempt, exc)
                failure = exc
        raise failure


def fallback_brief(request: ResearchRequest) -> ResearchBrief:
    return ResearchBrief(scope=request.query, sub_questions=[request.query])


def fallback_plan(request: ResearchRequest, iteration: int) -> IterationPlan:
    """The query itself, then one task per facet up to the run's parallelism."""
    lanes = [
        (request.query, [request.query]),
        *(
            (f"{request.query} - {facet}", [f"{request.query} {facet}", request.query])
            for facet in _FALLBACK_FACETS
        ),
    ]
    return IterationPlan(
        iteration_index=iteration,
        goals=[request.query],
        subagent_tasks=[
            SubagentTask(
                task_id=f"iter_{iteration + 1}_task_{number}",
                focus=focus,
                search_queries=queries,
                expected_output=_EXPECTED_OUTPUT,
            )
            for number, (focus, queries) in enumerate(lanes[: request.parallelism], start=1)
        ],
    )


def fallback_synthesis(evidence: list[EvidenceRecord]) -> IterationSynthesis:
    return IterationSynthesis(
        summary="No synthesis is available for this iteration; its strongest snippets follow.",
        key_findings=[record.snippet for record in evidence[:5]],
    )


def fallback_report(
    request: ResearchRequest,
    summaries: list[IterationSynthesis],
    evidence: list[EvidenceRecord],
    citations: list[CitationEntry],
) -> str:
    """The findings and evidence as gathered, for when no model wrote them up."""
    findings = [finding for summary in summaries for finding in summary.key_findings]
    numbers = _citation_numbers(citations)
    cited = [record for record in evidence if record.evidence_id in numbers]
    lines = [
        f"# {request.query.strip()}",
        "",
        "The writing model failed, so this report lists the findings and evidence as gathered.",
        "",
    ]
    if findings:
        lines += ["## Key findings", ""]
        lines += [f"- {' '.join(finding.split())}" for finding in findings[:24]]
        lines.append("")
    lines.append("## Evidence")
    for record in cited[:16]:
        lines += [
            "",
            f"### {record.title}",
            "",
            f"{record.extracted_text[:900].strip()} [{numbers[record.evidence_id]}]",
        ]
    return "\n".join(lines)


def word_limit(detail_level: str, sources: int) -> int:
    limit = max(_MIN_REPORT_WORDS, _WORDS_PER_SOURCE * sources)
    return min(limit, _LENGTH_CEILINGS.get(detail_level, limit))


def compact_evidence(
    evidence: list[EvidenceRecord], citations: list[CitationEntry], budget: int
) -> list[dict[str, Any]]:
    """The records a prompt carries, within ``budget`` characters of JSON.

    Cited records claim the budget first, then the rest by credibility and
    relevance; the kept ones stay in reading order.
    """
    numbers = _citation_numbers(citations)
    records = [
        {
            "task_id": record.task_id,
            "citation_id": numbers.get(record.evidence_id),
            "query": record.query,
            "url": record.requested_url,
            "domain": record.domain,
            "title": record.title,
            "snippet": record.snippet,
            "extracted_text": record.extracted_text,
            "confidence": record.confidence,
            "published_at": record.published_at,
            "source_class": record.source_class,
            "credibility_score": record.credibility_score,
            "quality_flags": record.quality_flags,
        }
        for record in evidence
    ]
    # The text share is what the budget leaves after every record's own fields.
    overheads = [_json_size({**record, "extracted_text": ""}) for record in records]
    share = max(
        _MIN_EVIDENCE_TEXT_CHARS, (budget - sum(overheads)) // max(1, len(records))
    )

    def priority(index: int) -> tuple[bool, float]:
        credibility = evidence[index].credibility_score
        score = (0.5 if credibility is None else credibility) * evidence[index].confidence
        return records[index]["citation_id"] is None, -score

    kept: dict[int, dict[str, Any]] = {}
    left = budget
    for index in sorted(range(len(records)), key=priority):
        fitted = _fit_record(records[index], min(overheads[index] + share, left))
        size = _json_size(fitted)
        if size <= left:
            kept[index] = fitted
            left -= size
    return [kept[index] for index in sorted(kept)]


def _fit_record(record: dict[str, Any], room: int) -> dict[str, Any]:
    # JSON escaping makes a record serialize longer than its text, and every
    # cut character removes at least one serialized character, so cutting the
    # overflow brings the record within room. The text is clipped to room
    # first so a long page is not measured whole.
    text = record["extracted_text"][: max(0, room)]
    overflow = _json_size({**record, "extracted_text": text}) - room
    if overflow > 0:
        text = text[: max(0, len(text) - overflow)]
    return {**record, "extracted_text": text}


def _json_size(record: dict[str, Any]) -> int:
    return len(json.dumps(record, ensure_ascii=False))


def _citation_numbers(citations: list[CitationEntry]) -> dict[str, int]:
    return {
        evidence_id: entry.citation_id for entry in citations for evidence_id in entry.evidence_ids
    }


def _existing(indices: Iterable[int], count: int) -> list[int]:
    """The 1-based sub-question indices that the brief holds."""
    return sorted({index for index in indices if 1 <= index <= count})


def _unique_tasks(
    planned: list[_PlannedTask], iteration: int, sub_question_count: int
) -> list[SubagentTask]:
    tasks: list[SubagentTask] = []
    ids: set[str] = set()
    for task in planned:
        task_id = task.task_id.strip()
        number = len(tasks) + 1
        while not task_id or task_id in ids:
            task_id = f"iter_{iteration + 1}_task_{number}"
            number += 1
        ids.add(task_id)
        tasks.append(
            SubagentTask(
                task_id=task_id,
                focus=task.focus,
                search_queries=[query.strip() for query in task.search_queries if query.strip()]
                or [task.focus],
                expected_output=task.expected_output.strip() or _EXPECTED_OUTPUT,
                sub_questions=_existing(task.sub_questions, sub_question_count),
                scholarly=task.scholarly,
            )
        )
    return tasks

from __future__ import annotations

import asyncio
import json

import pytest
from fakes import PLAN, REPORT, TASK, ScriptedRuntime
from pydantic_ai import RunUsage
from pydantic_ai.exceptions import ModelHTTPError

from shandu.agents.agentic import AgenticResearcher  # noqa: F401  (registers its agent)
from shandu.agents.auditor import _auditor
from shandu.agents.evidence import _extractor
from shandu.agents.lead import (
    _REPORT_EVIDENCE_CHARS,
    LeadAgent,
    _brief_writer,
    _clarifier,
    _planner,
    _synthesizer,
    compact_evidence,
    fallback_plan,
    fallback_report,
    word_limit,
)
from shandu.agents.pipeline import _selector
from shandu.contracts import (
    CitationEntry,
    EvidenceRecord,
    IterationSynthesis,
    ResearchBrief,
    ResearchRequest,
)
from shandu.runtime.models import ModelCallError

OUTAGE = ModelHTTPError(500, "m", {"message": "upstream down"})


def plan(runtime, **request):
    request = ResearchRequest(**{"query": "q", **request})
    brief = ResearchBrief(scope="scope", sub_questions=["What is it?"])
    return asyncio.run(LeadAgent(runtime).plan(request, 0, brief, [], [], [], RunUsage()))


def write_report(runtime, evidence=(), citations=()):
    return asyncio.run(
        LeadAgent(runtime).report(
            ResearchRequest(query="q"), None, [], list(evidence), list(citations), RunUsage()
        )
    )


def record(index: int, **fields) -> EvidenceRecord:
    defaults = {
        "evidence_id": f"e{index}",
        "task_id": "t",
        "query": "q",
        "requested_url": f"https://x.example/{index}",
        "title": f"Title {index}",
        "snippet": "s",
        "extracted_text": "body",
    }
    return EvidenceRecord(**{**defaults, **fields})


def citation(number: int, *evidence_ids: str) -> CitationEntry:
    return CitationEntry(
        citation_id=number,
        evidence_ids=list(evidence_ids),
        url=f"https://x.example/{number}",
        title="Title",
        publisher="x.example",
        accessed_at="2026-01-01",
    )


@pytest.mark.parametrize(
    "agent",
    [_brief_writer, _clarifier, _planner, _synthesizer, _extractor, _selector, _auditor],
    ids=lambda agent: agent.name,
)
def test_schemas_a_model_fills_require_every_field(agent) -> None:
    document = agent.output_type.model_json_schema()

    for model in [document, *document.get("$defs", {}).values()]:
        assert set(model.get("required", [])) == set(model.get("properties", {}))


def test_planned_tasks_get_unique_ids_queries_and_real_sub_questions() -> None:
    tasks = [
        {**TASK, "task_id": "dup", "focus": "first", "search_queries": [" "]},
        {**TASK, "task_id": "dup", "focus": "second", "sub_questions": [3, 0, 1, 1]},
        {**TASK, "task_id": " ", "focus": "third", "expected_output": " "},
    ]

    first, second, third = plan(
        ScriptedRuntime(planner={**PLAN, "subagent_tasks": tasks})
    ).subagent_tasks

    assert len({first.task_id, second.task_id, third.task_id}) == 3
    assert first.task_id == "dup"
    assert first.search_queries == ["first"]
    assert second.sub_questions == [1]
    assert third.expected_output


@pytest.mark.parametrize(("planned", "kept"), [(1, 1), (5, 2)])
def test_a_plan_is_cut_to_the_parallelism_and_never_padded(planned, kept) -> None:
    tasks = [{**TASK, "task_id": f"t{index}"} for index in range(planned)]
    runtime = ScriptedRuntime(planner={**PLAN, "subagent_tasks": tasks})

    assert len(plan(runtime, parallelism=2).subagent_tasks) == kept


@pytest.mark.parametrize(
    "unusable",
    [
        {**PLAN, "subagent_tasks": []},
        {**PLAN, "subagent_tasks": [{**TASK, "focus": "  "}]},
    ],
    ids=["no tasks yet goes on", "blank focus"],
)
def test_the_planner_is_asked_again_for_a_usable_plan(unusable) -> None:
    runtime = ScriptedRuntime(planner=[unusable, PLAN])

    assert [task.focus for task in plan(runtime).subagent_tasks] == ["focus"]
    assert runtime.requests == ["planner", "planner"]
    assert runtime.payloads("planner")[0]["today"]


def test_a_fallback_plan_covers_the_parallelism_with_the_query_first() -> None:
    tasks = fallback_plan(ResearchRequest(query="physics", parallelism=3), 1).subagent_tasks

    assert tasks[0].focus == "physics"
    assert len({task.task_id for task in tasks}) == 3
    assert all(task.search_queries for task in tasks)


def test_clarifying_questions_drop_blanks_and_stop_at_three() -> None:
    runtime = ScriptedRuntime(clarifier={"questions": [" a? ", "", "b?", "c?", "d?"]})

    questions = asyncio.run(LeadAgent(runtime).clarifying_questions("q", RunUsage()))

    assert questions == ["a?", "b?", "c?"]


@pytest.mark.parametrize(
    "reply",
    [
        "Sure, here is the report.\n\n" + REPORT,
        f"```markdown\n{REPORT}\n```",
        f"```\n{REPORT}\n```\n",
        f"Here is the report:\n\n```markdown\n{REPORT}\n```",
    ],
    ids=["preamble", "fenced", "bare fence", "preamble and fence"],
)
def test_the_report_is_unwrapped_from_preamble_and_fences(reply) -> None:
    assert write_report(ScriptedRuntime(reporter=reply)) == REPORT


@pytest.mark.parametrize(
    "report",
    [
        "# T\n\n```python\nx = 1\n```",
        "# T\n\nRun this:\n\n```\nmake\n```",
        "Note.\n\n# T\n\n```markdown\n## not a wrapper\n```",
    ],
)
def test_code_blocks_inside_the_report_stay(report) -> None:
    assert write_report(ScriptedRuntime(reporter=report)).endswith(report[report.index("# T") :])


@pytest.mark.parametrize(
    "not_a_report", ["The request was rejected because it was considered high risk", "  "]
)
def test_a_reply_without_a_heading_is_asked_for_again(not_a_report) -> None:
    runtime = ScriptedRuntime(reporter=[not_a_report, REPORT])

    assert write_report(runtime) == REPORT
    assert runtime.requests == ["reporter", "reporter"]


def test_a_failed_report_call_gets_a_second_one() -> None:
    runtime = ScriptedRuntime(reporter=[OUTAGE, REPORT])

    assert write_report(runtime) == REPORT


def test_the_report_call_that_never_returns_is_retried(monkeypatch) -> None:
    monkeypatch.setattr("shandu.agents.lead.WRITER_SECONDS", 0.05)

    class HangsOnce(ScriptedRuntime):
        async def _respond(self, messages, info):
            if not self.requests:
                self.requests.append("hung")
                await asyncio.sleep(60)
            return await super()._respond(messages, info)

    assert write_report(HangsOnce()) == REPORT


@pytest.mark.parametrize("reply", [OUTAGE, "no heading"])
def test_the_report_gives_up_after_two_attempts(reply) -> None:
    runtime = ScriptedRuntime(reporter=reply)

    with pytest.raises(ModelCallError):
        write_report(runtime)

    assert len(runtime.payloads("reporter")) == 2


def test_the_fallback_report_lists_findings_and_cited_evidence() -> None:
    report = fallback_report(
        ResearchRequest(query="the question"),
        [IterationSynthesis(summary="s", key_findings=["a\n finding"])],
        [record(1, extracted_text="cited text"), record(2, extracted_text="uncited text")],
        [citation(1, "e1")],
    )

    assert report.startswith("# the question\n")
    assert "- a finding" in report
    assert "cited text [1]" in report
    assert "uncited text" not in report


@pytest.mark.parametrize(
    ("detail_level", "sources", "limit"),
    [
        ("auto", 0, 400),
        ("auto", 2, 600),
        ("auto", 30, 9000),
        ("concise", 30, 1200),
        ("high", 2, 600),
    ],
)
def test_report_length_follows_the_cited_sources(detail_level, sources, limit) -> None:
    assert word_limit(detail_level, sources) == limit


def test_the_writer_is_told_a_length_that_counts_each_source_once() -> None:
    prompts = []

    class Recording(ScriptedRuntime):
        async def call(self, agent, prompt, **options):
            prompts.append(prompt)
            return await super().call(agent, prompt, **options)

    # Two records of each work share one citation.
    write_report(
        Recording(),
        [record(index) for index in range(4)],
        [citation(1, "e0", "e1"), citation(2, "e2", "e3")],
    )

    assert f"under {word_limit('auto', 2)} words" in prompts[0]


def test_evidence_carries_its_source_quality_and_citation_number() -> None:
    cited = record(
        1,
        domain="x.example",
        published_at="2026-01-01",
        source_class="journalism",
        credibility_score=0.72,
        quality_flags=["no_author"],
        confidence=0.0,
    )

    first, second = compact_evidence([cited, record(2)], [citation(7, "e1")], 10_000)

    assert first["citation_id"] == 7
    assert second["citation_id"] is None
    assert first["domain"] == "x.example"
    assert first["published_at"] == "2026-01-01"
    assert first["source_class"] == "journalism"
    assert first["credibility_score"] == 0.72
    assert first["quality_flags"] == ["no_author"]
    assert first["confidence"] == 0.0


@pytest.mark.parametrize(("records", "chars"), [(1, 100_000), (2, 50_000), (20, 4_000)])
def test_a_corpus_that_fits_the_budget_reaches_the_writer_whole(records, chars) -> None:
    text = 'a "quoted" line\n' * (chars // 16)
    evidence = [record(index, extracted_text=text) for index in range(records)]

    compact = compact_evidence(evidence, [], _REPORT_EVIDENCE_CHARS)

    assert [item["extracted_text"] for item in compact] == [text] * records


def test_a_large_corpus_keeps_cited_then_best_records_in_reading_order() -> None:
    evidence = [
        record(index, extracted_text="x" * 3000, confidence=1.0, credibility_score=index / 150)
        for index in range(150)
    ]

    compact = compact_evidence(evidence, [citation(1, "e0")], _REPORT_EVIDENCE_CHARS)

    kept = [int(item["url"].rsplit("/", 1)[1]) for item in compact]
    assert sum(len(json.dumps(item, ensure_ascii=False)) for item in compact) <= (
        _REPORT_EVIDENCE_CHARS
    )
    assert kept == sorted(kept)
    assert kept[0] == 0
    assert 1 < len(kept) < 150
    assert kept[1:] == list(range(150 - len(kept) + 1, 150))


def test_zero_confidence_ranks_last_for_the_budget() -> None:
    evidence = [
        record(index, extracted_text="x" * 3000, confidence=0.3 if index else 0.0)
        for index in range(100)
    ]

    compact = compact_evidence(evidence, [], 50_000)

    assert "https://x.example/0" not in [item["url"] for item in compact]

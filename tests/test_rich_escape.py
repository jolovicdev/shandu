"""Text from a person, a model, or the web is printed, never read as Rich markup."""

from __future__ import annotations

from rich.console import Console

from shandu.contracts import (
    AISearchResult,
    AISearchSource,
    CitationEntry,
    IterationSynthesis,
    ResearchBrief,
    ResearchRequest,
    ResearchRunResult,
    RunEvent,
    SubQuestionCoverage,
)
from shandu.ui.rich_frontend import RunSnapshot, ShanduUI

POISON = "Explain [/notopen] and [bold]this[/]"


def shown(*renderables_of) -> str:
    console = Console(record=True, width=160)
    ui = ShanduUI(console=console)
    for renderable_of in renderables_of:
        console.print(renderable_of(ui))
    return console.export_text()


def test_a_run_in_progress_prints_markup_as_text() -> None:
    snapshot = RunSnapshot(ResearchRequest(query=POISON), POISON)
    brief = RunEvent(
        stage="plan", message="brief", payload={"sub_questions": ["q"], "labels": [POISON]}
    )
    step = RunEvent(
        stage="search",
        message=POISON,
        metrics={"trace_type": "query_started", "query": POISON},
        payload={"task_id": POISON, "url": POISON},
    )
    snapshot.apply(brief)
    snapshot.apply(step)

    card = shown(lambda ui: ui.progress(snapshot))
    line = shown(lambda ui: ui.event_line(step, snapshot, verbose=True))
    detail = shown(lambda ui: ui.recap(snapshot))

    assert card.count(POISON) == 2
    assert "[/notopen]" in line and POISON in detail


def test_stored_and_web_text_prints_markup_as_text() -> None:
    result = ResearchRunResult(
        run_id="run-1",
        request=ResearchRequest(query="q"),
        brief=ResearchBrief(scope="s", sub_questions=["q"], labels=[POISON]),
        report_markdown="# R",
        citations=[
            CitationEntry(
                citation_id=1, url=POISON, title=POISON, publisher="p[/]", accessed_at="2026-01-01"
            )
        ],
        iteration_summaries=[
            IterationSynthesis(
                summary="s",
                coverage_matrix=[SubQuestionCoverage(index=1, question="q", strength="none")],
            )
        ],
    )
    answer = AISearchResult(
        query="q",
        answer_markdown="",
        sources=[AISearchSource(title=POISON, url=POISON, snippet="")],
    )
    inspection = {
        "run_id": POISON,
        "status": POISON,
        "created_at": POISON,
        "updated_at": "",
        "run_stats": {},
        "events": [],
    }

    for view in (
        lambda ui: ui.result_summary(result),
        lambda ui: ui.sources(answer),
        lambda ui: ui.inspect_summary(inspection),
        lambda ui: ui.header(POISON, [POISON]),
        lambda ui: ui.warning(POISON),
    ):
        assert POISON in shown(view)


def test_colons_in_web_text_are_not_turned_into_emoji() -> None:
    assert "1:100:1" in shown(lambda ui: ui.key_values("Run", [("query", "a 1:100:1 mix")]))

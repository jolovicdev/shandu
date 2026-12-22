"""The terminal's views outside a run: headers, lists, reports, and sources."""

from __future__ import annotations

import io
import time

import pytest
from rich.console import Console

from shandu.contracts import (
    AISearchResult,
    AISearchSource,
    CitationEntry,
    ResearchRequest,
    ResearchRunResult,
)
from shandu.services.run_store import RunSummary
from shandu.ui import intro
from shandu.ui.rich_frontend import ShanduUI


def shown(renderable_of, width: int = 100) -> str:
    console = Console(record=True, width=width)
    console.print(renderable_of(ShanduUI(console=console)))
    return console.export_text()


def test_header_wraps_settings_between_labels_and_never_inside_one() -> None:
    details = ["deepseek/deepseek-flash", "2 iterations", "pipeline researcher", "length fits the evidence"]

    lines = shown(lambda ui: ui.header("Why is the sky blue?", details), width=48).splitlines()

    assert any("S H A N D U" in line for line in lines)
    assert any("Why is the sky blue?" in line for line in lines)
    for detail in details:
        assert any(detail in line for line in lines), detail


def test_the_mark_is_text_where_the_flag_cannot_be_drawn() -> None:
    class Legacy(io.StringIO):
        encoding = "cp1252"

    for console in (
        # A pipe or a log: no color to draw with.
        Console(record=True, width=80),
        Console(record=True, width=80, force_terminal=True, color_system="truecolor", file=Legacy()),
    ):
        ui = ShanduUI(console=console)
        console.print(ui.header("q", ["m"]))
        text = console.export_text()
        assert "S H A N D U" in text
        assert "▀" not in text

    drawn = Console(record=True, width=80, force_terminal=True, color_system="truecolor")
    ui = ShanduUI(console=drawn)
    drawn.print(ui.header("q", ["m"]))
    header = [line.rstrip() for line in drawn.export_text().splitlines()]
    mark = [line.rstrip() for line in intro.still().plain.splitlines()]
    assert header[: len(mark)] == mark


def test_a_report_keeps_every_table_value_and_starts_its_title_at_the_left_edge() -> None:
    report = (
        "# Time-restricted eating versus calorie restriction\n\n"
        "| Trial | Participants | Duration | TRE arm | Comparator | Deficit |\n"
        "|---|---|---|---|---|---|\n"
        "| Liu 2022 | 139 adults | 12 months | 08:00–16:00 | Self-selected | restriction |\n"
    )

    lines = shown(lambda ui: ui.document("Final Report", report), width=60).splitlines()

    assert not any("…" in line for line in lines)
    assert next(line for line in lines if "Time-restricted" in line).startswith("  Time-restricted")


def test_a_report_printed_into_a_pipe_keeps_its_link_addresses() -> None:
    text = shown(lambda ui: ui.document("Report", "[Source](https://a.example/x)"))

    assert "https://a.example/x" in text


def test_aisearch_sources_keep_each_url_on_one_line_and_link_it_in_full() -> None:
    url = "https://www.example.org/" + "section/" * 12 + "page.html"
    result = AISearchResult(
        query="q", answer_markdown="", sources=[AISearchSource(title="A page", url=url, snippet="")]
    )
    console = Console(record=True, width=60, force_terminal=True, color_system="truecolor")

    console.print(ShanduUI(console=console).sources(result))
    styled = console.export_text(styles=True, clear=False)
    lines = console.export_text().splitlines()

    assert [line.rstrip()[-1] for line in lines if "example.org" in line] == ["…"]
    assert url in styled


def test_a_long_publisher_name_leaves_titles_on_one_line() -> None:
    result = ResearchRunResult(
        run_id="run-1",
        request=ResearchRequest(query="q"),
        report_markdown="# R",
        citations=[
            CitationEntry(
                citation_id=1,
                url="https://scholarlypublications.universiteitleiden.nl/download/1",
                title="Challenges in studying microplastics in human brain",
                publisher="scholarlypublications.universiteitleiden.nl",
                accessed_at="2026-10-28",
            )
        ],
    )

    text = shown(lambda ui: ui.result_summary(result))

    assert "Challenges in studying microplastics in human brain" in text


@pytest.fixture
def utc_plus_5_30(monkeypatch):
    monkeypatch.setenv("TZ", "IST-5:30")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_inspect_summary_shows_local_times_under_lowercase_labels(utc_plus_5_30) -> None:
    payload = {
        "run_id": "r1",
        "status": "completed",
        "created_at": "2026-10-28T17:34:48.761300+00:00",
        "updated_at": "2026-10-28T18:40:01+00:00",
        "run_stats": {"citation_count": 3},
        "events": [],
    }

    lines = [line.split() for line in shown(lambda ui: ui.inspect_summary(payload)).splitlines()]

    assert ["started", "2026-10-28", "23:04"] in lines
    assert ["updated", "2026-10-29", "00:10"] in lines
    assert ["sources", "3"] in lines


def _stored(run_id: str, query: str, status: str = "completed") -> RunSummary:
    return RunSummary(
        run_id=run_id,
        query=query,
        status=status,
        created_at="2026-10-28T17:34:48.761300+00:00",
        citation_count=None,
        usd_spent=None,
        report_path=None,
    )


def test_run_list_has_headers_and_local_start_times(utc_plus_5_30) -> None:
    runs = [_stored("473677ec1d73484f919f35932bbdeddd", "Why is the sky blue?")]

    text = shown(lambda ui: ui.run_list(runs))
    header, row = [line.split() for line in text.splitlines()[1:3]]

    assert header == ["run", "started", "status", "cost", "question"]
    assert row == ["473677ec", "2026-10-28", "23:04", "completed", "Why", "is", "the", "sky", "blue?"]


def test_run_list_wraps_a_long_question_instead_of_cutting_it() -> None:
    query = "Beyond weight loss, what do the SELECT, FLOW and SOUL trials show about kidney outcomes?"
    runs = [_stored("473677ec1d73484f919f35932bbdeddd", query)]

    text = shown(lambda ui: ui.run_list(runs), width=60)

    assert "…" not in text
    assert " ".join(text.split()).endswith(query)


def test_run_list_styles_each_status() -> None:
    console = Console(record=True, width=100, force_terminal=True, color_system="truecolor")
    ui = ShanduUI(console=console)
    runs = [
        _stored("a" * 32, "q", status=status)
        for status in ("completed", "failed", "cancelled", "running")
    ]

    styles = {
        segment.text.strip(): segment.style
        for segment in console.render(ui.run_list(runs))
        if segment.text.strip() in {run.status for run in runs} and segment.style
    }

    assert styles["completed"].color == console.get_style("ok").color
    assert styles["failed"].color == console.get_style("danger").color
    assert styles["cancelled"].color == console.get_style("warn").color
    assert styles["running"].color == console.get_style("label").color

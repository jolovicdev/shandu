"""What the terminal shows of a run: the live checklist, event lines, and the summary."""

from __future__ import annotations

import io
import logging

import pytest
from cli_fakes import isolate
from rich.console import Console
from ui_fakes import QUERY, research, script_research

from shandu.contracts import AISearchResult, ResearchRequest, ResearchRunResult, RunEvent
from shandu.ui.rich_frontend import RunSnapshot, ShanduUI


class _Screen(io.StringIO):
    """A terminal a person is watching."""

    def isatty(self) -> bool:
        return True


@pytest.fixture
def run(tmp_path, monkeypatch) -> tuple[list[RunEvent], ResearchRunResult]:
    isolate(tmp_path, monkeypatch)
    script_research(monkeypatch)
    return research()


def shown(renderable_of, width: int = 100) -> str:
    console = Console(record=True, width=width, _environ={})
    console.print(renderable_of(ShanduUI(console=console)))
    return console.export_text()


def card_rows(snapshot: RunSnapshot) -> dict[str, str]:
    """Each checklist line of the card by its text, with its mark."""
    lines = shown(lambda ui: ui.progress(snapshot)).splitlines()
    return {line[1:].strip(): line[0] for line in lines if line[:1] and line[:1] in "○◐●◜◝◞◟"}


def printed(events: list[RunEvent], verbose: bool = False, width: int = 60, **options) -> str:
    console = Console(record=True, width=width, _environ={}, **options)
    ui = ShanduUI(console=console)
    snapshot = RunSnapshot(ResearchRequest(query=QUERY), "m")
    for event in events:
        snapshot.apply(event)
        ui.print_event(event, snapshot, console, verbose)
    return console.export_text()


def test_the_card_checks_off_the_run_as_it_goes(run) -> None:
    events, _ = run
    snapshot = RunSnapshot(ResearchRequest(query=QUERY), "m")

    marks: dict[str, str] = {}
    for event in events:
        snapshot.apply(event)
        for text, mark in card_rows(snapshot).items():
            mark = "working" if mark in "◜◝◞◟" else mark
            if marks.get(text, "")[-len(mark) :] != mark:
                marks[text] = f"{marks.get(text, '')} {mark}".strip()

    assert marks["Two sites"] == "○ working ●"
    assert marks["One organisation"] == "○ working ◐"
    assert marks["Weak sites"] == "○ working ○"
    assert marks["Check every citation"] == "○ working ●"
    assert snapshot.run_id != "pending"


def test_the_card_shows_the_status_and_the_running_cost() -> None:
    snapshot = RunSnapshot(ResearchRequest(query="q", audit=False), "m")
    snapshot.apply(RunEvent(stage="cite", message="ready", metrics={"usd_spent": 0.0421}))

    text = shown(lambda ui: ui.progress(snapshot))

    assert "Writing the report" in text
    assert "$0.0421   00:00" in text
    assert "Check every citation" not in text


def test_the_live_card_redraws_the_run_past_a_logged_warning() -> None:
    screen = _Screen()
    console = Console(
        file=screen, width=80, force_terminal=True, force_interactive=True, _environ={}
    )
    ui = ShanduUI(console=console)
    snapshot = RunSnapshot(ResearchRequest(query="q"), "m")

    with ui.live_progress(snapshot, console):
        logging.getLogger("shandu.tests").warning("a slow page")
        snapshot.apply(RunEvent(stage="cite", message="ready"))

    assert "Writing the report" in screen.getvalue()


def test_a_narrow_card_folds_a_long_label_and_keeps_every_word() -> None:
    label = "How the two approaches compare on long context workloads"
    snapshot = RunSnapshot(ResearchRequest(query="q"), "m")
    snapshot.apply(RunEvent(stage="plan", message="brief", payload={"sub_questions": [label]}))

    text = shown(lambda ui: ui.progress(snapshot), width=30)

    assert label in " ".join(text.replace("○", "").split())
    assert max(map(len, text.splitlines())) <= 30


def test_a_pipe_keeps_every_completed_step_on_a_whole_line(run) -> None:
    events, _ = run

    text = printed(events)

    assert "https://a.gamma.org/2" in text
    assert '"two sites"' in text
    assert "Subagent 1 extracted page" in text
    assert "extracting page" not in text and "searching the web" not in text
    assert "iter_" not in text and "task_1" not in text


def test_a_watched_terminal_leaves_the_steps_to_the_card(run) -> None:
    events, _ = run
    failure = RunEvent(
        stage="error",
        message="Task t failed",
        payload={"task_id": "t", "error": "researcher loop timed out\n" + "x" * 200},
    )

    quiet = printed([*events, failure], force_terminal=True, force_interactive=True, file=_Screen())
    verbose = printed(
        events, verbose=True, force_terminal=True, force_interactive=True, file=_Screen()
    )

    (line,) = quiet.splitlines()
    assert "failed  researcher loop" in line
    assert len(line) == 60 and line.endswith("…")
    assert len(verbose.splitlines()) == len(events)


def test_a_log_under_force_color_is_not_watched() -> None:
    url = "https://example.com/" + "a-long-path/" * 8
    event = RunEvent(stage="search", message="extracted page", payload={"url": url})

    text = printed([event], force_terminal=True)

    assert len(text.splitlines()) == 1
    assert url in text


@pytest.mark.parametrize(
    ("metrics", "payload", "ending"),
    [
        (
            {"tasks": 3, "evidence": 12, "citations": 4, "agent_model_calls": 9, "usd_spent": 0.1},
            {},
            "subagents 3 · evidence 12 · sources 4",
        ),
        ({}, {"url": "https://a.org", "fetch_error": "blocked_403"}, "blocked (403) · https://a.org"),
        (
            {},
            {"url": "https://a.org", "reason": "<failed>\n  BadRequestError"},
            "<failed> BadRequestError · https://a.org",
        ),
    ],
)
def test_an_event_line_words_its_details_on_one_line(metrics, payload, ending) -> None:
    ui = ShanduUI(console=Console(width=200))
    event = RunEvent(stage="search", message="step", metrics=metrics, payload=payload)

    text = ui.event_line(event, RunSnapshot(ResearchRequest(query="q"), "m")).plain

    assert text.endswith(f"step  {ending}")


def test_a_verbose_line_carries_the_raw_metrics() -> None:
    ui = ShanduUI(console=Console(width=200))
    event = RunEvent(
        stage="search",
        message="Task 1 searching the web",
        iteration=1,
        metrics={"trace_type": "query_started", "query": "tides", "max_results": 8},
        payload={"task_id": "1"},
    )

    text = ui.event_line(event, RunSnapshot(ResearchRequest(query="q"), "m"), verbose=True).plain

    assert text.endswith(
        'Subagent 1 searching the web  iteration 2 · query_started · max_results=8 · "tides"'
    )


def test_subagents_are_numbered_by_arrival_across_iterations() -> None:
    ui = ShanduUI(console=Console(width=200))
    snapshot = RunSnapshot(ResearchRequest(query="q"), "m")
    tasks = [("alpha", 0), ("beta", 0), ("alpha", 0), ("alpha", 1)]

    lines = [
        ui.event_line(
            RunEvent(
                stage="search",
                message=f"Task {task} started",
                iteration=iteration,
                payload={"task_id": task},
            ),
            snapshot,
        ).plain
        for task, iteration in tasks
    ]

    assert [line.split(maxsplit=2)[2] for line in lines] == [
        "Subagent 1 started",
        "Subagent 2 started",
        "Subagent 1 started",
        "Subagent 3 started",
    ]


def test_the_run_detail_lists_the_stages_it_went_through(run) -> None:
    events, _ = run
    snapshot = RunSnapshot(ResearchRequest(query=QUERY), "openai:gpt-5")

    empty = shown(lambda ui: ui.recap(snapshot))
    for event in events:
        snapshot.apply(event)
    text = shown(lambda ui: ui.recap(snapshot))

    assert "No events recorded" in empty
    for expected in ("openai:gpt-5", QUERY, "Run completed", "agent_model_calls"):
        assert expected in text
    assert "trace_type" not in text


def test_the_summary_says_how_well_each_part_is_settled(run) -> None:
    _, result = run

    text = shown(lambda ui: ui.result_summary(result))

    words = " ".join(text.split())
    for line in ("● Two sites", "◐ One organisation", "○ Weak sites", "citation checks 3 supported"):
        assert line in words
    rows = [line.split() for line in text.splitlines()]
    assert ["run", result.run_id[:8]] in rows and ["sources", "3"] in rows
    assert result.run_id not in text


@pytest.mark.parametrize("width", [40, 60])
def test_a_narrow_summary_keeps_the_coverage_title_and_its_key(run, width) -> None:
    _, result = run

    text = " ".join(shown(lambda ui: ui.result_summary(result), width=width).split())

    assert "▍How well each part is settled" in text
    assert "● two independent sources ◐ one ○ none" in text


def test_the_summary_words_cost_fallbacks_and_audit_only_when_there_are_any() -> None:
    def summary(**stats) -> str:
        result = ResearchRunResult(
            run_id="r", request=ResearchRequest(query="q"), report_markdown="", run_stats=stats
        )
        return " ".join(shown(lambda ui: ui.result_summary(result)).split())

    full = summary(
        usd_spent=0.012345,
        agent_fallbacks=1,
        citation_audit={"supported": 36, "partial": 3, "unsupported": 2, "unchecked": 4},
    )
    bare = summary()

    assert "USD spent $0.0123" in full
    assert "1 model call fell back to a simpler answer" in full
    assert "36 supported · 3 partial · 2 removed · 4 unchecked" in full
    assert "2 model calls fell back" in summary(agent_fallbacks=2)
    for absent in ("USD spent", "fell back", "citation checks", "How well each part"):
        assert absent not in bare
    assert "No sources" in bare


def test_a_cost_with_unpriced_calls_is_marked_as_the_least_it_was() -> None:
    result = ResearchRunResult(
        run_id="r",
        request=ResearchRequest(query="q"),
        report_markdown="",
        run_stats={"usd_spent": 0.5, "unpriced_model_calls": 2},
    )

    assert "$0.5000+, 2 calls without a price" in shown(lambda ui: ui.result_summary(result))


def test_the_sources_of_a_quick_answer_are_cut_at_ten() -> None:
    sources = [{"title": "t", "url": f"https://a.org/{n}", "snippet": ""} for n in range(12)]
    result = AISearchResult(query="q", answer_markdown="", sources=sources)

    assert "and 2 more" in shown(lambda ui: ui.sources(result))

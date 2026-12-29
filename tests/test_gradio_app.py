from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import re
import threading
import time
from datetime import date, datetime, timezone
from types import SimpleNamespace

import gradio as gr
import pytest
from cli_fakes import isolate, only_run_id
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelHTTPError,
    ModelQuotaExceededError,
    ModelRateLimitError,
)
from ui_fakes import QUERY, Quoting, brief, plan, research, script_research

import shandu.ui.gradio.app as app_module
from shandu.contracts import CitationEntry, ResearchRequest, ResearchRunResult, RunEvent
from shandu.orchestrator import FilteredOutError
from shandu.runtime import ModelCallError, ProviderRejectedError
from shandu.services.run_store import default_run_store
from shandu.ui.gradio import actions, layout
from shandu.ui.gradio.settings import GuiDefaults
from shandu.ui.gradio.state import GuiRunState

# The order of a handler's outputs.
PROGRESS, HEADING, CONTENTS, REPORT, DETAILS, RUN_ID, DOWNLOAD, PANEL, STOP, CONTINUE = range(10)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch) -> None:
    isolate(tmp_path, monkeypatch)


def replay(events: list[RunEvent], query: str = QUERY) -> GuiRunState:
    state = GuiRunState(query=query)
    for event in events:
        state.apply_event(event)
    return state


def line_states(html: str) -> list[tuple[str, str]]:
    return [
        (text, state)
        for state, text in re.findall(r"<li class='is-(\w+)'>.*?<span[^>]*>([^<]*)", html)
    ]


def visible(update) -> bool:
    return update["visible"]


def engine_that(run):
    """A stand-in for ShanduEngine whose runs do ``run(request, on_event)``."""

    class Engine:
        @classmethod
        def from_config(cls):
            return cls()

        def close(self) -> None:
            pass

    Engine.run = lambda self, request, on_event=None: run(request, on_event)
    return Engine


def test_a_run_shows_its_question_and_checklist_then_the_report(monkeypatch) -> None:
    script_research(monkeypatch)

    pages = list(actions.run_action(QUERY))

    first, final = pages[0], pages[-1]
    assert "<h1>Does it hold?</h1>" in first[PROGRESS]
    assert ("Break the question down", "working") in line_states(first[PROGRESS])
    assert visible(first[STOP]) and not visible(first[DOWNLOAD])
    assert final[PROGRESS] == ""
    assert "<h1>What holds</h1>" in final[HEADING]
    assert "3 sources. 3 of 3 citations fully supported." in final[HEADING]
    assert "[[1]](#ref-1" in final[REPORT] and "# What holds" not in final[REPORT]
    assert "<a href='#section-3'>Limits</a>" in final[CONTENTS]
    assert final[RUN_ID] == only_run_id()
    assert visible(final[DOWNLOAD]) and visible(final[PANEL])
    assert not visible(final[STOP]) and not visible(final[CONTINUE])


def test_the_working_checklist_and_the_details_follow_the_events(monkeypatch) -> None:
    script_research(monkeypatch)
    events, result = research()

    state = replay(events)
    working = state.progress_html()
    state.finish(result)
    details = state.details_html()

    settled = [("Two sites", "done"), ("One organisation", "half"), ("Weak sites", "open")]
    assert line_states(working)[:3] == settled
    assert "<p class='now is-turning'><span>Finishing</span>" in working
    assert line_states(details) == settled
    assert re.findall(r"<b>(Subagent \d)<small>(\w+)</small>", details) == [
        ("Subagent 1", "done"),
        ("Subagent 2", "done"),
        ("Subagent 3", "done"),
    ]
    assert details.count("<small>1 searches<br>2 pages</small>") == 3
    assert "<dt>Pages and snippets kept</dt><dd>6</dd>" in details
    assert "<dt>Citation checks</dt><dd>3 supported</dd>" in details
    assert "task_1" not in details


def test_text_from_the_model_and_the_web_is_escaped(monkeypatch) -> None:
    attack = "<img src=x onerror=alert(1)>"

    class Failing(Quoting):
        async def scrape_many(self, urls):
            if "gamma" in urls[0]:
                raise RuntimeError(attack)
            return await super().scrape_many(urls)

    fake = script_research(
        monkeypatch,
        scraper=Failing(),
        brief_writer=brief([attack, "B", "C"]),
        planner=plan(attack, "one organisation"),
        reporter=f"# {attack}\n\n## {attack}\n\nOne [1].\n\n## B\n\nx\n\n## C\n\ny",
    )
    fake.search.by_query[attack] = fake.search.by_query.pop("two sites")
    events, result = research(query=attack)

    state = replay(events, query=attack)
    pages = [state.progress_html(), state.details_html()]
    state.finish(result)
    pages += [state.heading_html(), state.contents_html(), state.details_html()]
    state.fail(attack, attack)
    pages.append(state.progress_html())

    for html in pages:
        assert "<img" not in html
        assert "&lt;img src=x" in html


def test_a_marker_links_to_its_reference_under_any_title() -> None:
    title = 'The "best" [pick] | of \\ all'
    state = GuiRunState()
    state.finish(
        ResearchRunResult(
            run_id="r",
            request=ResearchRequest(query="q"),
            report_markdown="# T\n\n| a | b [1] |\n|---|---|\n",
            citations=[
                CitationEntry(
                    citation_id=1,
                    url="https://a.org",
                    title=title,
                    publisher="a.org",
                    accessed_at="2026-01-01",
                )
            ],
        )
    )

    row = state.body_markdown().splitlines()[0]

    name = re.search(r'\[\[1\]\]\(#ref-1 "([^"]*)"\)', row)[1]
    assert " ".join(name.split()) == "The best pick of all (a.org)"
    assert not set('|[]\\') & set(name)


def test_markers_in_code_and_links_are_left_alone_and_references_get_anchors() -> None:
    state = GuiRunState()
    state.finish(
        ResearchRunResult(
            run_id="r",
            request=ResearchRequest(query="q"),
            report_markdown=(
                "# Title\n\n## Summary\n\nA fact [1][2], see [RFC [1]](https://x.org). "
                "Run `arr[1]` first.\n\n```\nx = data[2]\n## install step\n```\n\n"
                "1. Item [1].\n\n    ```python\n    cache = layers[1]\n    ```\n\n"
                "> ```\n> sizes = [1]\n> ```\n\n## Analysis\n\nMore [2].\n\n## Risks\n\nNone.\n\n"
                "## References\n\n- **[1] a.org** - \"A\".\n"
                "- **[2] b.org** - \"B\". (accessed 2026-10-28)\n"
            ),
        )
    )

    body, contents = state.body_markdown(), state.contents_html()

    assert 'A fact [[1]](#ref-1 "")\u2060[[2]](#ref-2 ""), see [RFC [1]](https://x.org).' in body
    for code in ("`arr[1]`", "\nx = data[2]\n## install step\n", "cache = layers[1]", "> sizes = [1]"):
        assert code in body
    assert "## <a id='section-2'></a>Analysis" in body
    assert "- <a id='ref-2'></a>**[2] b.org**" in body
    assert "(accessed <span class='shandu-date'>2026-10-28</span>)" in body
    assert re.findall(r"#section-\d'>([^<]+)", contents) == ["Summary", "Analysis", "Risks"]


def test_a_short_report_has_no_contents_list() -> None:
    state = GuiRunState()
    state.finish(
        ResearchRunResult(
            run_id="r",
            request=ResearchRequest(query="q"),
            report_markdown="# T\n\n## A\n\nx\n\n## B\n\ny\n\n## References\n\n- z",
        )
    )

    assert state.contents_html() == ""


def test_stop_ends_the_sessions_run_and_offers_to_continue_it(monkeypatch) -> None:
    cancelled = threading.Event()

    async def block(request, on_event):
        on_event(RunEvent(stage="bootstrap", message="start", metrics={"run_id": "abc"}))
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(actions, "ShanduEngine", engine_that(block))
    session = SimpleNamespace(session_hash="s1")
    run = actions.run_action("q", http_request=session)
    next(run)
    next(run)

    with pytest.raises(gr.Error, match="already in progress"):
        actions.check_options("q", "settings", "pipeline", "settings", "", True, "", "", "", session)
    with pytest.raises(gr.Error, match="in another window"):
        actions.check_idle(SimpleNamespace(session_hash="s2"))
    assert actions.open_report(["t", "", "", "x"], session) == (gr.skip(),) * 10
    actions.stop_action(session)
    final = list(run)[-1]

    assert cancelled.wait(timeout=5)
    assert "Stopped. The plan and every finished round are kept" in final[PROGRESS]
    assert visible(final[CONTINUE]) and final[RUN_ID] == "abc"
    assert not visible(final[STOP])
    assert "s1" not in actions._ACTIVE_RUNS


def test_closing_the_page_stops_the_run(monkeypatch) -> None:
    started, cancelled = threading.Event(), threading.Event()

    async def block(request, on_event):
        on_event(RunEvent(stage="bootstrap", message="start"))
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(actions, "ShanduEngine", engine_that(block))
    run = actions.run_action("q")
    next(run)
    next(run)

    assert started.wait(timeout=5)
    run.close()

    assert cancelled.wait(timeout=5)


def test_continue_finishes_the_same_run(monkeypatch) -> None:
    no_credit = ModelHTTPError.for_category(
        ModelQuotaExceededError, status_code=402, model_name="m", body={"message": "no balance"}
    )
    fake = script_research(monkeypatch, reporter=no_credit)

    failed = list(actions.run_action(QUERY))[-1]
    fake.runtime.scripts["reporter"] = "# Done\n\nOne [1]."
    continued = list(actions.continue_action(failed[RUN_ID]))

    assert "out of credit" in failed[PROGRESS]
    assert visible(failed[CONTINUE])
    assert failed[RUN_ID] == only_run_id()
    assert "<h1>Does it hold?</h1>" in continued[0][PROGRESS]
    assert continued[-1][RUN_ID] == failed[RUN_ID]
    assert "<h1>Done</h1>" in continued[-1][HEADING]
    assert not visible(continued[-1][CONTINUE])


def test_events_waiting_when_a_run_fails_do_not_restart_its_subagents(monkeypatch) -> None:
    async def fail_with_events_waiting(request, on_event):
        for message in ("one", "two"):
            on_event(
                RunEvent(
                    stage="search",
                    message=message,
                    iteration=0,
                    payload={"task_id": message, "focus": "f", "serves": []},
                )
            )
        raise RuntimeError("boom")

    def once_the_run_has_ended(events):
        while None not in events.queue:
            time.sleep(0.001)
        return next_events(events)

    next_events = actions._next_events
    monkeypatch.setattr(actions, "_next_events", once_the_run_has_ended)
    monkeypatch.setattr(actions, "ShanduEngine", engine_that(fail_with_events_waiting))

    final = list(actions.run_action("q"))[-1]

    assert re.findall(r"<small>(\w+)</small></b>", final[DETAILS]) == ["stopped", "stopped"]


def test_a_failure_before_the_run_exists_offers_nothing_to_continue(monkeypatch) -> None:
    async def refuse(request, on_event):
        raise TimeoutError("read timed out")

    monkeypatch.setattr(actions, "ShanduEngine", engine_that(refuse))

    final = list(actions.run_action("q"))[-1]

    assert "read timed out" in final[PROGRESS]
    assert "TimeoutError" not in final[PROGRESS]
    assert not visible(final[CONTINUE])


def _caused_by(cause: Exception) -> ModelCallError:
    error = ModelCallError("call failed")
    error.__cause__ = cause
    return error


@pytest.mark.parametrize(
    ("error", "hint"),
    [
        (ProviderRejectedError("no_key", "OPENAI_API_KEY is not set"), "No API key yet."),
        (FilteredOutError("Nothing was found."), "Loosen them under Options"),
        (ProviderRejectedError("key", "****3f9a is invalid"), "rejected the API key. Check API key"),
        (ProviderRejectedError("model", "no such model"), "does not know this model. Check Model"),
        (ProviderRejectedError("credit", "empty"), "out of credit. Add credit"),
        (_caused_by(ModelRateLimitError(model_name="m", message="slow down")), "rate limiting"),
        (_caused_by(ModelConnectionError("m", "refused")), "could not reach the model provider"),
        (_caused_by(ModelAPIError("m", "boom")), "call failed"),
        (FileNotFoundError("runs/a/report.md"), "runs/a/report.md"),
        (TimeoutError(), "TimeoutError"),
    ],
)
def test_a_failure_says_what_to_do(error, hint) -> None:
    assert hint in actions._error_message(error)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"query_value": "  "}, "Type a research question first."),
        ({"since_value": "31/01/2025"}, "takes a date like 2025-01-31"),
        ({"max_cost_value": "abc"}, "takes an amount above zero"),
        ({"max_cost_value": "0"}, "takes an amount above zero"),
        ({"include_value": "blog.a.org", "exclude_value": "a.org"}, "also the sites to skip"),
        ({"since_value": "2999-01-01"}, "in the future"),
        ({"include_value": "nature"}, "Check Only these sites: &#x27;nature&#x27;"),
    ],
)
def test_an_invalid_option_is_named_without_starting_a_run(options, message) -> None:
    options = {"query_value": "q", **options}

    (page,) = actions.run_action(**options)

    assert message in page[PROGRESS]
    assert page[HEADING:] == (gr.skip(),) * 9
    values = [options.get(name, default) for name, default in _OPTIONS.items()]
    with pytest.raises(gr.Error):
        actions.check_options(*values)


_OPTIONS = {
    "query_value": "q",
    "depth_value": "settings",
    "researcher_value": "pipeline",
    "length_value": "settings",
    "max_cost_value": "",
    "audit_value": True,
    "include_value": "",
    "exclude_value": "",
    "since_value": "",
}
_SAVED = GuiDefaults(
    model="m",
    temperature=0.2,
    max_tokens=100,
    max_iterations=2,
    parallelism=3,
    detail_level="standard",
    depth_policy="adaptive",
    max_results_per_query=8,
    max_pages_per_task=6,
)


def requested(monkeypatch, **options) -> ResearchRequest:
    captured = []

    async def capture(request, on_event):
        captured.append(request)
        raise RuntimeError("captured")

    def refuse_to_save(**kwargs):
        raise AssertionError("a run must not save the settings")

    monkeypatch.setattr(actions, "load_defaults", lambda: _SAVED)
    monkeypatch.setattr(actions, "save_configuration", refuse_to_save)
    monkeypatch.setattr(actions, "ShanduEngine", engine_that(capture))
    list(actions.run_action("q", **options))
    return captured[0]


def test_run_options_reach_the_request(monkeypatch) -> None:
    request = requested(
        monkeypatch,
        depth_value="quick",
        researcher_value="agentic",
        length_value="concise",
        max_cost_value="$0.5",
        audit_value=False,
        include_value="nature.com, https://www.who.int/news",
        exclude_value="example.com",
        since_value="2025-01-31",
    )

    assert (request.max_iterations, request.parallelism, request.max_pages_per_task) == (1, 2, 3)
    assert (request.max_results_per_query, request.max_searches_per_task) == (6, 3)
    assert (request.researcher, request.audit, request.max_cost_usd) == ("agentic", False, 0.5)
    assert (request.depth, request.detail_level) == ("quick", "concise")
    assert request.include_domains == ["nature.com", "who.int"]
    assert request.exclude_domains == ["example.com"]
    assert request.since == date(2025, 1, 31)


def test_a_run_left_on_saved_settings_takes_them(monkeypatch) -> None:
    request = requested(monkeypatch)

    assert (request.max_iterations, request.parallelism, request.max_pages_per_task) == (2, 3, 6)
    assert (request.max_results_per_query, request.detail_level) == (8, "standard")
    assert (request.researcher, request.audit, request.max_cost_usd) == ("pipeline", True, None)


def test_a_run_without_a_saved_length_fits_the_report_to_its_evidence(monkeypatch) -> None:
    saved = dataclasses.replace(_SAVED, detail_level="")
    monkeypatch.setattr(actions, "load_defaults", lambda: saved)

    assert actions._request_from_options(*_OPTIONS.values()).detail_level == "auto"


def saved_report(run_id: str, question: str) -> None:
    store = default_run_store()
    store.create(run_id, ResearchRequest(query=question), None)
    store.save_report(run_id, f"# {question}", [], {})
    store.set_status(run_id, "completed")


def test_a_recent_report_opens_the_row_that_was_clicked() -> None:
    saved_report("a", "first question")
    saved_report("b", "second question")
    shown = actions.library_samples(actions.list_recent_reports())
    saved_report("c", "newer question")

    page = actions.open_report(shown[0])

    assert [sample[-1] for sample in shown] == ["b", "a"]
    assert "second question" in page[HEADING]
    assert f"{shown[0][2]}." in page[HEADING].replace("\N{NO-BREAK SPACE}", " ")
    assert page[RUN_ID] == "b" and visible(page[DOWNLOAD])
    assert page[PROGRESS] == "" and not visible(page[CONTINUE])


def test_a_run_without_a_report_opens_to_be_continued() -> None:
    store = default_run_store()
    store.create("a", ResearchRequest(query="unfinished question"), None)
    (sample,) = actions.library_samples(actions.list_recent_reports())

    interrupted = actions.open_report(sample)
    store.set_status("a", "cancelled")
    stopped = actions.open_report(sample)

    assert sample[1] == "Not finished"
    assert "If another window is still working on it" in interrupted[PROGRESS]
    assert "<b>unfinished question</b>Stopped." in stopped[PROGRESS]
    assert visible(stopped[CONTINUE]) and stopped[RUN_ID] == "a"
    assert not visible(stopped[DOWNLOAD])


@pytest.mark.parametrize("status", ["running", "cancelled", "failed"])
def test_a_report_written_from_a_run_cut_short_can_still_be_continued(status) -> None:
    saved_report("a", "a question")
    default_run_store().set_status("a", status)
    (sample,) = actions.library_samples(actions.list_recent_reports())

    page = actions.open_report(sample)

    assert sample[1].startswith("Not finished")
    assert "Its research was cut short." in page[HEADING]
    assert visible(page[DOWNLOAD]) and visible(page[CONTINUE])
    assert page[PROGRESS] == ""


def test_the_address_names_the_report_to_open() -> None:
    saved_report("a", "first question")

    linked = actions.open_linked(SimpleNamespace(session_hash="s", query_params={"run": "a"}))
    plain = actions.open_linked(SimpleNamespace(session_hash="s", query_params={}))

    assert "first question" in linked[HEADING]
    assert plain == (gr.skip(),) * 10


def test_a_run_its_filters_left_empty_is_not_offered_again(monkeypatch) -> None:
    script_research(monkeypatch).search.hits = []

    final = list(actions.run_action(QUERY, include_value="nature.com"))[-1]

    assert "Nothing was found within the site and date filters." in final[PROGRESS]
    assert final[RUN_ID] and not visible(final[CONTINUE])


def test_a_report_gone_from_disk_says_so() -> None:
    page = actions.open_report(["t", "", "", "gone"])

    assert "Saved report gone is no longer on disk." in page[PROGRESS]
    assert not visible(page[DOWNLOAD]) and not visible(page[CONTINUE])


def test_library_rows_show_the_start_and_cut_long_titles_at_a_word(tmp_path) -> None:
    question = "How do grid operators estimate inertia across interconnected regions in real time?"
    saved_report("a", question)
    status_path = default_run_store().run_dir("a") / "status.json"
    status = json.loads(status_path.read_text())
    status["created_at"] = "2026-01-02T03:04:00+00:00"
    status_path.write_text(json.dumps(status))

    ((title, _, started, _),) = actions.library_samples(actions.list_recent_reports())

    local = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc).astimezone()
    assert started == local.strftime("%d %b %Y, %H:%M")
    assert len(title) <= 60 and title.endswith(" …")
    assert question.startswith(title.removesuffix(" …"))


def test_a_library_title_without_spaces_is_cut_rather_than_dropped() -> None:
    report = actions.RecentReport(
        run_id="r", title="研" * 80, started_at="", citations=None, usd_spent=None
    )

    assert actions.library_samples([report])[0][0] == "研" * 58 + " …"


@pytest.mark.parametrize(
    ("audit", "standing"),
    [
        ({"supported": 12, "unchecked": 12}, "12 of 24 citations fully supported, 12 not checked."),
        ({"supported": 3, "partial": 1, "unsupported": 2}, "3 of 4 citations fully supported, 2 removed."),
    ],
)
def test_the_heading_counts_the_citations_nobody_checked(audit, standing) -> None:
    state = GuiRunState(metrics={"citation_audit": audit})

    assert standing in state._standing()


def handlers() -> tuple[gr.Blocks, dict]:
    demo = layout.build_gui()
    return demo, {getattr(dep.fn, "__name__", ""): dep for dep in demo.fns.values()}


def test_runs_wait_their_turn_and_other_actions_do_not() -> None:
    demo, by_name = handlers()

    for name in ("run_action", "continue_action"):
        assert (by_name[name].concurrency_id, by_name[name].concurrency_limit) == ("shandu_runtime", 1)
    for name in ("open_report", "save_action"):
        assert by_name[name].concurrency_id != "shandu_runtime"
    assert not by_name["stop_action"].queue
    assert demo.config["connect_heartbeat"] is False


def test_a_run_starts_after_its_check_passes_and_sends_every_option() -> None:
    _, by_name = handlers()
    check, run = by_name["check_options"], by_name["run_action"]
    parameters = inspect.signature(actions.run_action).parameters

    assert run.trigger_after == check._id and run.trigger_only_on_success
    assert len(run.inputs) == len(check.inputs) == len(parameters) - 1
    assert "load_settings" in by_name


def test_the_gui_may_serve_reports_from_the_runs_directory(monkeypatch) -> None:
    launched: dict = {}
    demo = SimpleNamespace(launch=lambda **kwargs: launched.update(kwargs))
    monkeypatch.setattr(app_module, "build_gui", lambda: demo)

    app_module.launch_gui()

    assert launched["allowed_paths"] == [str(default_run_store().root)]


def test_every_kind_of_provider_refusal_has_a_message() -> None:
    from typing import get_args

    from shandu.runtime.models import ProviderRejectedError, RejectionKind
    from shandu.ui.gradio.actions import _error_message

    for kind in get_args(RejectionKind):
        assert _error_message(ProviderRejectedError(kind, "detail"))

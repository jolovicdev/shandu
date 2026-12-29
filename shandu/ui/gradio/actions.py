"""What the page's controls do: save settings, follow a run, open a report."""

from __future__ import annotations

import logging
import math
import queue
import textwrap
import threading
from collections.abc import Callable, Coroutine, Iterator
from concurrent import futures
from contextlib import closing
from datetime import date
from functools import partial
from html import escape
from typing import Any, cast

import gradio as gr
from pydantic import ValidationError
from pydantic_ai.exceptions import ModelConnectionError, ModelRateLimitError

from ...contracts import DEPTH_PRESETS, ResearchDepth, ResearchRequest, ResearchRunResult, RunEvent
from ...engine import ShanduEngine
from ...orchestrator import FilteredOutError
from ...runtime import AsyncRunner, ProviderRejectedError, get_async_runner
from ...runtime.run_log import ProgressCallback
from ...services.report import RecentReport, list_recent_reports
from ...services.run_store import default_run_store
from ..checklist import Checklist
from ..formatting import format_cost
from .settings import (
    load_defaults,
    resolved_depth_policy,
    resolved_detail_level,
    save_configuration,
)
from .state import GuiRunState

logger = logging.getLogger(__name__)
# Stop reaches a run through its session: Gradio's own cancel waits on the
# worker thread, which is blocked until the engine sends its next event.
_ACTIVE_RUNS: dict[str, threading.Event] = {}
_REJECTION_HINTS = {
    "no_key": "No API key yet. Paste one in Settings and save it, then try again.",
    "key": "The model provider rejected the API key. Check API key in Settings.",
    "model": "The model provider does not know this model. Check Model in Settings.",
    "credit": "The model provider account is out of credit. Add credit with the provider, then run again.",
    "address": "Shandu cannot use the address set for this model provider. Unset it, or pick another model in Settings.",
}
_ERROR_HINTS = (
    (ModelRateLimitError, "The model provider is rate limiting requests. Wait a minute, then run again."),
    (ModelConnectionError, "Shandu could not reach the model provider. Check your connection."),
)
# The labels a request field has on this page, for validation messages.
_OPTION_LABELS = {
    "include_domains": "Only these sites",
    "exclude_domains": "Skip these sites",
    "max_cost_usd": "Research budget",
}


def _notice(message: str) -> str:
    return f"<p class='shandu-notice is-error'>{escape(message)}</p>"


def masthead_html(model: str) -> str:
    return (
        "<header class='shandu-masthead'><a href='/'><i></i>Shandu</a>"
        "<a class='new' href='/'>New question</a>"
        f"<span>{escape(model)}</span></header>"
    )


def library_samples(reports: list[RecentReport]) -> list[list[str]]:
    samples: list[list[str]] = []
    for report in reports:
        facts = [] if report.finished else ["Not finished"]
        if report.citations:
            facts.append(f"{report.citations} sources")
        if report.usd_spent:
            facts.append(format_cost(report.usd_spent, report.cost_is_partial))
        # The list's cell cuts text at 60 characters, mid-word.
        title = textwrap.shorten(report.title, 60, placeholder=" …")
        # Nothing but the placeholder is left of text without spaces, as in Chinese.
        if title == "…":
            title = report.title.strip()[:58] + " …"
        samples.append([title, " · ".join(facts), report.started_at, report.run_id])
    return samples


def save_action(
    model_value: object,
    api_value: object,
    temp_value: object,
    token_value: object,
    iter_value: object,
    par_value: object,
    detail_value: object,
    depth_value: object,
    results_value: object,
    pages_value: object,
) -> tuple[Any, ...]:
    message = save_configuration(
        model=model_value,
        api_key_value=api_value,
        temperature=temp_value,
        max_tokens=token_value,
        max_iterations=iter_value,
        parallelism=par_value,
        detail_level=detail_value,
        depth_policy=depth_value,
        max_results_per_query=results_value,
        max_pages_per_task=pages_value,
    )
    # The fields show what was saved, which can differ from what was typed.
    return (message, *load_settings()) if message.startswith("Saved") else (
        message, *(gr.skip(),) * 11
    )


def load_settings() -> tuple[Any, ...]:
    defaults = load_defaults()
    return (
        defaults.model,
        # A key typed for another model must not stay behind when this one returns.
        "",
        defaults.temperature,
        defaults.max_tokens,
        defaults.max_iterations,
        defaults.parallelism,
        resolved_detail_level(defaults.detail_level),
        resolved_depth_policy(defaults.depth_policy),
        defaults.max_results_per_query,
        defaults.max_pages_per_task,
        masthead_html(defaults.model),
    )


def _request_from_options(
    query_value: str,
    depth_value: str,
    researcher_value: str,
    length_value: str,
    max_cost_value: str,
    audit_value: bool,
    include_value: str,
    exclude_value: str,
    since_value: str,
) -> ResearchRequest:
    """The request a run would make, on the saved settings and this run's
    options. A ValueError carries the message that names what to fix."""
    text = (query_value or "").strip()
    if not text:
        raise ValueError("Type a research question first.")

    since_text = (since_value or "").strip()
    try:
        since_day = date.fromisoformat(since_text) if since_text else None
    except ValueError:
        raise ValueError("Pages dated since takes a date like 2025-01-31.") from None

    cost_text = (max_cost_value or "").strip().removeprefix("$")
    try:
        max_cost_usd = float(cost_text) if cost_text else None
    except ValueError:
        max_cost_usd = -1.0
    if max_cost_usd is not None and not (math.isfinite(max_cost_usd) and max_cost_usd > 0):
        raise ValueError(
            "Research budget takes an amount above zero, like 0.50. Leave it blank for no limit."
        )

    saved = load_defaults()
    preset = DEPTH_PRESETS.get(depth_value or "", {})
    depth_literal: ResearchDepth = (
        cast(ResearchDepth, depth_value)
        if depth_value in DEPTH_PRESETS
        else "standard"
    )
    try:
        request = ResearchRequest(
            query=text,
            max_iterations=preset.get("max_iterations", saved.max_iterations),
            parallelism=preset.get("parallelism", saved.parallelism),
            detail_level=resolved_detail_level(
                saved.detail_level if length_value == "settings" else length_value
            ),
            depth_policy=resolved_depth_policy(saved.depth_policy),
            max_results_per_query=preset.get(
                "max_results_per_query", saved.max_results_per_query
            ),
            max_pages_per_task=preset.get("max_pages_per_task", saved.max_pages_per_task),
            max_searches_per_task=preset.get("max_searches_per_task", 6),
            depth=depth_literal,
            researcher="agentic" if researcher_value == "agentic" else "pipeline",
            audit=bool(audit_value),
            max_cost_usd=max_cost_usd,
            include_domains=[include_value or ""],
            exclude_domains=[exclude_value or ""],
            since=since_day,
        )
    except ValidationError as exc:
        problem = exc.errors()[0]
        name = str(problem["loc"][0]) if problem["loc"] else "options"
        label = _OPTION_LABELS.get(name, name.replace("_", " "))
        message = str(problem["msg"]).removeprefix("Value error, ")
        raise ValueError(f"Check {label}: {message}.") from None
    if reason := request.filters_nothing_passes():
        raise ValueError(f"No page could be used: {reason}")
    return request


def check_idle(http_request: gr.Request | None = None) -> None:
    """One run works at a time; a second would wait in the queue without a word."""
    if not _ACTIVE_RUNS:
        return
    here = http_request is not None and http_request.session_hash in _ACTIVE_RUNS
    where = "" if here else " in another window"
    raise gr.Error(
        f"A run is already in progress{where}. Wait for it to end or press Stop.",
        print_exception=False,
    )


def check_options(
    query_value: str,
    depth_value: str,
    researcher_value: str,
    length_value: str,
    max_cost_value: str,
    audit_value: bool,
    include_value: str,
    exclude_value: str,
    since_value: str,
    http_request: gr.Request | None = None,
) -> None:
    check_idle(http_request)
    try:
        _request_from_options(
            query_value,
            depth_value,
            researcher_value,
            length_value,
            max_cost_value,
            audit_value,
            include_value,
            exclude_value,
            since_value,
        )
    except ValueError as exc:
        raise gr.Error(str(exc), print_exception=False) from None


def run_action(
    query_value: str,
    depth_value: str = "settings",
    researcher_value: str = "pipeline",
    length_value: str = "settings",
    max_cost_value: str = "",
    audit_value: bool = True,
    include_value: str = "",
    exclude_value: str = "",
    since_value: str = "",
    http_request: gr.Request | None = None,
):
    try:
        request = _request_from_options(
            query_value,
            depth_value,
            researcher_value,
            length_value,
            max_cost_value,
            audit_value,
            include_value,
            exclude_value,
            since_value,
        )
    except ValueError as exc:
        yield (_notice(str(exc)), *(gr.skip(),) * 9)
        return
    state = GuiRunState(query=request.query, checklist=Checklist(audit=request.audit))
    yield from _follow(
        state, lambda engine, on_event: engine.run(request, on_event), http_request
    )


def continue_action(run_id: str, http_request: gr.Request | None = None):
    request = default_run_store().load(run_id).request
    state = GuiRunState(
        query=request.query, run_id=run_id, checklist=Checklist(audit=request.audit)
    )
    yield from _follow(
        state, lambda engine, on_event: engine.resume(run_id, on_event), http_request
    )


def _follow(
    state: GuiRunState,
    start: Callable[[ShanduEngine, ProgressCallback], Coroutine[Any, Any, ResearchRunResult]],
    http_request: gr.Request | None,
) -> Iterator[tuple[Any, ...]]:
    """Run the engine on the runner's loop and draw the page after each batch of events."""
    events: queue.Queue[RunEvent | None] = queue.Queue()
    stop_event = threading.Event()
    session = http_request.session_hash if http_request is not None else None
    if session:
        _ACTIVE_RUNS[session] = stop_event

    # Set by the worker, applied once the events before it are drawn.
    ending = state.stop

    def work() -> None:
        nonlocal ending
        try:
            with closing(ShanduEngine.from_config()) as engine:
                run = get_async_runner().submit(start(engine, events.put))
                # Not run.result(timeout=...): a run that raises TimeoutError
                # would look like one still going.
                while not (run.done() or stop_event.is_set()):
                    futures.wait([run], timeout=0.1)
                if run.done():
                    ending = partial(state.finish, run.result())
                else:
                    AsyncRunner.cancel_and_wait(run)
        except futures.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Run failed", exc_info=True)
            message, detail = _error_message(exc), " ".join(str(exc).split())
            ending = partial(
                state.fail,
                message,
                "" if detail == message else detail,
                can_continue=not isinstance(exc, FilteredOutError),
            )
        finally:
            events.put(None)

    worker = threading.Thread(target=work, daemon=True)
    try:
        yield _outputs(state)
        worker.start()
        while (batch := _next_events(events)) is not None:
            for event in batch:
                state.apply_event(event)
            yield _outputs(state)
    finally:
        stop_event.set()
        if worker.ident is not None:
            worker.join(timeout=6.0)
        if session and _ACTIVE_RUNS.get(session) is stop_event:
            del _ACTIVE_RUNS[session]
    ending()
    yield _outputs(state)


def _next_events(events: queue.Queue[RunEvent | None]) -> list[RunEvent] | None:
    """Every event waiting, at least one, or None once the run has ended."""
    batch = [events.get()]
    while not events.empty():
        batch.append(events.get_nowait())
    received = [event for event in batch if event is not None]
    if None in batch:
        # Kept for the next call, so the last events are drawn first.
        if received:
            events.put(None)
            return received
        return None
    return received


def stop_action(http_request: gr.Request | None) -> None:
    session = http_request.session_hash if http_request is not None else None
    if not session:
        return
    stop_event = _ACTIVE_RUNS.get(session)
    if stop_event is not None:
        stop_event.set()


def _error_message(exc: Exception) -> str:
    if isinstance(exc, ProviderRejectedError):
        return _REJECTION_HINTS[exc.kind]
    if isinstance(exc, FilteredOutError):
        return f"{exc} Loosen them under Options and press Research."
    # A failed model call carries the provider's error as its cause.
    for kind, message in _ERROR_HINTS:
        if isinstance(exc.__cause__, kind):
            return message
    return " ".join(str(exc).split()) or type(exc).__name__


def refresh_library() -> Any:
    recent = list_recent_reports()
    return gr.update(samples=library_samples(recent), visible=bool(recent))


def open_linked(http_request: gr.Request) -> tuple[Any, ...]:
    """The run the page's address names, so that reloading a report shows it again."""
    run_id = http_request.query_params.get("run")
    return open_report([run_id], http_request) if run_id else (gr.skip(),) * 10


def open_report(
    sample: list[str], http_request: gr.Request | None = None
) -> tuple[Any, ...]:
    if http_request is not None and http_request.session_hash in _ACTIVE_RUNS:
        gr.Info("A run is in progress. Open the saved report once it ends or is stopped.")
        return (gr.skip(),) * 10
    run_id = sample[-1] if sample else ""
    saved = next((report for report in list_recent_reports() if report.run_id == run_id), None)
    state = GuiRunState(started=saved.started_at if saved else "")
    if saved is None:
        state.fail(f"Saved report {run_id[:8]} is no longer on disk.")
    elif saved.has_report:
        state.finish(default_run_store().load_result(run_id))
        state.unfinished = not saved.finished
    else:
        stored = default_run_store().load(run_id)
        state.run_id, state.query = run_id, stored.request.query
        state.stop()
        if stored.status.get("status") == "running":
            state.error = "Not finished. If another window is still working on it, leave it there."
    return _outputs(state)


def _outputs(state: GuiRunState) -> tuple[Any, ...]:
    # Accordion `open` updates from a streaming handler loop the Gradio client,
    # so visibility is the only state these controls take from a run.
    done = state.result is not None
    return (
        state.progress_html(),
        state.heading_html(),
        state.contents_html(),
        state.body_markdown(),
        state.details_html(),
        state.run_id,
        gr.update(
            value=str(default_run_store().report_path(state.run_id)) if done else None,
            visible=done,
        ),
        gr.update(visible=done or bool(state.log)),
        gr.update(visible=state.stage == "running"),
        gr.update(visible=state.resumable),
    )

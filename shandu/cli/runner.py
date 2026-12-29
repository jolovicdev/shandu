"""Following a run in the terminal and delivering what it wrote."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Coroutine
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.markup import escape

from ..config import config
from ..contracts import (
    ResearchRequest,
    ResearchRunResult,
    RunEvent,
)
from ..engine import ShanduEngine
from ..runtime import AsyncRunner, ProviderRejectedError, get_async_runner
from ..runtime.models import key_variables
from ..ui import intro
from ..ui.rich_frontend import RunSnapshot
from .console import console, count, err_console, ui, working


def ask_clarifications(engine: ShanduEngine, query: str) -> list[str]:
    with working(err_console, "Writing clarifying questions"):
        questions = get_async_runner().run(engine.clarifying_questions(query))
    if questions:
        err_console.print(
            ui.warning(
                f"Answer up to {count(len(questions), 'question')} to focus the research; "
                "Enter skips one."
            )
        )
    answers: list[str] = []
    for question in questions:
        answer = click.prompt(question, default="", show_default=False, err=True).strip()
        if answer:
            answers.append(f"{question} {answer}")
    return answers


def run_to_completion(
    request: ResearchRequest,
    start: Callable[[Callable[[RunEvent], None]], Coroutine[Any, Any, ResearchRunResult]],
    diag: Console,
    verbose: bool = False,
    again: str = "resume",
    again_flags: str = "",
    writer_model: str | None = None,
) -> ResearchRunResult:
    snapshot = RunSnapshot(request, config.get("api", "model"))

    def on_event(event: RunEvent) -> None:
        snapshot.apply(event)
        ui.print_event(event, snapshot, diag, verbose)

    # A log or a pipe gets the event lines alone.
    live = ui.live_progress(snapshot, diag) if intro.is_watched(diag) else nullcontext()
    future = None
    try:
        with live:
            future = get_async_runner().submit(start(on_event))
            result = future.result()
    except KeyboardInterrupt:
        if future is not None:
            AsyncRunner.cancel_and_wait(future)
        _print_cancelled(diag, snapshot.run_id, again, again_flags)
        raise SystemExit(130) from None
    except ProviderRejectedError as exc:
        steps = [str(exc), rejection_fix(exc, writer_model)]
        if snapshot.run_id != "pending":
            steps.append(resume_hint(snapshot.run_id, again, again_flags))
        raise click.ClickException("\n".join(steps)) from None
    except Exception as exc:
        # The run is stored as failed with its cause; --verbose keeps the
        # traceback for a bug report.
        if verbose:
            raise
        steps = [f"Run failed: {' '.join(str(exc).split()) or type(exc).__name__}"]
        if snapshot.run_id != "pending":
            steps.append(resume_hint(snapshot.run_id, again, again_flags))
        raise click.ClickException("\n".join(steps)) from None

    if verbose:
        diag.print(ui.recap(snapshot))
    return result


def emit_json(data: Any) -> None:
    # Emit plain JSON directly so FORCE_COLOR=1 or a PTY never injects ANSI
    # escape codes into stdout. A legacy encoding escapes non-ASCII characters
    # instead of printing "?".
    encoding = (getattr(sys.stdout, "encoding", None) or console.encoding or "").lower()
    ensure_ascii = not encoding.startswith("utf")
    click.echo(json.dumps(data, indent=2, ensure_ascii=ensure_ascii))


def write_output(path: Path, text: str, stored: Path | None = None) -> None:
    # The run is paid for by now, so a path that cannot be written gets a
    # plain error and the place the report is kept, not a traceback.
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        message = f"Could not write {path}: {exc.strerror or exc}."
        if stored is not None and stored.is_file():
            message += f" The report is saved in {stored}."
        raise click.ClickException(message) from None


def deliver(
    engine: ShanduEngine,
    result: ResearchRunResult,
    output: str | None,
    json_output: bool,
    diag: Console,
) -> None:
    # A printed report comes first, so the summary is what is on screen when
    # the run ends.
    if output:
        diag.print(ui.result_summary(result))
        path = Path(output)
        write_output(
            path,
            result.model_dump_json(indent=2) if json_output else result.report_markdown,
            engine.report_path(result.run_id),
        )
        diag.print(ui.success(f"Output saved to {path}"), soft_wrap=True)
    elif json_output:
        diag.print(ui.result_summary(result))
        emit_json(result.model_dump(mode="json"))
    else:
        diag.print(ui.document("Final Report", result.report_markdown))
        diag.print(ui.result_summary(result))

    if not output:
        report_path = engine.report_path(result.run_id)
        if report_path.is_file():
            diag.print(ui.success(f"Report saved to {report_path}"), soft_wrap=True)


def resume_hint(run_id: str, again: str = "resume", flags: str = "") -> str:
    return f"Continue with: shandu {again} {run_id[:8]}" + (f" {flags}" if flags else "")


def rejection_fix(exc: ProviderRejectedError, writer_model: str | None = None) -> str:
    if exc.kind == "credit":
        return "Add credit with the model provider."
    if exc.kind == "address":
        return "An OpenAI-compatible server works as openai:model with its address in OPENAI_BASE_URL."
    if exc.kind == "model":
        fix = "`shandu info` shows the model in use; `shandu configure` or SHANDU_MODEL changes it."
        return f"Check the writer model {writer_model} given with --model. {fix}" if writer_model else fix
    models = dict(config.get("api", "models"))
    if writer_model:
        models["writer"] = writer_model
    variables = dict.fromkeys(
        " or ".join(key_variables(model)) for model in (config.get("api", "model"), *models.values())
    )
    wanted = " and ".join(filter(None, variables)) or "the provider's key variable"
    return f"Set the key with `shandu configure` or in {wanted}; `shandu info` shows what is in use."


def _print_cancelled(
    diag: Console, run_id: str, again: str = "resume", flags: str = ""
) -> None:
    # "pending" is a snapshot that has seen no event, so no run exists to resume.
    if run_id == "pending":
        diag.print("Run cancelled.")
        return
    diag.print(f"Run cancelled. Progress is saved as run {run_id[:8]}.")
    # The flags can hold a path, which is not Rich markup.
    diag.print(escape(resume_hint(run_id, again, flags)))

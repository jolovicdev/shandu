from __future__ import annotations

import errno
import json
import math
import os
import shlex
import shutil
import signal
import sys
import threading
from collections.abc import Callable, Coroutine
from contextlib import AbstractContextManager, closing, nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

import click
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.text import Text

from . import __version__
from .config import (
    _is_placeholder_api_key,
    api_key_env_to_keep,
    config,
    infer_api_key_env_name,
)
from .contracts import DEPTH_PRESETS, ReportLength, ResearchDepth, ResearchRequest, ResearchRunResult, RunEvent
from .engine import ShanduEngine
from .interfaces import DepthPolicy, DetailLevel
from .runtime import AsyncRunner, get_async_runner, reset_bootstrap
from .runtime.calls import ProviderRejectedError
from .services.run_store import RunNotFoundError, RunSummary
from .ui import ShanduUI, intro

ui = ShanduUI()
console = ui.console
err_console = Console(theme=ui.theme, stderr=True)

_REPORT_LENGTHS: tuple[ReportLength, ...] = ("auto", "concise", "standard", "high")
_DEPTH_POLICIES: tuple[DepthPolicy, ...] = ("adaptive", "fixed")


def _safe_int(value: Any, fallback: int) -> int:
    if isinstance(value, bool) or value is None:
        return fallback
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return fallback


def _safe_float(value: Any, fallback: float) -> float:
    if isinstance(value, bool) or value is None:
        return fallback
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    return parsed if math.isfinite(parsed) else fallback


def _resolve_report_length(value: str | None) -> ReportLength:
    if value in _REPORT_LENGTHS:
        return cast(ReportLength, value)
    return "auto"


def _length_label(level: str) -> str:
    return "length fits the evidence" if level == "auto" else f"{level} detail"


def _resolve_depth_policy(value: str | None, fallback: DepthPolicy) -> DepthPolicy:
    if value is None:
        return fallback
    if value in _DEPTH_POLICIES:
        return cast(DepthPolicy, value)
    return fallback


def _bound(field: str, name: str) -> Any:
    for constraint in ResearchRequest.model_fields[field].metadata:
        if hasattr(constraint, name):
            return getattr(constraint, name)
    return None


def _clamp_int(value: int, low: int | float | None, high: int | float | None) -> int:
    if low is not None:
        value = max(int(low), value)
    if high is not None:
        value = min(int(high), value)
    return value


def _configured_writer_model() -> str:
    models = config.get("api", "models", {})
    if isinstance(models, dict):
        raw = models.get("writer")
        if isinstance(raw, str):
            return raw.strip()
    return ""


def _count_range(field: str) -> click.IntRange:
    return click.IntRange(_bound(field, "ge"), _bound(field, "le"))


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _finite(ctx: click.Context, param: click.Parameter, value: float | None) -> float | None:
    if value is not None and not math.isfinite(value):
        raise click.BadParameter("give an amount in USD, like 0.50.")
    return value


class _Day(click.ParamType):
    name = "YYYY-MM-DD"

    def convert(self, value: Any, param: click.Parameter | None, ctx: click.Context | None) -> datetime:
        try:
            return datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            self.fail("Use YYYY-MM-DD, like 2025-01-31.", param, ctx)


# How the home screen groups the commands, with the argument each one takes.
_HOME_SECTIONS = (
    ("Research", ('run "question"', 'aisearch "question"', "resume RUN_ID", "report RUN_ID")),
    ("Runs", ("list", "show RUN_ID", "inspect RUN_ID")),
    ("Setup", ("gui", "info", "configure", "clean")),
)
_COMMAND_ORDER = tuple(
    usage.split()[0] for _, usages in _HOME_SECTIONS for usage in usages
)
_EXAMPLE = 'shandu run "What caused the 2024 CrowdStrike outage?"'


class _OrderedGroup(click.Group):
    def list_commands(self, ctx: click.Context) -> list[str]:
        return sorted(
            self.commands,
            key=lambda name: _COMMAND_ORDER.index(name) if name in _COMMAND_ORDER else len(_COMMAND_ORDER),
        )


@click.group(
    cls=_OrderedGroup,
    invoke_without_command=True,
    context_settings={"help_option_names": ["-h", "--help"], "max_content_width": 100},
)
@click.version_option(__version__, prog_name="shandu")
@click.pass_context
def cli(ctx: click.Context) -> None:
    """Deep research from the terminal.

    Searches the web and papers, reads the pages, and writes a report with
    citations. Start with: shandu run "your question"
    """
    # The UI draws with block and check-mark glyphs. A stream in a legacy
    # encoding, such as Windows output redirected to a file, prints "?" for
    # them instead of raising.
    for stream in (sys.stdout, sys.stderr):
        if not (getattr(stream, "encoding", None) or "").lower().startswith("utf") and hasattr(
            stream, "reconfigure"
        ):
            stream.reconfigure(errors="replace")
    # A termination request stops a run the way Ctrl+C does, so the live
    # display restores the cursor and the run is kept for resume.
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, signal.default_int_handler)
    legacy = Path.cwd() / ".blackgeorge"
    storage = Path(str(config.get("runtime", "storage_dir"))).expanduser().resolve()
    if legacy.is_dir() and legacy.resolve() != storage:
        err_console.print(
            ui.warning(
                f"Found legacy storage in {legacy}; runs now live in {storage}."
            ),
            soft_wrap=True,
        )
    if ctx.invoked_subcommand is None:
        played = intro.should_play(console)
        if played:
            intro.play(console, keep=True)
            console.print()
        sections = [
            (title, [(usage, cli.commands[usage.split()[0]].get_short_help_str(80)) for usage in usages])
            for title, usages in _HOME_SECTIONS
        ]
        console.print(ui.home(sections, _EXAMPLE, with_mark=not played, notice=_missing_key_notice()))


def _play_intro(target: Console, json_output: bool) -> None:
    # JSON on stdout is for another program; the flag would only delay it.
    if not json_output and intro.should_play(target):
        intro.play(target)


def _working(target: Console, message: str) -> AbstractContextManager[object]:
    """A spinner for one long call that reports no progress of its own."""
    if intro.is_watched(target):
        return target.status(Text(message, style="muted"), spinner="dots", spinner_style="brand")
    return nullcontext()


def _key_is_set() -> bool:
    return config.has_api_key()


def _missing_key_notice() -> Text | None:
    """What a first run would fail on, said before it spends anything."""
    api_key_env = config.get_api_key_env_name()
    if not api_key_env or _key_is_set():
        return None
    return ui.warning(f"No API key in {api_key_env} or the saved config. Run shandu configure first.")


@cli.command()
def info() -> None:
    """Show the model, key status, and storage in use."""
    api_key_env = config.get_api_key_env_name()
    if api_key_env:
        key_rows = [
            ("API key env", api_key_env),
            ("API key", Text("set", "ok") if _key_is_set() else Text("not set", "danger")),
        ]
    else:
        key_rows = [
            ("API key env", "provider-managed"),
            ("API key", "provider-managed"),
        ]
    role_models = dict(config.get("api", "models", {}) or {})
    rows = [
        ("version", __version__),
        ("model", config.get("api", "model")),
        *((f"model ({role})", model) for role, model in sorted(role_models.items())),
        ("temperature", config.get("api", "temperature")),
        ("max tokens", config.get("api", "max_tokens")),
        *key_rows,
        ("search backend", config.get("search", "backend")),
        ("storage dir", config.get("runtime", "storage_dir")),
        ("default iterations", config.get("orchestration", "max_iterations")),
        ("default subagents", config.get("orchestration", "parallelism")),
    ]
    console.print(
        ui.key_values(
            "Configuration",
            [(label, value if isinstance(value, Text) else str(value)) for label, value in rows],
        )
    )


@cli.command()
def configure() -> None:
    """Choose the model, save its API key, and set run defaults."""
    previous_model = str(config.get("api", "model"))
    previous_env = config.get_api_key_env_name(previous_model)
    model = click.prompt("Default model", default=previous_model).strip() or previous_model
    inferred_env_name = infer_api_key_env_name(model)
    saved_env_name = api_key_env_to_keep(
        str(config.get("api", "api_key_env", "")).strip(), previous_model, model
    )
    api_key_env = click.prompt(
        "API key env var name", default=saved_env_name or inferred_env_name
    ).strip()
    resolved_env = api_key_env or inferred_env_name
    same_provider_env = resolved_env == previous_env
    existing_key = str(config.get("api", "api_key", "")).strip()
    usable_saved = bool(existing_key and not _is_placeholder_api_key(existing_key))
    env_value = os.getenv(resolved_env, "").strip() if resolved_env else ""
    key_in_env = bool(env_value and not _is_placeholder_api_key(env_value))
    if resolved_env and (key_in_env or (usable_saved and same_provider_env)):
        console.print(
            f"[muted]{escape(resolved_env)} already available (env or saved config). "
            "Leave value empty to keep current key.[/]"
        )
    api_key = click.prompt(
        "API key value",
        default="",
        show_default=False,
        hide_input=True,
    ).strip()
    temp_default = max(
        0.0, min(2.0, _safe_float(config.get("api", "temperature", 0.2), 0.2))
    )
    temperature = click.prompt(
        "Temperature",
        default=temp_default,
        type=click.FloatRange(0.0, 2.0),
    )
    max_tokens = click.prompt(
        "Max tokens",
        default=max(1, _safe_int(config.get("api", "max_tokens", 32768), 32768)),
        type=click.IntRange(min=1),
    )
    iter_range = _count_range("max_iterations")
    max_iterations = click.prompt(
        "Default max iterations",
        default=_clamp_int(
            _safe_int(config.get("orchestration", "max_iterations", 2), 2),
            iter_range.min,
            iter_range.max,
        ),
        type=iter_range,
    )
    par_range = _count_range("parallelism")
    parallelism = click.prompt(
        "Default subagents",
        default=_clamp_int(
            _safe_int(config.get("orchestration", "parallelism", 3), 3),
            par_range.min,
            par_range.max,
        ),
        type=par_range,
    )

    config.set("api", "model", model)
    config.set("api", "api_key_env", api_key_env)
    if api_key:
        config.set("api", "api_key", api_key)
    elif not same_provider_env:
        config.set("api", "api_key", "")
    config.set("api", "temperature", temperature)
    config.set("api", "max_tokens", max_tokens)
    config.set("orchestration", "max_iterations", max_iterations)
    config.set("orchestration", "parallelism", parallelism)
    config.save()
    reset_bootstrap()
    config.apply_provider_api_key()
    console.print(ui.success("Configuration saved."))
    notice = _missing_key_notice()
    if notice is not None:
        console.print(notice)


@cli.command("gui")
@click.option("--host", default="127.0.0.1", show_default=True, help="Address to listen on.")
@click.option(
    "--port",
    default=7860,
    type=click.IntRange(1, 65535),
    show_default=True,
    help="Port to listen on.",
)
@click.option("--share", is_flag=True, help="Create a public gradio share URL.")
@click.option("--auth", default=None, help="Basic auth credentials as user:pass.")
@click.option(
    "--browser/--no-browser", default=False, show_default=True, help="Open the GUI in a browser tab."
)
def gui_command(host: str, port: int, share: bool, auth: str | None, browser: bool) -> None:
    """Open the web GUI."""
    credentials = _parse_gui_auth(auth)
    if share and credentials is None:
        raise click.ClickException("--share requires --auth user:pass.")
    if credentials is None and host not in ("127.0.0.1", "localhost", "::1"):
        console.print(
            ui.warning(f"GUI on {host} without --auth is open to the network.")
        )

    try:
        from .ui.gradio_app import launch_gui
    except Exception as exc:
        raise click.ClickException(f"Failed to initialize GUI: {exc}") from None

    display_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    console.print(f"[brand]Launching Shandu GUI[/] [muted]http://{escape(display_host)}:{port}[/]")
    try:
        launch_gui(host=host, port=port, share=share, inbrowser=browser, auth=credentials)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from None
    except Exception as exc:
        if isinstance(exc, OSError) and (
            exc.errno == errno.EADDRINUSE or "empty port" in str(exc)
        ):
            next_port = port + 1 if port < 65535 else port - 1
            raise click.ClickException(
                f"Port {port} is in use. Shandu may already be running at http://{display_host}:{port}. "
                f"Use `shandu gui --port {next_port}`."
            ) from None
        raise click.ClickException(f"GUI runtime error: {exc}") from None


def _parse_gui_auth(value: str | None) -> tuple[str, str] | None:
    if value is None:
        return None
    user, separator, password = value.partition(":")
    if not separator or not user.strip() or not password.strip():
        raise click.ClickException("--auth must be user:pass.")
    return user, password


@cli.command("run")
@click.argument("query", nargs=-1, metavar="QUERY...")
@click.option(
    "--max-iterations",
    default=None,
    type=_count_range("max_iterations"),
    help="Iterations before writing the report.",
)
@click.option(
    "--parallelism",
    default=None,
    type=_count_range("parallelism"),
    help="Subagents that run at once in each iteration.",
)
@click.option(
    "--detail-level",
    default=None,
    show_default=_resolve_report_length(str(config.get("orchestration", "detail_level", "auto"))),
    type=click.Choice(_REPORT_LENGTHS),
    help="Report length. auto sizes it to the question and the evidence; concise, "
    "standard, and high also cap it at about 1,200, 2,200, or 3,600 words.",
)
@click.option(
    "--depth-policy",
    default=None,
    show_default=_resolve_depth_policy(str(config.get("orchestration", "depth_policy", "adaptive")), "adaptive"),
    type=click.Choice(["adaptive", "fixed"]),
    help="adaptive keeps searching while a sub-question lacks two credible sources, "
    "and stops once an iteration adds no finding or credible source to any sub-question; "
    "fixed lets the lead agent decide.",
)
@click.option(
    "--max-results-per-query",
    default=None,
    type=_count_range("max_results_per_query"),
    help="Search results ranked per query.",
)
@click.option(
    "--max-pages-per-task",
    default=None,
    type=_count_range("max_pages_per_task"),
    help="Pages each subagent reads.",
)
@click.option(
    "--output",
    default=None,
    type=click.Path(dir_okay=False),
    help="Save the report, or with --json-output the full result, to this file.",
)
@click.option("--json-output", is_flag=True, help="Emit the full result as JSON.")
@click.option(
    "--verbose",
    is_flag=True,
    help="Show every event with its raw metrics, and a recap of every stage when the run ends.",
)
@click.option(
    "--clarify", is_flag=True, help="Answer up to three clarifying questions first."
)
@click.option(
    "--include-domain", "include_domains", multiple=True, help="Only use this site; repeatable."
)
@click.option(
    "--exclude-domain", "exclude_domains", multiple=True, help="Never use this site; repeatable."
)
@click.option(
    "--since",
    type=_Day(),
    default=None,
    help="Skip pages dated before this day.",
)
@click.option(
    "--depth",
    default=None,
    show_default="standard",
    type=click.Choice(list(DEPTH_PRESETS)),
    help="Research depth preset; explicit budget flags override it.",
)
@click.option(
    "--researcher",
    default="pipeline",
    show_default=True,
    type=click.Choice(["pipeline", "agentic"]),
    help="How each subagent gathers evidence.",
)
@click.option("--no-audit", is_flag=True, help="Skip checking citations against sources.")
@click.option(
    "--max-cost",
    type=click.FloatRange(min=_bound("max_cost_usd", "gt"), min_open=True),
    callback=_finite,
    default=None,
    help="Start no new iteration once this many USD are spent, then write the report. "
    "Writing and the citation check come after, so the total can end higher.",
)
def run_command(
    query: tuple[str, ...],
    max_iterations: int | None,
    parallelism: int | None,
    detail_level: str | None,
    depth_policy: str | None,
    max_results_per_query: int | None,
    max_pages_per_task: int | None,
    output: str | None,
    json_output: bool,
    verbose: bool,
    clarify: bool,
    include_domains: tuple[str, ...],
    exclude_domains: tuple[str, ...],
    since: datetime | None,
    depth: str | None,
    researcher: str,
    no_audit: bool,
    max_cost: float | None,
) -> None:
    """Research a question and write a report with citations."""
    question = " ".join(query).strip()
    if not question:
        raise click.UsageError(
            'Give a question to research, like: shandu run "What caused the 2024 CrowdStrike outage?"'
        )
    diag = err_console if (json_output and not output) else console
    default_depth_policy = _resolve_depth_policy(
        str(config.get("orchestration", "depth_policy", "adaptive")),
        "adaptive",
    )
    preset = DEPTH_PRESETS.get(depth or "", {})

    def budget(flag: int | None, key: str, fallback: int) -> int:
        if flag is not None:
            return flag
        if key in preset:
            return preset[key]
        return _safe_int(config.get("orchestration", key, fallback), fallback)

    try:
        request = ResearchRequest(
            query=question,
            max_iterations=budget(max_iterations, "max_iterations", 2),
            parallelism=budget(parallelism, "parallelism", 3),
            detail_level=_resolve_report_length(
                detail_level or str(config.get("orchestration", "detail_level", "auto"))
            ),
            depth_policy=_resolve_depth_policy(depth_policy, default_depth_policy),
            max_results_per_query=budget(max_results_per_query, "max_results_per_query", 8),
            max_pages_per_task=budget(max_pages_per_task, "max_pages_per_task", 6),
            max_searches_per_task=preset.get("max_searches_per_task", 6),
            depth=cast(ResearchDepth, depth or "standard"),
            include_domains=list(include_domains),
            exclude_domains=list(exclude_domains),
            since=since.date() if since else None,
            researcher=cast(Literal["pipeline", "agentic"], researcher),
            audit=not no_audit,
            max_cost_usd=max_cost,
        )
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
            for err in exc.errors()
        )
        raise click.ClickException(f"Invalid research options: {problems}") from exc

    _play_intro(diag, json_output)
    with closing(ShanduEngine.from_config()) as engine:
        diag.print(
            ui.header(
                request.query,
                [
                    str(config.get("api", "model")),
                    _count(request.max_iterations, "iteration"),
                    _count(request.parallelism, "subagent"),
                    f"{request.researcher} researcher",
                    _length_label(request.detail_level),
                ],
            )
        )
        if clarify:
            try:
                clarifications = _ask_clarifications(engine, question)
            except (KeyboardInterrupt, click.Abort):
                diag.print("Run cancelled.")
                raise SystemExit(130) from None
            except ProviderRejectedError as exc:
                raise click.ClickException(f"{exc}\n{_rejection_fix(exc)}") from None
            except Exception as exc:
                if verbose:
                    raise
                raise click.ClickException(
                    f"Clarifying questions failed: {' '.join(str(exc).split()) or type(exc).__name__}"
                ) from None
            request = request.model_copy(update={"clarifications": clarifications})
        result = _run_to_completion(
            request,
            lambda on_event: engine.run(request, progress_callback=on_event),
            diag,
            verbose,
        )
        _deliver(engine, result, output, json_output, diag)


def _ask_clarifications(engine: ShanduEngine, query: str) -> list[str]:
    with _working(err_console, "Writing clarifying questions"):
        questions = get_async_runner().run(engine.clarifying_questions(query))
    if questions:
        err_console.print(
            ui.warning(f"Answer up to {len(questions)} questions to focus the research; Enter skips one.")
        )
    answers: list[str] = []
    for question in questions:
        answer = click.prompt(question, default="", show_default=False, err=True).strip()
        if answer:
            answers.append(f"{question} {answer}")
    return answers


def _run_to_completion(
    request: ResearchRequest,
    start: Callable[[Callable[[RunEvent], None]], Coroutine[Any, Any, ResearchRunResult]],
    diag: Console,
    verbose: bool = False,
    again: str = "resume",
    phase: str = "brief",
    again_flags: str = "",
    writer_model: str | None = None,
    first_round: int = 0,
) -> ResearchRunResult:
    snapshot = ui.new_snapshot(request, str(config.get("api", "model")), phase, first_round)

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
    except RunNotFoundError as exc:
        raise click.ClickException(f"Run {exc} not found.") from None
    except ProviderRejectedError as exc:
        steps = [str(exc), _rejection_fix(exc, writer_model)]
        if snapshot.run_id != "pending":
            steps.append(_resume_hint(snapshot.run_id, again, again_flags))
        raise click.ClickException("\n".join(steps)) from None
    except Exception as exc:
        # The run is stored as failed with its cause; --verbose keeps the
        # traceback for a bug report.
        if verbose:
            raise
        steps = [f"Run failed: {' '.join(str(exc).split()) or type(exc).__name__}"]
        if snapshot.run_id != "pending":
            steps.append(_resume_hint(snapshot.run_id, again, again_flags))
        raise click.ClickException("\n".join(steps)) from None

    if verbose:
        diag.print(ui.recap(snapshot))
    return result


def _emit_json(data: Any) -> None:
    # Emit plain JSON directly so FORCE_COLOR=1 or a PTY never injects ANSI
    # escape codes into stdout. A legacy encoding escapes non-ASCII characters
    # instead of printing "?".
    encoding = (getattr(sys.stdout, "encoding", None) or console.encoding or "").lower()
    ensure_ascii = not encoding.startswith("utf")
    click.echo(json.dumps(data, indent=2, ensure_ascii=ensure_ascii))


def _write_output(path: Path, text: str, stored: Path | None = None) -> None:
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


def _deliver(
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
        _write_output(
            path,
            result.model_dump_json(indent=2) if json_output else result.report_markdown,
            engine.report_path(result.run_id),
        )
        diag.print(ui.success(f"Output saved to {path}"), soft_wrap=True)
    elif json_output:
        diag.print(ui.result_summary(result))
        _emit_json(result.model_dump(mode="json"))
    else:
        diag.print(ui.document("Final Report", result.report_markdown))
        diag.print(ui.result_summary(result))

    if not output:
        report_path = engine.report_path(result.run_id)
        if report_path.is_file():
            diag.print(ui.success(f"Report saved to {report_path}"), soft_wrap=True)


def _resolve_run(engine: ShanduEngine, run_id: str) -> tuple[str, RunSummary | None]:
    """The run named by its full id or by the first characters `shandu list` shows.

    An id that matches no run comes back unchanged: `inspect` also looks up
    single model calls by their own ids, and the caller reports the rest as
    unknown.
    """
    run_id = run_id.strip()
    if not run_id:
        raise click.UsageError("Give a run id. `shandu list` shows them.")
    matches = [run for run in engine.list_runs() if run.run_id.startswith(run_id)]
    exact = next((run for run in matches if run.run_id == run_id), None)
    if exact is not None:
        return exact.run_id, exact
    if len(matches) > 1:
        ids = [run.run_id for run in matches]
        prefix_len = max(8, len(run_id) + 2)
        sample = ids[:5]
        while prefix_len < max(len(m) for m in sample) and len(
            {m[:prefix_len] for m in sample}
        ) < len(sample):
            prefix_len += 2
        shown = ", ".join(match[:prefix_len] for match in sample)
        more = f" and {len(ids) - 5} more" if len(ids) > 5 else ""
        raise click.ClickException(
            f"Run id {run_id} matches {len(ids)} runs: {shown}{more}. Type more characters."
        )
    if len(matches) == 1:
        return matches[0].run_id, matches[0]
    return run_id, None


def _no_such_run(run_id: str) -> click.ClickException:
    return click.ClickException(f"No run starts with {run_id}. See `shandu list`.")


def _resume_hint(run_id: str, again: str = "resume", flags: str = "") -> str:
    return f"Continue with: shandu {again} {run_id[:8]}" + (f" {flags}" if flags else "")


def _rejection_fix(exc: ProviderRejectedError, writer_model: str | None = None) -> str:
    if exc.kind == "key":
        variable = config.get_api_key_env_name() or "the provider's key variable"
        # A writer model from --model or SHANDU_MODEL_WRITER bills its own
        # provider, whose key the saved settings may not hold.
        effective_writer = writer_model or _configured_writer_model()
        writer_variable = (
            config.get_api_key_env_name(effective_writer) if effective_writer else ""
        )
        if writer_variable and writer_variable != variable:
            return (
                f"Set the key for {effective_writer} in {writer_variable}. The other calls use "
                f"{variable}, which `shandu configure` sets; `shandu info` shows what is in use."
            )
        return f"Set the key with `shandu configure` or in {variable}; `shandu info` shows what is in use."
    if exc.kind == "model":
        if writer_model:
            # `shandu info` shows the configured model, not the one just typed.
            return (
                f"Check the writer model {writer_model} given with --model, or the model "
                "`shandu info` shows, which the other calls use."
            )
        return "Check the model name with `shandu info`; `shandu configure` or SHANDU_MODEL changes it."
    return "Add credit with the model provider."


def _print_cancelled(
    diag: Console, run_id: str, again: str = "resume", flags: str = ""
) -> None:
    # "pending" is a snapshot that has seen no event, so no run exists to resume.
    if run_id == "pending":
        diag.print("Run cancelled.")
        return
    diag.print(f"Run cancelled. Progress is saved as run {run_id[:8]}.")
    # The flags can hold a path, which is not Rich markup.
    diag.print(escape(_resume_hint(run_id, again, flags)))


def _load_run(engine: ShanduEngine, run_id: str) -> ResearchRunResult:
    try:
        return engine.load_run(run_id)
    except RunNotFoundError:
        raise _no_such_run(run_id) from None


@cli.command("resume")
@click.argument("run_id")
@click.option(
    "--output",
    default=None,
    type=click.Path(dir_okay=False),
    help="Save the report, or with --json-output the full result, to this file.",
)
@click.option("--json-output", is_flag=True, help="Emit the full result as JSON.")
@click.option(
    "--verbose",
    is_flag=True,
    help="Show every event with its raw metrics, and a recap of every stage when the run ends.",
)
def resume_command(
    run_id: str, output: str | None, json_output: bool, verbose: bool
) -> None:
    """Continue a stopped run after its last completed iteration."""
    diag = err_console if (json_output and not output) else console
    with closing(ShanduEngine.from_config()) as engine:
        run_id, _ = _resolve_run(engine, run_id)
        stored = _load_run(engine, run_id)
        request = stored.request
        _play_intro(diag, json_output)
        diag.print(
            ui.header(request.query, [f"resuming {run_id[:8]}", str(config.get("api", "model"))])
        )
        result = _run_to_completion(
            request,
            lambda on_event: engine.resume(run_id, progress_callback=on_event),
            diag,
            verbose,
            phase="brief" if stored.brief is None and not stored.iteration_summaries else "plan",
            # The card counts from the iteration after the last stored one;
            # a run with every iteration done shows its last.
            first_round=min(len(stored.iteration_summaries), request.max_iterations - 1),
        )
        _deliver(engine, result, output, json_output, diag)


@cli.command("report", short_help="Rewrite a stored run's report without searching.")
@click.argument("run_id")
@click.option(
    "--detail-level",
    default=None,
    type=click.Choice(_REPORT_LENGTHS),
    help="Report length, as for run. Defaults to the run's own.",
)
@click.option("--model", default=None, help="Model for the report writer.")
@click.option("--no-audit", is_flag=True, help="Skip checking citations against sources.")
@click.option(
    "--output",
    default=None,
    type=click.Path(dir_okay=False),
    help="Save the report, or with --json-output the full result, to this file.",
)
@click.option("--json-output", is_flag=True, help="Emit the full result as JSON.")
def report_command(
    run_id: str,
    detail_level: str | None,
    model: str | None,
    no_audit: bool,
    output: str | None,
    json_output: bool,
) -> None:
    """Rewrite a run's report from its stored evidence, without new searches."""
    model = (model or "").strip() or None
    diag = err_console if (json_output and not output) else console
    with closing(ShanduEngine.from_config(writer_model=model)) as engine:
        run_id, _ = _resolve_run(engine, run_id)
        request = _load_run(engine, run_id).request
        overrides: dict[str, Any] = {}
        if detail_level is not None:
            overrides["detail_level"] = detail_level
        if no_audit:
            overrides["audit"] = False
        # Trying again repeats the rewrite as asked, so the hint keeps its flags.
        flags = [
            *(("--model", model) if model else ()),
            *(("--detail-level", detail_level) if detail_level else ()),
            *(("--no-audit",) if no_audit else ()),
            *(("--output", output) if output else ()),
            *(("--json-output",) if json_output else ()),
        ]
        _play_intro(diag, json_output)
        display_model = model or _configured_writer_model() or str(config.get("api", "model"))
        diag.print(
            ui.header(
                request.query,
                [
                    f"rewriting report {run_id[:8]}",
                    display_model,
                    _length_label(detail_level or request.detail_level),
                ],
            )
        )
        result = _run_to_completion(
            request.model_copy(update=overrides),
            lambda on_event: engine.rewrite_report(run_id, overrides, progress_callback=on_event),
            diag,
            again="report",
            phase="cite",
            again_flags=shlex.join(flags),
            writer_model=model,
        )
        _deliver(engine, result, output, json_output, diag)


@cli.command("list")
@click.option(
    "--limit",
    default=20,
    type=click.IntRange(min=1),
    show_default=True,
    help="How many runs to show, newest first.",
)
def list_command(limit: int) -> None:
    """List stored research runs, newest first."""
    with closing(ShanduEngine.from_config()) as engine:
        runs = engine.list_runs()[:limit]
    if not runs:
        console.print(ui.warning("No runs stored yet."))
        return
    console.print(ui.run_list(runs))


@cli.command("show")
@click.argument("run_id")
def show_command(run_id: str) -> None:
    """Print a stored run's summary and report."""
    with closing(ShanduEngine.from_config()) as engine:
        run_id, summary = _resolve_run(engine, run_id)
        try:
            result = engine.load_run(run_id)
        except RunNotFoundError:
            raise _no_such_run(run_id) from None
        status = summary.status if summary is not None else "unknown"
    if result.report_markdown:
        console.print(ui.document("Final Report", result.report_markdown))
        console.print(ui.result_summary(result))
        return
    console.print(ui.key_values("Run summary", [("run", run_id[:8]), ("status", status)]))
    console.print(ui.warning("This run has no report yet."))
    if status in ("cancelled", "failed"):
        console.print(_resume_hint(run_id))


@cli.command("aisearch")
@click.argument("query", nargs=-1, metavar="QUERY...")
@click.option(
    "--max-results",
    default=8,
    type=click.IntRange(1, 20),
    show_default=True,
    help="Search results to choose pages from.",
)
@click.option(
    "--max-pages",
    default=3,
    type=click.IntRange(1, 10),
    show_default=True,
    help="Pages to read.",
)
@click.option(
    "--detail-level",
    default="standard",
    show_default=True,
    type=click.Choice(["concise", "standard", "high"]),
    help="Answer length.",
)
@click.option(
    "--output",
    default=None,
    type=click.Path(dir_okay=False),
    help="Save the answer, or with --json-output the full result, to this file.",
)
@click.option("--json-output", is_flag=True, help="Emit the full result as JSON.")
def ai_search_command(
    query: tuple[str, ...],
    max_results: int,
    max_pages: int,
    detail_level: str,
    output: str | None,
    json_output: bool,
) -> None:
    """Answer a question from one round of web search, with citations."""
    question = " ".join(query).strip()
    if not question:
        raise click.UsageError(
            'Give a question to answer, like: shandu aisearch "Which browsers support WebGPU?"'
        )
    diag = err_console if (json_output and not output) else console
    _play_intro(diag, json_output)
    diag.print(
        ui.header(
            question,
            [str(config.get("api", "model")), "quick answer", _count(max_pages, "page")],
        )
    )
    with closing(ShanduEngine.from_config()) as engine:
        try:
            with _working(diag, f"Searching, reading {_count(max_pages, 'page')}, and writing the answer"):
                result = engine.ai_search_sync(
                    query=question,
                    max_results=max_results,
                    max_pages=max_pages,
                    detail_level=cast(DetailLevel, detail_level),
                )
        except KeyboardInterrupt:
            diag.print("Run cancelled.")
            raise SystemExit(130) from None
        except ProviderRejectedError as exc:
            raise click.ClickException(f"{exc}\n{_rejection_fix(exc)}") from None
        except Exception as exc:
            raise click.ClickException(
                f"Search failed: {' '.join(str(exc).split()) or type(exc).__name__}"
            ) from None

    if output:
        path = Path(output)
        _write_output(
            path, result.model_dump_json(indent=2) if json_output else result.answer_markdown
        )
        diag.print(ui.success(f"Output saved to {path}"), soft_wrap=True)
        return

    if json_output:
        _emit_json(result.model_dump(mode="json"))
        return

    diag.print(ui.document("Answer", result.answer_markdown))
    diag.print(ui.sources(result))


@cli.command()
@click.argument("run_id")
def inspect(run_id: str) -> None:
    """Show a stored run's status, timestamps, event count, and stats."""
    with closing(ShanduEngine.from_config()) as engine:
        run_id, _ = _resolve_run(engine, run_id)
        payload = engine.inspect_run(run_id)
    if not payload.get("exists"):
        raise _no_such_run(run_id)
    console.print(ui.inspect_summary(payload))


@cli.command()
@click.option("--force", is_flag=True, help="Delete without asking first.")
@click.option(
    "--all", "include_runs", is_flag=True, help="Also delete stored runs and their reports."
)
def clean(force: bool, include_runs: bool) -> None:
    """Delete runtime caches. Stored runs are kept unless --all is given."""
    runtime_dir = Path(
        str(config.get("runtime", "storage_dir"))
    ).expanduser().resolve()
    if not runtime_dir.exists():
        console.print(ui.warning("No runtime artifacts found."))
        return

    refusal = _refuse_clean_target(runtime_dir)
    if refusal is not None:
        raise click.ClickException(refusal)
    # Storage set to ~/.shandu holds the saved settings and API key beside
    # the caches; cleaning must never take them.
    config_file = config._path.expanduser().resolve()
    if include_runs and config_file.is_relative_to(runtime_dir):
        raise click.ClickException(
            f"Refusing to delete {runtime_dir}: it holds the saved settings in {config_file}. "
            "Run shandu clean without --all to remove the caches only."
        )

    runs_dir = runtime_dir / "runs"
    run_count = sum(1 for entry in runs_dir.iterdir() if entry.is_dir()) if runs_dir.is_dir() else 0
    if include_runs:
        prompt = f"Delete {runtime_dir} and its {run_count} stored runs?"
    else:
        prompt = f"Delete caches in {runtime_dir}? Its {run_count} stored runs are kept."
    if not force and not click.confirm(prompt):
        console.print(ui.warning("Cleanup cancelled."))
        return

    if include_runs:
        shutil.rmtree(runtime_dir)
    else:
        for entry in runtime_dir.iterdir():
            if entry == runs_dir or config_file.is_relative_to(entry):
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
    console.print(ui.success("Runtime artifacts removed."))


_CLEAN_MARKERS = ("blackgeorge.db", "memory.db", "runs")


def _refuse_clean_target(target: Path) -> str | None:
    if not target.is_dir():
        return f"Refusing to delete {target}: not a directory."
    home = Path(os.path.expanduser("~")).resolve()
    if target == home:
        return f"Refusing to delete home directory {target}."
    if target == Path(target.anchor):
        return f"Refusing to delete filesystem root {target}."
    if not any((target / marker).exists() for marker in _CLEAN_MARKERS):
        return (
            f"Refusing to delete {target}: no storage marker "
            f"({' or '.join(_CLEAN_MARKERS)}) found."
        )
    return None


if __name__ == "__main__":
    cli()

"""The commands that call models: run, resume, report, and aisearch."""

from __future__ import annotations

import math
import shlex
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast, get_args

import click
from pydantic import ValidationError

from ..config import config
from ..contracts import (
    DEPTH_PRESETS,
    DepthPolicy,
    DetailLevel,
    ReportLength,
    ResearchDepth,
    ResearchRequest,
)
from ..engine import ShanduEngine
from ..runtime import ProviderRejectedError
from ..services.ai_search import MAX_PAGES, MAX_RESULTS
from .app import cli
from .console import (
    bound,
    console,
    count,
    count_range,
    err_console,
    length_label,
    play_intro,
    ui,
    working,
    writer_model,
)
from .runner import (
    ask_clarifications,
    deliver,
    emit_json,
    rejection_fix,
    run_to_completion,
    write_output,
)
from .stored import stored_run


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


@cli.command("run")
@click.argument("query", nargs=-1, metavar="QUERY...")
@click.option(
    "--max-iterations",
    default=None,
    type=count_range("max_iterations"),
    help="Iterations before writing the report.",
)
@click.option(
    "--parallelism",
    default=None,
    type=count_range("parallelism"),
    help="Subagents that run at once in each iteration.",
)
@click.option(
    "--detail-level",
    default=None,
    show_default=config.get("orchestration", "detail_level"),
    type=click.Choice(get_args(ReportLength)),
    help="Report length. auto sizes it to the question and the evidence; concise, "
    "standard, and high also cap it at about 1,200, 2,200, or 3,600 words.",
)
@click.option(
    "--depth-policy",
    default=None,
    show_default=config.get("orchestration", "depth_policy"),
    type=click.Choice(get_args(DepthPolicy)),
    help="adaptive keeps searching while a sub-question lacks two credible sources, "
    "and stops once an iteration adds no finding or credible source to any sub-question; "
    "fixed lets the lead agent decide.",
)
@click.option(
    "--max-results-per-query",
    default=None,
    type=count_range("max_results_per_query"),
    help="Search results ranked per query.",
)
@click.option(
    "--max-pages-per-task",
    default=None,
    type=count_range("max_pages_per_task"),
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
    type=click.FloatRange(min=bound("max_cost_usd", "gt"), min_open=True),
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
    preset = DEPTH_PRESETS.get(depth or "", {})

    def budget(flag: int | None, key: str) -> int:
        return flag or preset.get(key) or config.get("orchestration", key)

    try:
        request = ResearchRequest(
            query=question,
            max_iterations=budget(max_iterations, "max_iterations"),
            parallelism=budget(parallelism, "parallelism"),
            detail_level=cast(ReportLength, detail_level) or config.get("orchestration", "detail_level"),
            depth_policy=cast(DepthPolicy, depth_policy) or config.get("orchestration", "depth_policy"),
            max_results_per_query=budget(max_results_per_query, "max_results_per_query"),
            max_pages_per_task=budget(max_pages_per_task, "max_pages_per_task"),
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

    if problem := request.filters_nothing_passes():
        raise click.UsageError(f"No page could be used: {problem}")

    play_intro(diag, json_output)
    with closing(ShanduEngine.from_config()) as engine:
        diag.print(
            ui.header(
                request.query,
                [
                    config.get("api", "model"),
                    count(request.max_iterations, "iteration"),
                    count(request.parallelism, "subagent"),
                    f"{request.researcher} researcher",
                    length_label(request.detail_level),
                ],
            )
        )
        if clarify:
            try:
                clarifications = ask_clarifications(engine, question)
            except (KeyboardInterrupt, click.Abort):
                diag.print("Run cancelled.")
                raise SystemExit(130) from None
            except ProviderRejectedError as exc:
                raise click.ClickException(f"{exc}\n{rejection_fix(exc)}") from None
            except Exception as exc:
                if verbose:
                    raise
                raise click.ClickException(
                    f"Clarifying questions failed: {' '.join(str(exc).split()) or type(exc).__name__}"
                ) from None
            request = request.model_copy(update={"clarifications": clarifications})
        result = run_to_completion(
            request,
            lambda on_event: engine.run(request, progress_callback=on_event),
            diag,
            verbose,
        )
        deliver(engine, result, output, json_output, diag)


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
        run_id = stored_run(engine, run_id).run_id
        stored = engine.load_run(run_id)
        request = stored.request
        play_intro(diag, json_output)
        diag.print(
            ui.header(request.query, [f"resuming {run_id[:8]}", config.get("api", "model")])
        )
        result = run_to_completion(
            request,
            lambda on_event: engine.resume(run_id, progress_callback=on_event),
            diag,
            verbose,
        )
        deliver(engine, result, output, json_output, diag)


@cli.command("report", short_help="Rewrite a stored run's report without searching.")
@click.argument("run_id")
@click.option(
    "--detail-level",
    default=None,
    type=click.Choice(get_args(ReportLength)),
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
        run_id = stored_run(engine, run_id).run_id
        request = engine.load_run(run_id).request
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
        play_intro(diag, json_output)
        diag.print(
            ui.header(
                request.query,
                [
                    f"rewriting report {run_id[:8]}",
                    model or writer_model(),
                    length_label(detail_level or request.detail_level),
                ],
            )
        )
        result = run_to_completion(
            request.model_copy(update=overrides),
            lambda on_event: engine.rewrite_report(run_id, overrides, progress_callback=on_event),
            diag,
            again="report",
            again_flags=shlex.join(flags),
            writer_model=model,
        )
        deliver(engine, result, output, json_output, diag)


@cli.command("aisearch")
@click.argument("query", nargs=-1, metavar="QUERY...")
@click.option(
    "--max-results",
    default=8,
    type=click.IntRange(1, MAX_RESULTS),
    show_default=True,
    help="Search results to choose pages from.",
)
@click.option(
    "--max-pages",
    default=3,
    type=click.IntRange(1, MAX_PAGES),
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
    play_intro(diag, json_output)
    diag.print(
        ui.header(
            question,
            [writer_model(), "quick answer", count(max_pages, "page")],
        )
    )
    with closing(ShanduEngine.from_config()) as engine:
        try:
            with working(diag, f"Searching, reading {count(max_pages, 'page')}, and writing the answer"):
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
            raise click.ClickException(f"{exc}\n{rejection_fix(exc)}") from None
        except Exception as exc:
            raise click.ClickException(
                f"Search failed: {' '.join(str(exc).split()) or type(exc).__name__}"
            ) from None

    if output:
        path = Path(output)
        write_output(
            path, result.model_dump_json(indent=2) if json_output else result.answer_markdown
        )
        diag.print(ui.success(f"Output saved to {path}"), soft_wrap=True)
        return

    if json_output:
        emit_json(result.model_dump(mode="json"))
        return

    diag.print(ui.document("Answer", result.answer_markdown))
    diag.print(ui.sources(result))

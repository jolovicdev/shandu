"""The commands on stored runs: list, show, inspect, and delete."""

from __future__ import annotations

from contextlib import closing

import click

from ..engine import ShanduEngine
from ..services.run_store import RunSummary
from .app import cli
from .console import console, count, ui
from .runner import resume_hint


def stored_run(engine: ShanduEngine, run_id: str) -> RunSummary:
    """The run named by its full id or by the first characters `shandu list` shows."""
    run_id = run_id.strip()
    if not run_id:
        raise click.UsageError("Give a run id. `shandu list` shows them.")
    matches = [run for run in engine.list_runs() if run.run_id.startswith(run_id)]
    if not matches:
        raise click.ClickException(f"No run starts with {run_id}. See `shandu list`.")
    if len(matches) > 1 and all(run.run_id != run_id for run in matches):
        shown = ", ".join(run.run_id[: max(12, len(run_id) + 4)] for run in matches[:5])
        more = f" and {len(matches) - 5} more" if len(matches) > 5 else ""
        raise click.ClickException(
            f"Run id {run_id} matches {len(matches)} runs: {shown}{more}. Type more characters."
        )
    return min(matches, key=lambda run: len(run.run_id))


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
        run = stored_run(engine, run_id)
        result = engine.load_run(run.run_id)
    if result.report_markdown:
        console.print(ui.document("Final Report", result.report_markdown))
        console.print(ui.result_summary(result))
        return
    console.print(ui.key_values("Run summary", [("run", run.run_id[:8]), ("status", run.status)]))
    console.print(ui.warning("This run has no report yet."))
    if run.status in ("cancelled", "failed"):
        console.print(resume_hint(run.run_id))


@cli.command()
@click.argument("run_id")
def inspect(run_id: str) -> None:
    """Show a stored run's status, timestamps, event count, and stats."""
    with closing(ShanduEngine.from_config()) as engine:
        payload = engine.inspect_run(stored_run(engine, run_id).run_id)
    console.print(ui.inspect_summary(payload))


@cli.command()
@click.argument("run_ids", nargs=-1, metavar="RUN_ID...")
@click.option("--all", "every_run", is_flag=True, help="Delete every stored run.")
@click.option("--force", is_flag=True, help="Delete without asking first.")
def delete(run_ids: tuple[str, ...], every_run: bool, force: bool) -> None:
    """Delete stored runs and their reports."""
    if bool(run_ids) == every_run:
        raise click.UsageError("Name the runs to delete, or give --all.")
    with closing(ShanduEngine.from_config()) as engine:
        if every_run:
            runs = engine.list_runs()
        else:
            runs = list(dict.fromkeys(stored_run(engine, run_id) for run_id in run_ids))
        if not runs:
            console.print(ui.warning("No runs stored yet."))
            return
        console.print(ui.run_list(runs))
        if not force and not click.confirm(f"Delete {count(len(runs), 'run')} for good?"):
            console.print(ui.warning("Nothing deleted."))
            return
        for run in runs:
            engine.delete_run(run.run_id)
    console.print(ui.success(f"Deleted {count(len(runs), 'run')}."))

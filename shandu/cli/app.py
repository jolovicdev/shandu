from __future__ import annotations

import signal
import sys
import threading

import click

from .. import __version__
from ..ui import intro
from .console import console, missing_key_notice, ui

# How the home screen groups the commands, with the argument each one takes.
_HOME_SECTIONS = (
    ("Research", ('run "question"', 'aisearch "question"', "resume RUN_ID", "report RUN_ID")),
    ("Runs", ("list", "show RUN_ID", "inspect RUN_ID", "delete RUN_ID")),
    ("Setup", ("gui", "info", "configure")),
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
    if ctx.invoked_subcommand is None:
        played = intro.should_play(console)
        if played:
            intro.play(console, keep=True)
            console.print()
        sections = [
            (title, [(usage, cli.commands[usage.split()[0]].get_short_help_str(80)) for usage in usages])
            for title, usages in _HOME_SECTIONS
        ]
        console.print(ui.home(sections, _EXAMPLE, with_mark=not played, notice=missing_key_notice()))

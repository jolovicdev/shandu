"""The terminal the commands print to, and the words they share."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any

import click
from rich.console import Console
from rich.text import Text

from ..config import config
from ..contracts import ResearchRequest
from ..runtime.models import missing_key_variable
from ..ui import ShanduUI, intro

ui = ShanduUI()
console = ui.console
err_console = Console(theme=ui.theme, stderr=True)


def length_label(level: str) -> str:
    return "length fits the evidence" if level == "auto" else f"{level} detail"


def bound(field: str, name: str) -> Any:
    for constraint in ResearchRequest.model_fields[field].metadata:
        if hasattr(constraint, name):
            return getattr(constraint, name)
    return None


def writer_model() -> str:
    return config.get("api", "models").get("writer") or config.get("api", "model")


def count_range(field: str) -> click.IntRange:
    return click.IntRange(bound(field, "ge"), bound(field, "le"))


def count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def play_intro(target: Console, json_output: bool) -> None:
    # JSON on stdout is for another program; the flag would only delay it.
    if not json_output and intro.should_play(target):
        intro.play(target)


def working(target: Console, message: str) -> AbstractContextManager[object]:
    """A spinner for one long call that reports no progress of its own."""
    if intro.is_watched(target):
        return target.status(Text(message, style="muted"), spinner="dots", spinner_style="brand")
    return nullcontext()


def missing_key_notice() -> Text | None:
    """What a first run would fail on, said before it spends anything."""
    variable = missing_key_variable(config.get("api", "model"))
    if variable is None:
        return None
    return ui.warning(f"No API key in {variable} or the saved config. Run shandu configure first.")

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, ClassVar, cast

from rich.console import Console, ConsoleOptions, Group, JustifyMethod, RenderableType, RenderResult
from rich.constrain import Constrain
from rich.live import Live
from rich.markdown import Heading, Markdown, MarkdownElement, TableElement
from rich.padding import Padding
from rich.style import Style
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from ..contracts import AISearchResult, ResearchRequest, ResearchRunResult, RunEvent
from ..services.run_store import RunSummary
from . import intro
from .checklist import Checklist, ItemState
from .formatting import (
    START_TRACES,
    audit_summary,
    event_reason,
    format_cost,
    metric_text,
    rewrite_task_label,
)

# Long-form markdown is unreadable at full terminal width; cap the measure.
_READING_WIDTH = 88
# Cards stop growing here, so a wide terminal does not stretch two short
# columns of labels and values apart.
_CARD_WIDTH = 104

_STAGE_WIDTH = 11

# The flag's crimson and blue over cool grays, each text color at 3:1 or
# more against both a dark and a white background. Crimson marks where to
# look; blue marks what is done or cited; gold appears only in warnings.
_RED = "#d0454c"
_BLUE = "#5a86c8"
_BLUE_SOFT = "#9db8e3"
_GRAY = "#80868f"
_PENDING = "#6e747e"
_LINE = "#4b515c"
_CODE = "#8394ad"
_GOLD = "#b5892b"

# Metrics that describe a single trace event, not the run so far.
_EVENT_ONLY_METRICS = frozenset(
    {
        "trace_type",
        "query",
        "url",
        "hits",
        "scraped",
        "missed",
        "credibility",
        "confidence",
        "task_index",
        "task_total",
        "max_results",
        "url_count",
    }
)

_STATUS_STYLES = {"completed": "ok", "cancelled": "warn", "failed": "danger"}
_STAGE_STYLES = {"complete": "ok", "error": "danger"}

# A checklist line's mark. The one under way turns through a circle's quarters.
_MARKS: dict[ItemState, tuple[str, str]] = {
    "waiting": ("○", "pending"),
    "half": ("◐", "ok"),
    "done": ("●", "ok"),
    "open": ("○", "warn"),
}
_TURN = "◜◝◞◟"

_AUDIT_STYLES = (
    ("supported", "ok"),
    ("partial", "soft"),
    ("unsupported", "danger"),
    ("unchecked", "panel"),
)
_BAR_WIDTH = 24


def _local_time(stamp: str) -> str:
    try:
        return datetime.fromisoformat(stamp).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return stamp


def _count(number: int, noun: str, plural: str) -> str:
    return f"{number} {noun if number == 1 else plural}"


def _duration(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}m {rest:02d}s" if minutes else f"{rest}s"


def _clock(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes:02d}:{rest:02d}"


def _bar(counts: dict[str, Any], styles: tuple[tuple[str, str], ...]) -> Text:
    """A stacked bar whose segments are each count's share of the total."""
    parts = [(int(counts.get(key) or 0), style) for key, style in styles]
    total = sum(count for count, _ in parts)
    bar = Text()
    if total <= 0:
        return bar
    # Each boundary is rounded from the running total, so the segments always
    # add up to the full width.
    reached = 0
    drawn = 0
    for count, style in parts:
        reached += count
        end = round(_BAR_WIDTH * reached / total)
        bar.append("━" * (end - drawn), style=style)
        drawn = end
    return bar


class _Heading(Heading):
    # Rich centers a top-level heading, which would float it above the
    # left-aligned reading column.
    LEVEL_ALIGN: ClassVar[dict[str, JustifyMethod]] = {**Heading.LEVEL_ALIGN, "h1": "left"}


class _Table(TableElement):
    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        # A narrow terminal would cut long cell values to "…"; folding keeps
        # every figure, broken across lines where it must be.
        for renderable in super().__rich_console__(console, options):
            if isinstance(renderable, Table):
                for column in renderable.columns:
                    column.overflow = "fold"
            yield renderable


class _Report(Markdown):
    elements: ClassVar[dict[str, type[MarkdownElement]]] = {
        **Markdown.elements,
        "heading_open": _Heading,
        "table_open": _Table,
    }

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        # A pipe or a log keeps no terminal link, so the address is printed.
        self.hyperlinks = options.is_terminal
        yield from super().__rich_console__(console, options)


@dataclass
class RunSnapshot:
    request: ResearchRequest
    model: str
    run_id: str = "pending"
    current_stage: str = "bootstrap"
    iteration: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    events: list[RunEvent] = field(default_factory=list)
    # Keyed by iteration too: a planner may number each iteration's tasks afresh.
    subagents: dict[tuple[int, str], str] = field(default_factory=dict)
    checklist: Checklist = field(default_factory=Checklist)
    started: float = field(default_factory=time.monotonic)
    # Events arrive on the runner's thread while a live display reads the
    # snapshot from its refresh thread.
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.checklist.audit = self.request.audit

    def apply(self, event: RunEvent) -> None:
        with self.lock:
            self.events.append(event)
            self.current_stage = event.stage
            if event.iteration is not None:
                self.iteration = event.iteration
            self.metrics.update(event.metrics)
            self.run_id = str(event.metrics.get("run_id") or self.run_id)
            self.checklist.apply(event)
            if task_id := event.payload.get("task_id"):
                self.subagent(task_id, self.iteration)

    def subagent(self, task_id: str, iteration: int | None = None) -> str:
        """The label for a task, numbered by arrival across the whole run."""
        key = (self.iteration if iteration is None else iteration, task_id)
        return self.subagents.setdefault(key, f"Subagent {len(self.subagents) + 1}")


class _Lockup:
    """Renders the flag on consoles that can color it, or plain text otherwise."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        del options
        if not intro.can_draw(console):
            name, tagline, version = intro.lines()
            yield Text.assemble((name, "title"), (f"  {tagline} · {version}", "muted"))
        else:
            yield intro.still()


class _Details:
    """Short labels laid out left to right, wrapping between labels only."""

    def __init__(self, labels: list[Text]) -> None:
        self.labels = labels

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        line = Text()
        for label in self.labels:
            if line and line.cell_len + 3 + label.cell_len > options.max_width:
                yield line
                line = Text()
            if line:
                line.append(" · ", style="panel")
            line.append_text(label)
        if line:
            yield line


class _Head:
    """A crimson tick and a title, with a note on the right. The note takes its
    own line where the two do not fit, so it never squeezes the title out."""

    def __init__(self, title: str, aside: Text) -> None:
        self.title = Text.assemble(("▍", "brand"), (title, "title"))
        self.aside = aside

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        if self.aside and self.title.cell_len + 1 + self.aside.cell_len > options.max_width:
            yield self.title
            yield Padding(self.aside, (0, 0, 0, 2))
            return
        head = Table.grid(expand=True)
        head.add_column(ratio=1)
        head.add_column(justify="right", no_wrap=True)
        head.add_row(self.title, self.aside)
        yield head


class ShanduUI:
    def __init__(self, console: Console | None = None) -> None:
        theme = Theme(
            {
                "brand": f"bold {_RED}",
                "markdown.h1": f"bold {_RED}",
                "markdown.h1.border": _LINE,
                "markdown.h2": f"bold {_BLUE}",
                "markdown.h3": "bold",
                "markdown.h4": "italic",
                "markdown.item.bullet": _RED,
                "markdown.item.number": _BLUE,
                "markdown.link": _BLUE,
                # With hyperlinks on, Rich styles a link's text with this one.
                "markdown.link_url": _BLUE,
                "markdown.code": _CODE,
                "markdown.block_quote": f"italic {_GRAY}",
                "markdown.hr": _LINE,
                "markdown.table.border": _LINE,
                "markdown.table.header": "bold",
                "accent": "default",
                "muted": _GRAY,
                "label": _GRAY,
                "title": "bold",
                "number": "bold",
                "cite": _BLUE,
                "soft": _BLUE_SOFT,
                "ok": _BLUE,
                "warn": _GOLD,
                "danger": _RED,
                "panel": _LINE,
                "pending": _PENDING,
            }
        )
        self.theme = theme
        if console is None:
            self.console = Console(theme=theme)
        else:
            console.push_theme(theme)
            self.console = console

    def _section(
        self, title: str, body: RenderableType, aside: str | Text = ""
    ) -> RenderableType:
        """A labelled block: its heading, and the body indented under it."""
        note = aside if isinstance(aside, Text) else Text(aside, style="label")
        return Group(
            Constrain(_Head(title, note), _CARD_WIDTH),
            Padding(Constrain(body, _CARD_WIDTH - 2), (0, 0, 1, 2)),
        )

    def header(self, question: str, details: list[str]) -> RenderableType:
        """The question a command works on, then the settings it runs under."""
        labels = [
            Text(detail, style="accent" if index == 0 else "muted")
            for index, detail in enumerate(details)
        ]
        return Padding(
            Group(
                _Lockup(),
                Text(""),
                Constrain(Text(question, style="title"), _CARD_WIDTH),
                Constrain(_Details(labels), _CARD_WIDTH),
            ),
            (0, 0, 1, 0),
        )

    def home(
        self,
        sections: list[tuple[str, list[tuple[str, str]]]],
        example: str,
        with_mark: bool = True,
        notice: Text | None = None,
    ) -> RenderableType:
        """Every command by what it is for, and a first command to try.

        ``with_mark`` is off when the intro has just left the flag on screen;
        ``notice`` says what a first run would fail on.
        """
        parts: list[RenderableType] = []
        if with_mark:
            parts += [_Lockup(), Text("")]
        if notice is not None:
            parts += [notice, Text("")]
        for title, commands in sections:
            table = Table.grid(padding=(0, 3))
            table.add_column(no_wrap=True, min_width=20)
            table.add_column(style="accent")
            for usage, summary in commands:
                name, _, argument = usage.partition(" ")
                table.add_row(
                    Text.assemble((name, "title"), (f" {argument}" if argument else "", "muted")),
                    Text(summary),
                )
            parts.append(self._section(title, table))
        hints = Table.grid(padding=(0, 2))
        hints.add_column(style="muted", no_wrap=True)
        hints.add_column(style="title")
        hints.add_row("Start with", Text(example))
        hints.add_row("Every option", "shandu run --help")
        parts.append(Padding(hints, (0, 0, 0, 2)))
        return Group(*parts)

    def key_values(self, title: str, rows: Sequence[tuple[str, str | Text]]) -> RenderableType:
        table = Table.grid(padding=(0, 3))
        table.add_column(style="label", no_wrap=True)
        table.add_column(style="accent", overflow="fold")
        for label, value in rows:
            table.add_row(Text(label), value if isinstance(value, Text) else Text(value))
        return self._section(title, table)

    def run_list(self, runs: list[RunSummary]) -> RenderableType:
        # Only the trailing question column shrinks, and it wraps so that no
        # question is cut. Commands that take a run id accept its first eight
        # characters. On narrow terminals, drop started/cost so the question stays readable.
        compact = self.console.width < 64
        table = Table.grid(padding=(0, 2), expand=True)
        table.show_header = True
        table.header_style = "title"
        table.add_column("run", style="muted", no_wrap=True, min_width=8)
        if not compact:
            table.add_column("started", style="label", no_wrap=True, min_width=16)
        table.add_column("status", no_wrap=True, min_width=9)
        if not compact:
            table.add_column("cost", style="muted", no_wrap=True, justify="right", min_width=7)
        table.add_column("question", style="accent", overflow="fold", ratio=1)
        for run in runs:
            row_cells = [Text(run.run_id[:8])]
            if not compact:
                row_cells.append(Text(_local_time(run.created_at)))
            row_cells.append(Text(run.status, style=_STATUS_STYLES.get(run.status, "label")))
            if not compact:
                row_cells.append(Text(format_cost(run.usd_spent, run.cost_is_partial) if run.usd_spent else ""))
            row_cells.append(Text(run.query))
            table.add_row(*row_cells)
        return self._section("Runs", table, f"{len(runs)} shown, newest first")

    def event_line(self, event: RunEvent, snapshot: RunSnapshot, verbose: bool = False) -> Text:
        message = event.message
        task_id = str(event.payload.get("task_id", "")).strip()
        if task_id:
            label = snapshot.subagent(task_id, event.iteration)
            message = rewrite_task_label(message, task_id, label)
        line = Text()
        line.append(datetime.now().strftime("%H:%M:%S "), style="muted")
        line.append(event.stage.ljust(_STAGE_WIDTH), style=_STAGE_STYLES.get(event.stage, "label"))
        line.append(message, style="danger" if event.stage == "error" else "accent")

        query = str(
            event.payload.get("query", "") or event.metrics.get("query", "")
        ).strip()
        if verbose:
            details = [
                f"iteration {event.iteration + 1}" if event.iteration is not None else "",
                str(event.metrics.get("trace_type", "")).strip(),
                " ".join(
                    f"{key}={value}"
                    for key, value in sorted(event.metrics.items())
                    if key not in ("trace_type", "query")
                ),
            ]
        else:
            details = [metric_text(event.metrics)]
        # The reason goes first: a terminal line is cropped at its end, and a
        # provider's error can span lines.
        details += [
            event_reason(event.payload),
            f'"{" ".join(query.split())}"' if query else "",
            str(event.payload.get("url", "")).strip(),
        ]
        text = " · ".join(part for part in details if part)
        if text:
            line.append("  " + text, style="muted")
        return line

    def print_event(
        self,
        event: RunEvent,
        snapshot: RunSnapshot,
        target: Console | None = None,
        verbose: bool = False,
    ) -> None:
        target = target or self.console
        watched = intro.is_watched(target)
        if not verbose:
            # Someone watching has the checklist; only trouble needs a line above it.
            if watched and event.stage != "error":
                return
            if event.metrics.get("trace_type") in START_TRACES:
                return
        line = self.event_line(event, snapshot, verbose)
        if watched:
            # One event, one line: a wrapped stream loses the column alignment.
            target.print(line, no_wrap=True, overflow="ellipsis", crop=True)
        else:
            # A log keeps the whole query and URL, also under FORCE_COLOR,
            # which makes Rich call a log file a terminal.
            target.print(line, soft_wrap=True)

    def live_progress(self, snapshot: RunSnapshot, console: Console) -> Live:
        """The run's checklist, redrawn in place while it works and cleared when it ends."""
        return Live(
            console=console,
            get_renderable=lambda: self.progress(snapshot, console),
            refresh_per_second=8,
            transient=True,
        )

    def progress(self, snapshot: RunSnapshot, console: Console | None = None) -> RenderableType:
        with snapshot.lock:
            items = snapshot.checklist.items()
            status = snapshot.checklist.status
            usd_spent = snapshot.metrics.get("usd_spent")
            unpriced = snapshot.metrics.get("unpriced_model_calls")
        width = min((console or self.console).width, _READING_WIDTH)
        head = Table.grid(expand=True, padding=(0, 3))
        head.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
        head.add_column(no_wrap=True, justify="right", style="muted")
        head.add_column(no_wrap=True, justify="right", style="muted")
        head.add_row(
            Text(status, style="title"),
            format_cost(usd_spent, unpriced) if usd_spent else "",
            _clock(time.monotonic() - snapshot.started),
        )
        return Constrain(
            Group(
                Text(""),
                head,
                Text(""),
                self._checklist(items),
                Text(""),
                Text("Ctrl+C stops and keeps progress", style="pending"),
            ),
            width,
        )

    @staticmethod
    def _checklist(items: list[tuple[str, ItemState]]) -> Table:
        table = Table.grid(padding=(0, 2))
        table.add_column(no_wrap=True)
        table.add_column(overflow="fold")
        for text, state in items:
            if state == "working":
                mark = Text(_TURN[int(time.monotonic() * 8) % len(_TURN)], style="brand")
            else:
                mark = Text(*_MARKS[state])
            table.add_row(mark, Text(text, style="muted" if state == "waiting" else "accent"))
        return table

    def recap(self, snapshot: RunSnapshot) -> RenderableType:
        rows = [
            ("run", snapshot.run_id),
            ("model", snapshot.model),
            ("stage", snapshot.current_stage),
            ("iteration", str(snapshot.iteration + 1)),
            ("query", snapshot.request.query),
            ("detail", snapshot.request.detail_level),
            ("subagents", str(snapshot.request.parallelism)),
        ]
        rows.extend(
            (str(key), str(value))
            for key, value in sorted(snapshot.metrics.items())
            if key not in _EVENT_ONLY_METRICS
        )

        timeline = Table.grid(padding=(0, 2))
        timeline.add_column(no_wrap=True)
        timeline.add_column(style="muted", no_wrap=True)
        timeline.add_column(style="accent", overflow="ellipsis")
        for event in snapshot.events[-12:]:
            timeline.add_row(
                Text(event.stage, style=_STAGE_STYLES.get(event.stage, "label")),
                Text(str(event.payload.get("task_id", "")).strip()),
                Text(event.message),
            )
        if timeline.row_count == 0:
            timeline.add_row("", "", "No events recorded")

        return Group(
            self.key_values("Run detail", rows),
            self._section("Last events", timeline),
        )

    def result_summary(self, result: ResearchRunResult) -> RenderableType:
        stats = result.run_stats
        table = Table.grid(padding=(0, 3))
        table.add_column(style="label", no_wrap=True)
        table.add_column(overflow="fold")

        def row(label: str, value: str, style: str = "accent", bar: Text | None = None) -> None:
            # The bar goes under its counts, so they never wrap to make room.
            cell = Text(value, style=style)
            table.add_row(label, Group(cell, bar) if bar else cell)

        row("run", result.run_id[:8], "muted")
        row("iterations", str(stats.get("iterations", 0)), "number")
        row("evidence", str(stats.get("evidence_count", 0)), "number")
        row("sources", str(stats.get("citation_count", 0)), "number")
        row("elapsed", _duration(float(stats.get("elapsed_seconds") or 0)), "number")
        findings = stats.get("findings")
        if isinstance(findings, int) and findings > 0:
            row("findings", str(findings), "number")
        checked = audit_summary(stats.get("citation_audit"))
        if checked:
            row("citation checks", checked, bar=_bar(stats["citation_audit"], _AUDIT_STYLES))
        model_calls = stats.get("agent_model_calls")
        if isinstance(model_calls, int) and model_calls > 0:
            row("model calls", str(model_calls), "number")
        fallbacks = stats.get("agent_fallbacks")
        if isinstance(fallbacks, int) and fallbacks > 0:
            row(
                "fallbacks",
                f"{_count(fallbacks, 'model call', 'model calls')} fell back to a simpler answer",
                "warn",
            )
        llm_tokens = stats.get("llm_tokens")
        if isinstance(llm_tokens, int) and llm_tokens > 0:
            row("LLM tokens", f"{llm_tokens:,}", "number")
        usd_spent = stats.get("usd_spent")
        if isinstance(usd_spent, (int, float)) and usd_spent > 0:
            unpriced = stats.get("unpriced_model_calls")
            note = f", {_count(unpriced, 'call', 'calls')} without a price" if unpriced else ""
            row("USD spent", format_cost(usd_spent, unpriced) + note, "number")
        if stats.get("stopped_at_cost_budget"):
            row("stopped", "research stopped at its cost budget", "warn")

        sources = Table.grid(padding=(0, 2))
        sources.add_column(style="cite", no_wrap=True, justify="right")
        # A long host name as publisher would squeeze every title into a narrow
        # wrapped column.
        sources.add_column(style="muted", no_wrap=True, max_width=24, overflow="ellipsis")
        sources.add_column(style="accent", overflow="ellipsis")
        for item in result.citations[:8]:
            sources.add_row(
                Text(f"[{item.citation_id}]"), Text(item.publisher), Text(item.title)
            )
        remainder = len(result.citations) - 8
        if remainder > 0:
            sources.add_row("", "", Text(f"and {remainder} more", style="muted"))
        if sources.row_count == 0:
            sources.add_row("", "", Text("No sources", style="muted"))

        answered: list[RenderableType] = []
        if result.iteration_summaries:
            states: dict[str, ItemState] = {"strong": "done", "moderate": "half"}
            matrix = result.iteration_summaries[-1].coverage_matrix
            labels = (result.brief.labels if result.brief else []) or [
                item.question for item in matrix
            ]
            items = [
                (label, states.get(item.strength, "open")) for label, item in zip(labels, matrix)
            ]
            key = "● two independent sources  ◐ one  ○ none"
            answered = [self._section("How well each part is settled", self._checklist(items), key)]

        return Group(
            Text(""),
            *answered,
            self._section("Run summary", table),
            self._section("Sources", sources, str(len(result.citations))),
        )

    def document(self, title: str, content: str) -> RenderableType:
        # The terminal's own ANSI colors for code, on its own background.
        report = _Report(content, code_theme="ansi_dark")
        return self._section(title, Padding(Constrain(report, _READING_WIDTH), (1, 0, 0, 0)))

    def inspect_summary(self, payload: dict[str, object]) -> RenderableType:
        rows = [
            ("run", str(payload["run_id"])),
            ("status", str(payload["status"])),
            ("started", _local_time(str(payload["created_at"]))),
            ("updated", _local_time(str(payload["updated_at"]))),
            ("events", str(len(cast(list[object], payload["events"])))),
        ]
        stats = cast(dict[str, object], payload["run_stats"])
        rows.extend(
            (label, str(stats[key]))
            for key, label in (
                ("iterations", "iterations"),
                ("evidence_count", "evidence"),
                ("citation_count", "sources"),
            )
            if key in stats
        )
        return self.key_values("Run inspection", rows)

    def sources(self, result: AISearchResult) -> RenderableType:
        table = Table.grid(padding=(0, 2))
        table.add_column(style="cite", no_wrap=True, justify="right")
        table.add_column()
        for index, source in enumerate(result.sources[:10], start=1):
            # A URL folded across lines stops being one link to the terminal;
            # cut short, it still links to the whole address.
            url = Text(source.url, style="label", no_wrap=True, overflow="ellipsis")
            url.stylize(Style(link=source.url))
            table.add_row(f"[{index}]", Group(Text(source.title, style="accent"), url))
        remainder = len(result.sources) - 10
        if remainder > 0:
            table.add_row("", Text(f"and {remainder} more", style="muted"))
        if table.row_count == 0:
            table.add_row("", "No sources")
        return self._section("Sources", table, str(len(result.sources)))

    def success(self, message: str) -> Text:
        return Text.assemble(("✓ ", "ok"), (message, "accent"))

    def warning(self, message: str) -> Text:
        return Text.assemble(("! ", "warn"), (message, "accent"))

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from typing import Any, Literal

from ...contracts import ResearchRunResult, RunEvent
from ...services.report import outside_fences
from ..checklist import Checklist, ItemState
from ..formatting import (
    START_TRACES,
    audit_summary,
    event_reason,
    format_cost,
    metric_text,
    rewrite_task_label,
)

# A reference line as the report service writes it: "- **[3] host** - ...".
_REFERENCE_LINE = re.compile(r"^- (?=\*\*\[(\d+)\])")
# Browsers break lines at a hyphen, which splits a date across two lines.
_ACCESS_DATE = re.compile(r"\(accessed (\d{4}-\d{2}-\d{2})\)")
# A citation marker that is not already a link's text, or a code span /
# markdown link, which can hold bracketed digits like arr[1] or [RFC [1]](url).
_MARKER_OR_CODE = re.compile(
    r"(`+).+?\1|\[(?:[^\[\]\n]|\[[^\]]*\])*\]\([^)\n]*\)|\[(\d+)\](?!\()"
)
_RING = (
    "<svg viewBox='0 0 20 20' aria-hidden='true'><circle class='track' cx='10' cy='10' r='8'/>"
    "<circle class='arc' cx='10' cy='10' r='8' pathLength='100'/>"
    "<path d='M6.2 10.3l2.6 2.6 5-5.4'/></svg>"
)
_STATE_WORDS: dict[ItemState, str] = {
    "waiting": "not started",
    "working": "in progress",
    "half": "one independent site",
    "done": "done",
    "open": "not settled",
}


def _section_headings(lines: list[str]) -> list[tuple[int, str]]:
    """Line index and title of each report section, in order. The contents list
    and the section anchors both number from this, so they cannot disagree."""
    return [
        (index, line[3:].strip())
        for index, line in outside_fences(lines)
        if line.startswith("## ") and line[3:].strip().lower() != "references"
    ]


@dataclass(slots=True)
class _Task:
    label: str
    focus: str = ""
    status: str = "running"
    searches: int = 0
    pages: int = 0


@dataclass(slots=True)
class GuiRunState:
    """What the page shows of one run: how far it is, then what it wrote."""

    query: str = ""
    checklist: Checklist = field(default_factory=Checklist)
    stage: Literal["running", "complete", "stopped", "failed"] = "running"
    run_id: str = ""
    error: str = ""
    error_detail: str = ""
    can_continue: bool = True
    # The report was written from a run that was cut short.
    unfinished: bool = False
    # When a run was started: a clock while it works, a date once it is stored.
    clock_start: float = field(default_factory=time.time)
    started: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    # Keyed by iteration too: a planner may number each iteration's tasks afresh.
    tasks: dict[tuple[int, str], _Task] = field(default_factory=dict)
    log: deque[str] = field(default_factory=lambda: deque(maxlen=200))
    result: ResearchRunResult | None = None

    def apply_event(self, event: RunEvent) -> None:
        self.checklist.apply(event)
        self.metrics.update(event.metrics)
        self.run_id = str(event.metrics.get("run_id") or self.run_id)
        task_id = str(event.payload.get("task_id", ""))
        label = ""
        if task_id:
            task = self.tasks.setdefault(
                (event.iteration or 0, task_id), _Task(f"Subagent {len(self.tasks) + 1}")
            )
            label = task.label
            self._apply_to_task(task, event)
        if event.metrics.get("trace_type") not in START_TRACES:
            self.log.appendleft(self._log_line(event, task_id, label))

    @staticmethod
    def _apply_to_task(task: _Task, event: RunEvent) -> None:
        trace = event.metrics.get("trace_type")
        task.focus = task.focus or str(event.payload.get("focus", ""))
        if trace == "query_completed":
            task.searches += 1
        elif trace == "scrape_completed":
            task.pages += int(event.metrics.get("scraped") or 0)
        elif trace is None and event.stage == "error":
            task.status = "failed"
        elif "tasks_completed" in event.metrics:
            task.status = "done"

    @staticmethod
    def _log_line(event: RunEvent, task_id: str, label: str) -> str:
        query = event.metrics.get("query")
        details = [
            metric_text(event.metrics),
            event_reason(event.payload),
            f"“{query}”" if query else "",
            str(event.payload.get("url", "")),
        ]
        meta = "".join(f"<small>{escape(text)}</small>" for text in details if text)
        failed = " class='is-error'" if event.stage == "error" else ""
        message = escape(rewrite_task_label(event.message, task_id, label))
        return (
            f"<li{failed}><time>{datetime.now():%H:%M:%S}</time><p>{message}{meta}</p></li>"
        )

    def finish(self, result: ResearchRunResult) -> None:
        self.stage = "complete"
        self.result = result
        self.run_id = result.run_id
        self.metrics.update(result.run_stats)

    def stop(self) -> None:
        self._halt("stopped")

    def fail(self, message: str, detail: str = "", *, can_continue: bool = True) -> None:
        self.error, self.error_detail, self.can_continue = message, detail, can_continue
        self._halt("failed")

    def _halt(self, stage: Literal["stopped", "failed"]) -> None:
        self.stage = stage
        for task in self.tasks.values():
            if task.status == "running":
                task.status = "stopped"

    @property
    def resumable(self) -> bool:
        ended_early = self.stage in ("stopped", "failed") or self.unfinished
        return ended_early and bool(self.run_id) and self.can_continue

    def progress_html(self) -> str:
        """The question with its checklist while the run works, or why it ended early."""
        if self.stage == "running":
            # Between tasks no line of the list turns, so the status does.
            idle = all(state != "working" for _, state in self.checklist.items())
            return (
                "<section class='shandu-progress is-running'>"
                f"<h1>{escape(self.query)}</h1>"
                f"<p class='now{' is-turning' if idle else ''}'>"
                f"<span>{escape(self.checklist.status)}</span>"
                f"<time data-started='{self.clock_start:.0f}'></time></p>"
                f"{self._checklist_html()}</section>"
            )
        if self.stage == "stopped":
            # A run opened from the list is not the question in the box above.
            question = f"<b>{escape(self.query)}</b>" if self.started else ""
            kept = (
                " The plan and every finished round are kept; "
                "continuing searches the unfinished round again."
                if self.run_id
                else ""
            )
            return f"<p class='shandu-notice'>{question}{self.error or 'Stopped.'}{kept}</p>"
        if self.stage == "failed":
            detail = f"<small>{escape(self.error_detail)}</small>" if self.error_detail else ""
            return f"<p class='shandu-notice is-error'>{escape(self.error)}{detail}</p>"
        return ""

    def _checklist_html(self) -> str:
        # Every event draws the list anew. A turn takes one second, so starting
        # each ring at the current fraction of one keeps its spin unbroken.
        turn = f"--turn: -{time.time() % 1:.2f}s"
        items = "".join(
            f"<li class='is-{state}'>{_RING}<span>{escape(text)}"
            # What half a circle means is not plain to see, so it is said.
            f"<i{'' if state == 'half' else " class='sr-only'"}> ({_STATE_WORDS[state]})</i></span></li>"
            for text, state in self.checklist.items()
        )
        return f"<ul class='shandu-checklist' style='{turn}'>{items}</ul>"

    def heading_html(self) -> str:
        """The report's title, and in a sentence what stands behind it."""
        if self.result is None:
            return ""
        title = next(
            (
                line[2:].strip()
                for _, line in outside_fences(self.result.report_markdown.splitlines())
                if line.startswith("# ")
            ),
            self.result.request.query,
        )
        return (
            f"<header class='shandu-heading'><h1>{escape(title)}</h1>"
            f"<p>{escape(self._standing())}</p></header>"
        )

    def _standing(self) -> str:
        sources = self.metrics.get("citation_count", 0)
        audit = self.metrics.get("citation_audit") or {}
        supported, unchecked = audit.get("supported", 0), audit.get("unchecked", 0)
        kept = supported + audit.get("partial", 0) + unchecked
        sentences = [f"{sources} source{'' if sources == 1 else 's'}."]
        if kept:
            removed = audit.get("unsupported", 0)
            rest = f", {unchecked} not checked" if unchecked else ""
            rest += f", {removed} removed" if removed else ""
            sentences.append(f"{supported} of {kept} citations fully supported{rest}.")
        if self.metrics.get("stopped_at_cost_budget"):
            sentences.append("Research stopped at its budget.")
        if self.unfinished:
            sentences.append("Its research was cut short.")
        if self.started:
            sentences.append(f"{self.started}.".replace(" ", "\N{NO-BREAK SPACE}"))
        return " ".join(sentences)

    def body_markdown(self) -> str:
        """The report without its title. Sections carry anchors the contents
        link to, and each citation marker names and links to its reference."""
        if self.result is None:
            return ""
        # A quote would end the link's title, and a pipe the table cell around it.
        names = {
            str(entry.citation_id): re.sub(
                r'["|\\\[\]]+', " ", f"{entry.title} ({entry.publisher})"
            )
            for entry in self.result.citations
        }

        def link_marker(match: re.Match[str]) -> str:
            number = match[2]
            if not number:
                return match[0]
            return f'[[{number}]](#ref-{number} "{names.get(number, "")}")'

        lines = self.result.report_markdown.splitlines()
        for index, line in outside_fences(lines):
            if line.startswith("# "):
                del lines[index]
                break
        for number, (index, _) in enumerate(_section_headings(lines), start=1):
            lines[index] = f"## <a id='section-{number}'></a>{lines[index][3:]}"
        in_references = False
        for index, line in outside_fences(lines):
            if line.startswith("## "):
                in_references = line[3:].strip().lower() == "references"
            elif in_references:
                line = _ACCESS_DATE.sub(r"(accessed <span class='shandu-date'>\1</span>)", line)
                lines[index] = _REFERENCE_LINE.sub(
                    lambda match: f"- <a id='ref-{match[1]}'></a>", line
                )
            else:
                # A word joiner keeps adjacent markers on one line.
                lines[index] = _MARKER_OR_CODE.sub(link_marker, line).replace(")[[", ")\u2060[[")
        return "\n".join(lines).lstrip("\n")

    def contents_html(self) -> str:
        if self.result is None:
            return ""
        headings = _section_headings(self.result.report_markdown.splitlines())
        if len(headings) < 3:
            return ""
        items = "".join(
            f"<li><a href='#section-{number}'>{escape(title)}</a></li>"
            for number, (_, title) in enumerate(headings, start=1)
        )
        return f"<nav class='shandu-contents' aria-label='Contents'><ol>{items}</ol></nav>"

    def details_html(self) -> str:
        """The run's numbers, its subagents, and its log, for whoever wants them."""
        cost = self.metrics.get("usd_spent")
        facts = {
            "Cost": format_cost(cost, self.metrics.get("unpriced_model_calls")) if cost else "",
            "Model calls": self.metrics.get("agent_model_calls"),
            "Rounds of research": self.metrics.get("iterations"),
            "Pages and snippets kept": self.metrics.get("evidence_count"),
            "Citation checks": audit_summary(self.metrics.get("citation_audit")),
            "Run": self.run_id[:8],
        }
        rows = "".join(
            f"<div><dt>{escape(label)}</dt><dd>{escape(str(value))}</dd></div>"
            for label, value in facts.items()
            if value
        )
        tasks = "".join(
            f"<li class='is-{task.status}'><b>{task.label}<small>{task.status}</small></b>"
            f"<p>{escape(task.focus)}</p>"
            f"<small>{task.searches} searches<br>{task.pages} pages</small></li>"
            for task in self.tasks.values()
        )
        return (
            f"<dl class='shandu-facts'>{rows}</dl>"
            + self._coverage_html()
            + (f"<h3>Subagents</h3><ol class='shandu-tasks'>{tasks}</ol>" if tasks else "")
            + (f"<h3>Log</h3><ol class='shandu-log'>{''.join(self.log)}</ol>" if self.log else "")
        )

    def _coverage_html(self) -> str:
        if self.result is None or not self.result.iteration_summaries:
            return ""
        matrix = self.result.iteration_summaries[-1].coverage_matrix
        states: dict[str, ItemState] = {"strong": "done", "moderate": "half"}
        labels = (self.result.brief.labels if self.result.brief else []) or [
            item.question for item in matrix
        ]
        items = "".join(
            f"<li class='is-{states.get(item.strength, 'open')}'>{_RING}"
            f"<span title='{escape(item.question)}'>{escape(label)}</span></li>"
            for label, item in zip(labels, matrix)
        )
        return (
            "<h3>How well each part is settled</h3>"
            "<p class='shandu-note'>Checked: two or more independent, credible sites agree. "
            "Half: one does. Empty: none.</p>"
            f"<ul class='shandu-checklist is-small'>{items}</ul>"
        )

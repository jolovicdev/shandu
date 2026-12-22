from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from ..contracts import RunEvent
from ..services.findings import CREDIBLE, organization
from ..services.normalize import normalize_host

ItemState = Literal["waiting", "working", "half", "done", "open"]

# Independent credible sites that settle a sub-question.
_SITES_TO_SETTLE = 2


@dataclass(slots=True)
class _Question:
    text: str
    sites: set[str] = field(default_factory=set)
    # The run's own count, which arrives after each iteration.
    counted: int = 0

    @property
    def support(self) -> int:
        return max(self.counted, len(self.sites))


@dataclass(slots=True)
class Checklist:
    """A run as its reader follows it: the sub-questions to settle, then the
    report to write and its citations to check."""

    audit: bool = True
    status: str = "Starting"
    phase: Literal["brief", "research", "write", "audit", "done"] = "brief"
    questions: list[_Question] = field(default_factory=list)
    # The sub-questions each running task serves.
    running: dict[str, list[int]] = field(default_factory=dict)

    def apply(self, event: RunEvent) -> None:
        payload, metrics = event.payload, event.metrics
        if questions := payload.get("sub_questions"):
            self.questions = [_Question(text) for text in payload.get("labels") or questions]
            self.phase = "research"
        for question, coverage in zip(self.questions, payload.get("coverage") or []):
            question.counted = coverage["credible_sources"]
            question.sites.clear()
        if task_id := payload.get("task_id"):
            self._apply_task_event(event, task_id)
        elif event.stage == "plan" or (event.stage == "bootstrap" and self.questions):
            self.status = "Planning what to search"
        elif event.stage == "bootstrap":
            self.status = "Breaking the question down"
        elif event.stage == "search":
            self.running.clear()
            self.status = "Weighing the evidence"
        elif event.stage == "cite":
            self.phase, self.status = "write", "Writing the report"
        elif "report_words" in metrics and self.audit:
            self.phase, self.status = "audit", "Checking each citation against its source"
        elif event.stage in ("report", "complete"):
            self.phase, self.status = "done", "Finishing"

    def _apply_task_event(self, event: RunEvent, task_id: str) -> None:
        payload, metrics = event.payload, event.metrics
        trace = metrics.get("trace_type")
        if "serves" in payload:
            self.running[task_id] = payload["serves"]
        elif trace is None:
            self.running.pop(task_id, None)
        elif trace == "query_started":
            self.status = f"Searching for “{metrics['query']}”"
        elif trace == "extract_started":
            self.status = f"Reading {_site(payload['url'])}"
        elif trace == "extract_completed" and metrics.get("credibility", 0) >= CREDIBLE:
            for index in payload.get("answers", []):
                self.questions[index - 1].sites.add(organization(_site(payload["url"])))

    def items(self) -> list[tuple[str, ItemState]]:
        """Every line of the checklist with its state, in the order it gets done."""
        active = {index for serves in self.running.values() for index in serves}
        lines: list[tuple[str, ItemState]] = [
            (question.text, self._question_state(question, index in active))
            for index, question in enumerate(self.questions, start=1)
        ]
        if not lines:
            lines.append(("Break the question down", "working"))
        order = ("write", "audit", "done")
        reached = order.index(self.phase) if self.phase in order else -1
        steps = ["Write the report", "Check every citation"][: 1 + self.audit]
        for position, step in enumerate(steps):
            state: ItemState = (
                "done" if position < reached else "working" if position == reached else "waiting"
            )
            lines.append((step, "done" if self.phase == "done" else state))
        return lines

    def _question_state(self, question: _Question, active: bool) -> ItemState:
        if question.support >= _SITES_TO_SETTLE:
            return "done"
        if active:
            return "working"
        if question.support:
            return "half"
        return "waiting" if self.phase in ("brief", "research") else "open"


def _site(url: str) -> str:
    return normalize_host(urlsplit(url).hostname or "")

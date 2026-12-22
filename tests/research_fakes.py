"""One task's assignment over the fakes, and what its run log saw."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from shandu.agents.evidence import Assignment
from shandu.contracts import ResearchBrief, ResearchRequest, RunEvent, SubagentTask
from shandu.runtime.run_log import RunLog
from shandu.services.run_store import RunStore


def assignment(
    tmp_path,
    *,
    queries: tuple[str, ...] = ("query",),
    scholarly: bool = False,
    claimed: set[str] | None = None,
    events: list[RunEvent] | None = None,
    **request: Any,
) -> Assignment:
    request = ResearchRequest(query="q", **request)
    store = RunStore(tmp_path / "runs")
    run_id = uuid4().hex
    store.create(run_id, request, None)
    task = SubagentTask(
        task_id="task_1", focus="focus", search_queries=list(queries), scholarly=scholarly
    )
    return Assignment(
        task,
        request,
        ResearchBrief(scope="scope", sub_questions=["What is it?"]),
        RunLog(run_id, store, None if events is None else events.append),
        set() if claimed is None else claimed,
    )


def traces(events: list[RunEvent], kind: str) -> list[RunEvent]:
    return [event for event in events if event.metrics.get("trace_type") == kind]

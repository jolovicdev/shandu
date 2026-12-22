from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from inspect import isawaitable
from typing import Any

from pydantic_ai import RunUsage

from ..contracts import EventStage, RunEvent
from ..services.run_store import UNPRICED, RunStore

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[RunEvent], Any]


@dataclass(frozen=True, slots=True)
class RunLog:
    """One run's events, model spend, and fallbacks, shared by every agent on it."""

    run_id: str
    store: RunStore
    on_event: ProgressCallback | None = None
    usage: RunUsage = field(default_factory=RunUsage)
    fallback_reasons: list[str] = field(default_factory=list)
    iteration: int | None = None
    task_id: str = ""

    def scoped(self, iteration: int, task_id: str = "") -> RunLog:
        """The same log, with its events marked as this iteration's and task's."""
        return replace(self, iteration=iteration, task_id=task_id)

    async def emit(
        self,
        stage: EventStage,
        message: str,
        metrics: dict[str, Any] | None = None,
        **payload: Any,
    ) -> None:
        if self.task_id:
            message = f"Task {self.task_id} {message}"
            payload = {"task_id": self.task_id, **payload}
        event = RunEvent(
            stage=stage,
            message=message,
            iteration=self.iteration,
            metrics={**(metrics or {}), **self.spend()},
            payload=payload,
        )
        self.store.append_event(self.run_id, event)
        self.store.save_spend(self.run_id, self.usage, self.fallback_reasons)
        if self.on_event is None:
            return
        try:
            result = self.on_event(event)
            if isawaitable(result):
                await result
        except Exception:
            logger.warning("Progress callback failed on %s event", stage, exc_info=True)

    async def trace(
        self, kind: str, message: str, metrics: dict[str, Any] | None = None, **payload: Any
    ) -> None:
        """Report a step inside a task, which goes on whatever the step's outcome."""
        await self.emit("search", message, {"trace_type": kind, **(metrics or {})}, **payload)

    async def fell_back(self, step: str, message: str, reason: object, **payload: Any) -> None:
        """Report that a model call failed and a simpler answer took its place."""
        logger.warning("%s: %s", message, reason)
        self.fallback_reasons.append(f"{step}: {reason}"[:300])
        # A traced error leaves its task running; an untraced one ends it.
        metrics = {"trace_type": step} if self.task_id else {}
        await self.emit("error", message, metrics, method=step, reason=str(reason)[:300], **payload)

    def spend(self) -> dict[str, Any]:
        spend: dict[str, Any] = {}
        if self.usage.requests:
            spend["agent_model_calls"] = self.usage.requests
        if self.usage.cost is not None:
            spend["usd_spent"] = round(float(self.usage.cost), 6)
        if unpriced := self.usage.details.get(UNPRICED):
            spend["unpriced_model_calls"] = unpriced
        return spend

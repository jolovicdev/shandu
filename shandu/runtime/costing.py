from __future__ import annotations

import math
from typing import Any, TypeGuard

_TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def _is_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def collect_llm_usage(report: Any) -> dict[str, Any] | None:
    metrics = getattr(report, "metrics", None)
    if not isinstance(metrics, dict):
        return None
    collected: dict[str, Any] = {}
    usage = metrics.get("usage")
    if isinstance(usage, dict):
        for key in _TOKEN_KEYS:
            value = usage.get(key)
            if _is_number(value):
                collected[key] = value
        if (
            "total_tokens" not in collected
            and "prompt_tokens" in collected
            and "completion_tokens" in collected
        ):
            collected["total_tokens"] = (
                collected["prompt_tokens"] + collected["completion_tokens"]
            )
    cost = metrics.get("cost_usd")
    # A price table that lacks the model reports a cost of zero. Counting
    # that as a price would make a cost budget look enforced when it is not.
    if _is_number(cost) and cost > 0:
        collected["cost_usd"] = cost
    events = getattr(report, "events", None)
    if isinstance(events, list):
        completed_events = [
            event for event in events if getattr(event, "type", None) == "llm.completed"
        ]
        if len(completed_events) > 1 and collected:
            collected["llm_calls"] = len(completed_events)
            cost_events = sum(
                1
                for event in completed_events
                if _is_number((getattr(event, "payload", None) or {}).get("cost"))
                and (getattr(event, "payload", None) or {})["cost"] > 0
            )
            if cost_events:
                collected["cost_events"] = cost_events
    return collected or None


def add_usage(
    total: dict[str, Any] | None, usage: dict[str, Any] | None
) -> dict[str, Any] | None:
    if not usage:
        return total
    merged = dict(total or {})
    for key, value in usage.items():
        if key in ("llm_calls", "cost_events") or not _is_number(value):
            continue
        merged[key] = merged.get(key, 0) + value
    raw_base = (total or {}).get("llm_calls")
    base_calls = (
        int(raw_base)
        if _is_number(raw_base) and raw_base > 0
        else (1 if total else 0)
    )
    raw_calls = usage.get("llm_calls", 1)
    added_calls = int(raw_calls) if _is_number(raw_calls) and raw_calls > 0 else 1
    merged["llm_calls"] = base_calls + added_calls
    if "cost_events" in (total or {}) or "cost_events" in usage or (
        total and ("cost_usd" in total) != ("cost_usd" in usage)
    ):
        raw_base_cost = (total or {}).get("cost_events")
        base_cost = (
            int(raw_base_cost)
            if isinstance(raw_base_cost, int)
            and not isinstance(raw_base_cost, bool)
            and raw_base_cost >= 0
            else (base_calls if total and "cost_usd" in total else 0)
        )
        raw_added_cost = usage.get("cost_events")
        added_cost = (
            int(raw_added_cost)
            if isinstance(raw_added_cost, int)
            and not isinstance(raw_added_cost, bool)
            and raw_added_cost >= 0
            else (added_calls if "cost_usd" in usage else 0)
        )
        merged["cost_events"] = base_cost + added_cost
    return merged

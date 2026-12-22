from __future__ import annotations

import re
from typing import Any

_AUDIT_LABELS = {
    "supported": "supported",
    "partial": "partial",
    "unsupported": "removed",
    "unchecked": "unchecked",
}

FETCH_ERRORS: dict[str, str] = {
    "blocked_403": "blocked (403)",
    "login_required": "login required",
    "paywall": "paywalled",
    "captcha": "behind a captcha",
    "empty_content": "empty page",
    "empty_js_shell": "needs JavaScript",
    "error_page": "error page",
    "timeout": "timed out",
    "scrape_failed": "could not load",
    "pdf_parse_failed": "unreadable PDF",
    "non_text_content": "not text",
}

# Trace events that announce a query, scrape or page read. The completion
# carries the same query or URL and the result.
START_TRACES = frozenset({"query_started", "scrape_started", "extract_started"})

METRIC_LABELS: dict[str, str] = {
    "sub_questions": "sub-questions",
    "tasks": "subagents",
    "hits": "results",
    "candidates": "candidates",
    "url_count": "pages to read",
    "scraped": "pages read",
    "evidence": "evidence",
    "citations": "sources",
    "report_words": "words",
}


def audit_summary(counts: object) -> str:
    """Citation audit counts as "36 supported · 2 removed"; empty without an audit."""
    if not isinstance(counts, dict):
        return ""
    return " · ".join(
        f"{counts[key]} {label}" for key, label in _AUDIT_LABELS.items() if counts.get(key)
    )


def format_cost(amount: float, partial: object = False) -> str:
    """Dollars, with a "+" when some model calls reported no price."""
    return (f"${amount:.2f}" if amount >= 1 else f"${amount:.4f}") + ("+" if partial else "")


def metric_text(metrics: dict[str, Any], citations_label: str = "sources") -> str:
    return " · ".join(
        f"{citations_label if key == 'citations' else label} {metrics[key]}"
        for key, label in METRIC_LABELS.items()
        if key in metrics
    )


def event_reason(payload: dict[str, Any], limit: int = 160) -> str:
    raw = " ".join(str(payload.get("error") or payload.get("reason") or "").split())
    fetch_error = str(payload.get("fetch_error") or "").strip()
    reason = raw or FETCH_ERRORS.get(fetch_error, fetch_error.replace("_", " "))
    if len(reason) > limit:
        return reason[: limit - 1] + "…"
    return reason


def rewrite_task_label(message: str, task_id: str, label: str) -> str:
    if not task_id or not label or task_id not in message:
        return message
    escaped = re.escape(task_id)
    updated, replaced = re.subn(
        rf"\bTask {escaped}(?!\w)", lambda _: label, message, count=1
    )
    if replaced:
        return updated
    return re.sub(rf"(?<!\w){escaped}(?!\w)", lambda _: label, message, count=1)

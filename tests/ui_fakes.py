"""One offline research run for the views that follow a run's events.

Three sub-questions end three ways: two independent sites settle the first,
two pages of one organisation leave the second half settled, and pages too
weak to count leave the third open.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from cli_fakes import script_engine
from fakes import BRIEF, EXTRACTION, PLAN, TASK, FakeScraper, hit, page

from shandu.contracts import ResearchRequest, ResearchRunResult, RunEvent
from shandu.engine import ShanduEngine

QUERY = "Does it hold?"
LABELS = ["Two sites", "One organisation", "Weak sites"]
QUOTE = "the quoted words of this page"
REPORT = "# What holds\n\n## Summary\n\nOne [1].\n\n## Detail\n\nTwo [2].\n\n## Limits\n\nThree [3]."

_PAGES = {
    "two sites": ["https://alpha.org/1", "https://beta.org/1"],
    "one organisation": ["https://a.gamma.org/2", "https://b.gamma.org/2"],
    "weak sites": ["https://forum.net/3", "https://board.net/3"],
}
_CLAIMS = {
    "alpha.org": "Rust compiles ahead of time",
    "beta.org": "Penguins cannot fly anywhere",
    "a.gamma.org": "Basalt forms from lava",
    "b.gamma.org": "Violins have four strings",
    "forum.net": "Honey rarely ever spoils",
    "board.net": "Octopuses keep three hearts",
}


class Quoting(FakeScraper):
    async def scrape_many(self, urls):
        return [page(url, QUOTE) for url in urls], 0


def brief(labels: list[str]) -> dict[str, Any]:
    questions = [{"question": f"{label}?", "label": label} for label in labels]
    return {**BRIEF, "sub_questions": questions}


def plan(*queries: str) -> dict[str, Any]:
    """One task per query, serving the sub-question of the same position."""
    tasks = [
        {**TASK, "task_id": f"task_{n}", "focus": q, "search_queries": [q], "sub_questions": [n]}
        for n, q in enumerate(queries, start=1)
    ]
    return {**PLAN, "subagent_tasks": tasks}


def _extract(payload: dict[str, Any]) -> dict[str, Any]:
    host, number = payload["url"].split("/")[2], int(payload["url"].rsplit("/", 1)[1])
    source_class = "community" if number == 3 else "primary"
    claim = {"statement": _CLAIMS[host], "quote": QUOTE, "sub_question": number}
    return {**EXTRACTION, "source_class": source_class, "claims": [claim]}


def script_research(
    monkeypatch, *, scraper: FakeScraper | None = None, **scripts: Any
) -> SimpleNamespace:
    """Put the scripted run behind ``ShanduEngine.from_config``."""
    scripts = {
        "brief_writer": brief(LABELS),
        "planner": plan(*_PAGES),
        "extractor": _extract,
        "reporter": REPORT,
        **scripts,
    }
    fake = script_engine(monkeypatch, scraper=scraper or Quoting(), **scripts)
    fake.search.by_query = {query: [hit(url) for url in urls] for query, urls in _PAGES.items()}
    return fake


def research(**request: Any) -> tuple[list[RunEvent], ResearchRunResult]:
    """Run what ``script_research`` set up and keep every event."""
    events: list[RunEvent] = []
    engine = ShanduEngine.from_config()
    try:
        fields = {"query": QUERY, "max_iterations": 1, **request}
        result = engine.run_sync(ResearchRequest(**fields), events.append)
    finally:
        engine.close()
    return events, result

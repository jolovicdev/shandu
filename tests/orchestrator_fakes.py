"""The orchestrator over the fakes, with the plans, pages, and failures its tests script."""

from __future__ import annotations

import asyncio

from fakes import (
    PLAN,
    TASK,
    FakeScraper,
    FakeSearch,
    hit,
)
from pydantic_ai.exceptions import (
    ModelAuthenticationError,
    ModelHTTPError,
    ModelQuotaExceededError,
)

from shandu.agents.agentic import AgenticResearcher
from shandu.agents.auditor import CitationAuditor
from shandu.agents.lead import LeadAgent
from shandu.agents.pipeline import PipelineResearcher
from shandu.contracts import ResearchRequest
from shandu.orchestrator import Orchestrator
from shandu.services.run_store import RunStore

# What a provider raises for a bad key, an empty account, and a passing outage.
BAD_KEY = ModelHTTPError.for_category(
    ModelAuthenticationError, status_code=401, model_name="m", body={"message": "bad key"}
)
NO_CREDIT = ModelHTTPError.for_category(
    ModelQuotaExceededError, status_code=402, model_name="m", body={"message": "no balance"}
)
OUTAGE = ModelHTTPError(500, "m", {"message": "upstream down"})


def orchestrator(tmp_path, runtime, web=None, papers=None, scraper=None) -> Orchestrator:
    services = (
        web or FakeSearch([hit("https://example.com/a")]),
        papers or FakeSearch(),
        scraper or FakeScraper(),
    )
    return Orchestrator(
        lead=LeadAgent(runtime),
        researchers={
            "pipeline": PipelineResearcher(runtime, *services),
            "agentic": AgenticResearcher(runtime, *services),
        },
        auditor=CitationAuditor(runtime),
        store=RunStore(tmp_path / "runs"),
        runtime=runtime,
    )


def run(tmp_path, runtime, on_event=None, web=None, scraper=None, **request):
    request = {"query": "q", "max_iterations": 1, **request}
    return asyncio.run(
        orchestrator(tmp_path, runtime, web=web, scraper=scraper).run(
            ResearchRequest(**request), on_event
        )
    )


def only_run(tmp_path):
    store = RunStore(tmp_path / "runs")
    (summary,) = store.list_runs()
    return store, summary.run_id


def planned(*queries: str, **fields) -> dict:
    """A plan with one task per query."""
    tasks = [
        {**TASK, "task_id": f"task_{number}", "focus": query, "search_queries": [query]}
        for number, query in enumerate(queries, start=1)
    ]
    return {**PLAN, "subagent_tasks": tasks, **fields}


def web_for(**urls: str) -> FakeSearch:
    """A search engine with one page per query."""
    return FakeSearch(**{query: [hit(url)] for query, url in urls.items()})


def plan_for_iteration(payload: dict) -> dict:
    return planned(f"query {payload['iteration']}")


def new_pages(iterations: int, per_iteration: int = 1) -> FakeSearch:
    """A search engine with pages for ``plan_for_iteration`` that each
    iteration has not read, every page on its own site."""
    return FakeSearch(
        **{
            f"query {n}": [hit(f"https://site{n}{i}.org/{n}") for i in range(per_iteration)]
            for n in range(1, iterations + 1)
        }
    )

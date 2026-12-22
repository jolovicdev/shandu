"""The real agents and runtime over scripted model replies and canned pages."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextvars import ContextVar
from decimal import Decimal
from typing import Any

from pydantic_ai import RequestUsage
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from shandu.runtime.models import ModelRuntime, RuntimeSettings
from shandu.services.scrape import ScrapedPage, canonicalize_url
from shandu.services.search import SearchHit

# A string is a text reply, a dict fills the agent's output schema, a list of
# parts is sent as is, and an exception is what the provider raises.
Reply = str | dict[str, Any] | list[Any] | Exception
Script = Reply | list[Reply] | Callable[[dict[str, Any]], Reply]

BRIEF = {
    "scope": "scope",
    "sub_questions": [{"question": "What is it?", "label": "What it is"}],
    "time_window": None,
    "region": None,
    "source_types": [],
    "deliverable": "a direct answer",
}
TASK = {
    "task_id": "task_1",
    "focus": "focus",
    "search_queries": ["query"],
    "expected_output": "numbers",
    "sub_questions": [1],
    "scholarly": False,
}
PLAN = {"goals": [], "subagent_tasks": [TASK], "continue_loop": True, "stop_reason": None}
SYNTHESIS = {
    "summary": "summary",
    "key_findings": ["finding"],
    "open_questions": [],
    "continue_loop": True,
    "stop_reason": None,
    "coverage_score": 0.8,
    "open_question_severity": 0.1,
    "contradiction_count": 0,
    "recency_score": 0.9,
    "open_sub_questions": [],
}
EXTRACTION = {
    "snippet": "snippet",
    "extracted_text": "extracted",
    "confidence": 0.9,
    "source_class": "primary",
    "authorship": "named",
    "is_promotional": False,
    "self_published": False,
    "summarizes_inaccessible_source": False,
    "claims": [],
}
REPORT = "# Report\n\nThe claim holds [1]."


def supported_audit(payload: dict[str, Any]) -> dict[str, Any]:
    return audit_with("supported", payload)


def audit_with(verdict: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "units": [
            {
                "unit_id": unit["unit_id"],
                "markers": [
                    {"citation_id": number, "verdict": verdict} for number in unit["citation_ids"]
                ],
            }
            for unit in payload["units"]
        ]
    }


_DEFAULTS: dict[str, Script] = {
    "brief_writer": BRIEF,
    "clarifier": {"questions": []},
    "planner": PLAN,
    "synthesizer": SYNTHESIS,
    "extractor": EXTRACTION,
    "selector": {"ranked_ids": []},
    "researcher": "A memo.",
    "reporter": REPORT,
    "auditor": supported_audit,
    "quick_answer": "# Answer\n\nYes [1].",
}


def prompt_payload(prompt: str) -> dict[str, Any]:
    """The JSON a prompt carries after its instructions."""
    _, separator, payload = prompt.partition("Input JSON:\n")
    return json.loads(payload) if separator else {"prompt": prompt}


class ScriptedRuntime(ModelRuntime):
    """Runs the real agents; each agent's model answers from its script.

    A script is keyed by agent name. A list is consumed one reply per model
    request and its last reply repeats; a callable gets the prompt's payload.
    ``calls`` records (agent name, payload) for every agent run, ``requests``
    the agent name of every model request.
    """

    def __init__(self, *, cost: str | None = None, **scripts: Script) -> None:
        super().__init__(RuntimeSettings(model="test:model", temperature=0.2, max_tokens=1000))
        self.scripts = {**_DEFAULTS, **scripts}
        self.cost = Decimal(cost) if cost else None
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.requests: list[str] = []
        self._running: ContextVar[tuple[str, dict[str, Any]]] = ContextVar("running")
        self._model = FunctionModel(self._respond)

    def payloads(self, agent: str) -> list[dict[str, Any]]:
        return [payload for name, payload in self.calls if name == agent]

    def model_for(self, role):
        del role
        return self._model

    async def call(self, agent, prompt, **options):
        call = (agent.name, prompt_payload(prompt))
        self.calls.append(call)
        token = self._running.set(call)
        try:
            return await super().call(agent, prompt, **options)
        finally:
            self._running.reset(token)

    async def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        name, payload = self._running.get()
        self.requests.append(name)
        script = self.scripts[name]
        if isinstance(script, list):
            reply = script[0] if len(script) == 1 else script.pop(0)
        else:
            reply = script(payload) if callable(script) else script
        if isinstance(reply, Exception):
            raise reply
        parts: list[Any]
        if isinstance(reply, str):
            parts = [TextPart(reply)]
        elif isinstance(reply, dict):
            parts = [ToolCallPart(info.output_tools[0].name, reply)]
        else:
            parts = reply
        return ModelResponse(
            parts=parts,
            usage=RequestUsage(input_tokens=100, output_tokens=10, cost=self.cost),
        )


class FakeSearch:
    """Canned hits per query; a query not listed gets ``hits``."""

    def __init__(self, hits: list[SearchHit] | None = None, **by_query: list[SearchHit]) -> None:
        self.hits = hits or []
        self.by_query = by_query
        self.errors: dict[str, str] = {}
        self.queries: list[str] = []

    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        self.queries.append(query)
        return self.by_query.get(query, self.hits)[:max_results]

    def last_error_for(self, query: str, max_results: int) -> str | None:
        del max_results
        return self.errors.get(query)

    async def aclose(self) -> None:
        pass


class FakeScraper:
    """Serves ``pages`` by canonical URL; any other URL is a page of plain text."""

    def __init__(self, *pages: ScrapedPage) -> None:
        self.pages = {page.requested_url: page for page in pages}
        self.batches: list[list[str]] = []

    async def scrape(self, url: str) -> ScrapedPage:
        return (await self.scrape_many([url]))[0][0]

    async def scrape_many(self, urls: list[str]) -> tuple[list[ScrapedPage], int]:
        self.batches.append(urls)
        pages = [self.pages.get(url) or page(url) for url in map(canonicalize_url, urls)]
        return pages, sum(page.fetch_error is not None for page in pages)

    async def aclose(self) -> None:
        pass


def hit(url: str, title: str = "Title", snippet: str = "Snippet", **fields: Any) -> SearchHit:
    return SearchHit(query=fields.pop("query", "query"), url=url, title=title, snippet=snippet, **fields)


def page(url: str, text: str = "Page text.", **fields: Any) -> ScrapedPage:
    url = canonicalize_url(url)
    defaults = {"requested_url": url, "url": url, "title": "Title", "domain": url.split("/")[2]}
    return ScrapedPage(text=text, **{**defaults, **fields})

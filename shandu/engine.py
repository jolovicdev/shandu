from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Self

from pydantic_ai import RunUsage

from .agents.agentic import AgenticResearcher
from .agents.auditor import CitationAuditor
from .agents.lead import LeadAgent
from .agents.pipeline import PipelineResearcher
from .contracts import AISearchResult, DetailLevel, ResearchRequest, ResearchRunResult, RunEvent
from .orchestrator import Orchestrator
from .runtime import ModelRuntime, get_async_runner
from .runtime.gather import close_all
from .runtime.run_log import ProgressCallback
from .services.ai_search import AISearchService
from .services.run_store import RunStore, RunSummary, default_run_store
from .services.scholarly import ScholarlySearchService
from .services.scrape import ScrapeService
from .services.search import SearchService


class ShanduEngine:
    """Shandu's public API. Close it when done: it holds HTTP sessions."""

    def __init__(self, runtime: ModelRuntime, store: RunStore) -> None:
        web, papers, scraper = SearchService(), ScholarlySearchService(), ScrapeService()
        self._closables = (web, papers, scraper, runtime)
        self._store = store
        self._lead = LeadAgent(runtime)
        self._orchestrator = Orchestrator(
            lead=self._lead,
            researchers={
                "pipeline": PipelineResearcher(runtime, web, papers, scraper),
                "agentic": AgenticResearcher(runtime, web, papers, scraper),
            },
            auditor=CitationAuditor(runtime),
            store=store,
            runtime=runtime,
        )
        self._ai_search = AISearchService(runtime, web, scraper)

    @classmethod
    def from_config(cls, writer_model: str | None = None) -> Self:
        return cls(ModelRuntime.from_config(writer_model), default_run_store())

    async def run(
        self, request: ResearchRequest, progress_callback: ProgressCallback | None = None
    ) -> ResearchRunResult:
        return await self._orchestrator.run(request, progress_callback)

    def run_sync(
        self, request: ResearchRequest, progress_callback: ProgressCallback | None = None
    ) -> ResearchRunResult:
        return get_async_runner().run(self.run(request, progress_callback))

    async def stream(self, request: ResearchRequest) -> AsyncIterator[RunEvent]:
        """The run's events as they happen; a failed run raises after the last one."""
        queue: asyncio.Queue[RunEvent | None] = asyncio.Queue()
        run = asyncio.create_task(self.run(request, queue.put))
        run.add_done_callback(lambda _: queue.put_nowait(None))
        try:
            while (event := await queue.get()) is not None:
                yield event
            await run
        finally:
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)

    async def resume(
        self, run_id: str, progress_callback: ProgressCallback | None = None
    ) -> ResearchRunResult:
        """Continue a stopped or failed run after its last completed iteration."""
        return await self._orchestrator.resume(run_id, progress_callback)

    async def rewrite_report(
        self,
        run_id: str,
        overrides: dict[str, Any] | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> ResearchRunResult:
        """Write a run's report again from its stored evidence."""
        return await self._orchestrator.rewrite_report(run_id, overrides, progress_callback)

    async def clarifying_questions(self, query: str) -> list[str]:
        return await self._lead.clarifying_questions(query, RunUsage())

    async def ai_search(
        self,
        query: str,
        max_results: int = 8,
        max_pages: int = 3,
        detail_level: DetailLevel = "standard",
    ) -> AISearchResult:
        return await self._ai_search.search(query, max_results, max_pages, detail_level)

    def ai_search_sync(
        self,
        query: str,
        max_results: int = 8,
        max_pages: int = 3,
        detail_level: DetailLevel = "standard",
    ) -> AISearchResult:
        return get_async_runner().run(self.ai_search(query, max_results, max_pages, detail_level))

    def list_runs(self) -> list[RunSummary]:
        return self._store.list_runs()

    def load_run(self, run_id: str) -> ResearchRunResult:
        return self._store.load_result(run_id)

    def delete_run(self, run_id: str) -> None:
        self._store.delete(run_id)

    def report_path(self, run_id: str) -> Path:
        return self._store.report_path(run_id)

    def inspect_run(self, run_id: str) -> dict[str, Any]:
        """A stored run's request, settings, status, stats, and events."""
        stored = self._store.load(run_id)
        return {
            "run_id": run_id,
            "status": stored.status.get("status", "unknown"),
            "created_at": stored.status.get("created_at", ""),
            "updated_at": stored.status.get("updated_at", ""),
            "error": stored.status.get("error"),
            "request": stored.request.model_dump(mode="json"),
            "settings": self._store.settings(run_id),
            "run_stats": self._store.run_stats(run_id),
            "events": self._store.events(run_id),
        }

    async def aclose(self) -> None:
        await close_all(closable.aclose for closable in self._closables)

    def close(self) -> None:
        get_async_runner().run(self.aclose())

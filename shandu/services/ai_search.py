from __future__ import annotations

from datetime import date
from typing import Any
from urllib.parse import urlsplit

from pydantic_ai import Agent, RunUsage

from ..contracts import AISearchResult, AISearchSource, CitationEntry, DetailLevel
from ..prompts import AISEARCH_INSTRUCTIONS, aisearch_job
from ..runtime.models import ModelCallError, ModelRuntime
from .report import render_report
from .scrape import ScrapeService, canonicalize_url
from .normalize import normalize_host
from .search import SearchHit, SearchService

MAX_RESULTS = 20
MAX_PAGES = 10
# What the pages read share between them in the prompt.
_PAGE_CHARS = 60_000
_WORD_CEILINGS: dict[DetailLevel, int] = {"concise": 200, "standard": 500, "high": 1000}

_answerer = Agent(name="quick_answer", instructions=AISEARCH_INSTRUCTIONS)


class AISearchService:
    """Answers a question from one search and the pages behind its top hits."""

    def __init__(
        self, runtime: ModelRuntime, search_service: SearchService, scrape_service: ScrapeService
    ) -> None:
        self._runtime = runtime
        self._search = search_service
        self._scrape = scrape_service

    async def search(
        self,
        query: str,
        max_results: int = 8,
        max_pages: int = 3,
        detail_level: DetailLevel = "standard",
    ) -> AISearchResult:
        max_results = max(1, min(MAX_RESULTS, max_results))
        max_pages = max(1, min(MAX_PAGES, max_pages))
        hits: dict[str, SearchHit] = {}
        for hit in await self._search.search(query, max_results):
            if url := canonicalize_url(hit.url):
                hits.setdefault(url, hit)
        if not hits:
            error = self._search.last_error_for(query, max_results)
            return AISearchResult(
                query=query,
                answer_markdown=f"# {query}\n\nThe search returned no results.",
                run_stats={"search_error": error} if error else {},
            )
        pages, _ = await self._scrape.scrape_many(list(hits)[:max_pages])
        texts = {page.requested_url: page.text for page in pages if page.fetch_error is None}
        sources = [
            AISearchSource(
                title=hit.title,
                url=hit.url,
                snippet=hit.snippet,
                text_excerpt=texts.get(key, "")[: _PAGE_CHARS // max(1, len(texts))],
            )
            for key, hit in hits.items()
        ]

        usage = RunUsage()
        stats: dict[str, Any] = {"scraped_pages": len(texts)}
        try:
            answer = await self._runtime.call(
                _answerer,
                aisearch_job(
                    {
                        "query": query,
                        "today": date.today().isoformat(),
                        "sources": [
                            {"citation_id": number, **source.model_dump()}
                            for number, source in enumerate(sources, start=1)
                        ],
                    },
                    _WORD_CEILINGS[detail_level],
                ),
                role="writer",
                usage=usage,
            )
        except ModelCallError as exc:
            stats["fallback_reason"] = str(exc)
            answer = _snippets(query, list(hits.values()))
        report = render_report(answer, _ledger(sources))
        by_url = {source.url: source for source in sources}
        stats["llm_tokens"] = usage.total_tokens
        if usage.cost is not None:
            stats["usd_spent"] = round(float(usage.cost), 6)
        return AISearchResult(
            query=query,
            answer_markdown=report.markdown,
            # In the order the answer numbers them.
            sources=[by_url[entry.url] for entry in report.citations],
            run_stats=stats,
        )


def _ledger(sources: list[AISearchSource]) -> list[CitationEntry]:
    today = date.today().isoformat()
    return [
        CitationEntry(
            citation_id=number,
            url=source.url,
            title=source.title,
            publisher=normalize_host(urlsplit(source.url).hostname or ""),
            accessed_at=today,
        )
        for number, source in enumerate(sources, start=1)
    ]


def _snippets(query: str, hits: list[SearchHit]) -> str:
    lines = [f"# {query}", "", "The model call failed; these are the search results.", ""]
    lines += [f"- {hit.snippet or hit.title} [{number}]" for number, hit in enumerate(hits, 1)]
    return "\n".join(lines)

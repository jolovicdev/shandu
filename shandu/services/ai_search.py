from __future__ import annotations

import logging

from blackgeorge import Job, Worker

from ..contracts import AISearchResult, AISearchSource
from ..interfaces import DetailLevel, RuntimeExecutionLike, ScrapeServiceLike, SearchServiceLike
from ..prompts import aisearch_expected_output, aisearch_instructions, aisearch_job
from ..runtime.calls import ProviderRejectedError, report_failure_reason, writer_call
from ..runtime.costing import collect_llm_usage
from .scrape.service import canonicalize_url

logger = logging.getLogger(__name__)


class AISearchService:
    def __init__(
        self,
        runtime: RuntimeExecutionLike,
        search_service: SearchServiceLike,
        scrape_service: ScrapeServiceLike,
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
        effective_max_results = max(1, min(max_results, 20))
        hits = await self._search.search(query, max_results=effective_max_results)
        unique_hits = []
        seen_keys: set[str] = set()
        for hit in hits:
            key = canonicalize_url(hit.url) or hit.url
            if key in seen_keys:
                continue
            seen_keys.add(key)
            unique_hits.append((key, hit))

        if not unique_hits:
            empty_stats: dict[str, object] = {"sources": 0, "scraped_pages": 0}
            error_for = getattr(self._search, "last_error_for", None)
            search_error = (
                error_for(query, effective_max_results)
                if callable(error_for)
                else getattr(self._search, "last_error", None)
            )
            if search_error:
                empty_stats["search_error"] = search_error
            return AISearchResult(
                query=query,
                answer_markdown=f"# {query}\n\nNo search results were returned for this query.",
                sources=[],
                run_stats=empty_stats,
            )

        urls = [hit.url for _, hit in unique_hits[: max(1, min(max_pages, 10))]]
        scraped_pages, scrape_missed = await self._scrape.scrape_many(urls)
        scraped_by_url = {page.requested_url: page for page in scraped_pages}

        sources: list[AISearchSource] = []
        for key, hit in unique_hits:
            page = scraped_by_url.get(key) or scraped_by_url.get(hit.url)
            excerpt = ""
            if page is not None and page.fetch_error is None:
                excerpt = page.text[:1400].strip()
            snippet = hit.snippet.strip() if hit.snippet.strip() else excerpt[:300]
            sources.append(
                AISearchSource(
                    title=hit.title.strip() or hit.url,
                    url=hit.url,
                    snippet=snippet,
                    text_excerpt=excerpt,
                )
            )

        min_words = self._word_target(detail_level)
        payload = {
            "query": query,
            "detail_level": detail_level,
            "sources": [source.model_dump(mode="json") for source in sources],
        }
        worker = Worker(
            name="AISearchAnalyst",
            model=self._runtime.settings.model,
            instructions=aisearch_instructions(),
        )
        job = Job(
            input=aisearch_job(payload, min_words),
            expected_output=aisearch_expected_output(),
        )
        llm_usage = None
        successful_pages = max(0, len(scraped_pages) - scrape_missed)
        try:
            report = await writer_call(self._runtime, worker, job)
            llm_usage = collect_llm_usage(report)
            content = getattr(report, "content", None)
            if report.status == "completed" and isinstance(content, str) and content.strip():
                answer_stats: dict[str, object] = {
                    "sources": len(sources),
                    "scraped_pages": successful_pages,
                    "scrape_missed": scrape_missed,
                }
                if llm_usage:
                    answer_stats["llm_usage"] = llm_usage
                return AISearchResult(
                    query=query,
                    answer_markdown=content.strip(),
                    sources=sources,
                    run_stats=answer_stats,
                )
            reason = report_failure_reason(report)
            logger.warning("AI search call did not complete: %s", reason)
        except ProviderRejectedError:
            raise
        except Exception:
            reason = "aisearch raised before completing"
            logger.warning("AI search call failed", exc_info=True)

        fallback_lines = [f"# {query}", "", "## Answer", ""]
        for idx, source in enumerate(sources[:8], start=1):
            snippet = source.snippet or source.text_excerpt[:260]
            if not snippet:
                continue
            fallback_lines.append(f"{snippet} [{idx}]")
            fallback_lines.append("")
        fallback_lines.extend(["## Sources", ""])
        for idx, source in enumerate(sources, start=1):
            fallback_lines.append(f"- [{idx}] {source.title} - {source.url}")
        fallback_stats: dict[str, object] = {
            "sources": len(sources),
            "scraped_pages": successful_pages,
            "scrape_missed": scrape_missed,
            "fallback_reason": reason,
        }
        if llm_usage:
            fallback_stats["llm_usage"] = llm_usage
        return AISearchResult(
            query=query,
            answer_markdown="\n".join(fallback_lines).strip(),
            sources=sources,
            run_stats=fallback_stats,
        )

    @staticmethod
    def _word_target(detail_level: DetailLevel) -> int:
        if detail_level == "concise":
            return 700
        if detail_level == "standard":
            return 1300
        return 2000

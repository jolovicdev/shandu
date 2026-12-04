from __future__ import annotations

import asyncio
import json
import logging
from datetime import date
from typing import Any

from blackgeorge import Job, Worker
from blackgeorge.tools import Tool, tool

from ..contracts import EvidenceRecord, ResearchBrief, ResearchRequest, SubagentTask
from ..interfaces import SearchServiceLike, SearchSubagentLike
from ..prompts import researcher_instructions, researcher_job
from ..runtime.calls import ProviderRejectedError, report_failure_reason, researcher_call
from ..runtime.costing import collect_llm_usage
from ..runtime.roles import role_model
from .search_subagent import (
    SearchSubagent,
    SearchTraceCallback,
    _dated_before,
)

logger = logging.getLogger(__name__)

_BUDGET_SPENT = "Budget spent. Stop calling tools and write your memo."
# Searches and reads are budgeted apart. A reply that only says "stop" when one
# runs out makes the model abandon the other, so it names what is left.
_SEARCHES_SPENT = (
    "Search budget spent. You can still read {reads} pages: read the best "
    "results you have, then write your memo."
)
_READS_SPENT = (
    "Read budget spent. You can still run {searches} searches, or write your memo."
)
# The researcher sees the extractor's evidence, not the raw page, which keeps
# a dozen reads inside the loop's context.
_EVIDENCE_CHARS_FOR_MODEL = 4000
_LINKS_FOR_MODEL = 15


class ResearcherAgent(SearchSubagent):
    """Runs one task as a tool loop instead of a fixed search-then-read pass.

    The model searches, reads, follows links toward primary sources, and
    stops when the task is covered. Every page it reads goes through the same
    extraction and source scoring as the pipeline, so evidence records and
    trace events keep their shape. The step budget lives in the tools: the
    desk fails a job that exceeds its own tool-call limit, while a tool that
    reports the budget spent lets the model finish with a memo.
    """

    async def execute_task(
        self,
        run_scope: str,
        task: SubagentTask,
        request: ResearchRequest,
        progress_callback: SearchTraceCallback | None = None,
        extracted_urls: set[str] | None = None,
        brief: ResearchBrief | None = None,
    ) -> list[EvidenceRecord]:
        del run_scope
        evidence: list[EvidenceRecord] = []
        claimed = extracted_urls if extracted_urls is not None else set()
        hits_by_url: dict[str, dict[str, str]] = {}
        replies: dict[str, str] = {}
        known = {self._canonicalize_url(url) or url for url in extracted_urls or ()}
        budget = {"searches": request.max_searches_per_task, "reads": request.max_pages_per_task}
        provider_error: ProviderRejectedError | None = None

        async def run_search(service: SearchServiceLike, query: str, source: str) -> str:
            if provider_error is not None:
                return "Provider rejected the model call. Stop calling tools."
            if budget["searches"] <= 0:
                return _SEARCHES_SPENT.format(**budget) if budget["reads"] > 0 else _BUDGET_SPENT
            budget["searches"] -= 1
            # A paper query carries every included site, so it runs once.
            scoped = (
                self._scoped_queries([query], request)
                if source == "web"
                else [self._paper_query(query, request)]
            )
            outcomes = await asyncio.gather(
                *(
                    self._traced_search(
                        service, search_query, source, task, request, progress_callback
                    )
                    for search_query in scoped
                )
            )
            found: list[dict[str, Any]] = []
            for search_query, (hits, _) in zip(scoped, outcomes):
                for hit in hits:
                    hit_key = self._canonicalize_url(hit.url) or hit.url
                    hits_by_url.setdefault(
                        hit_key,
                        {
                            "title": hit.title,
                            "snippet": hit.snippet,
                            "query": search_query,
                        },
                    )
                    found.append(
                        {
                            "url": hit.url,
                            "title": hit.title,
                            "snippet": hit.snippet[:300],
                            "published_at": getattr(hit, "published_at", None),
                        }
                    )
            errors = [error for _, error in outcomes if error]
            if errors and not found:
                return f"Search failed: {errors[-1]}"
            return json.dumps(found, ensure_ascii=False)

        @tool()
        async def web_search(query: str) -> str:
            """Search the web. Returns hits with url, title, snippet, and date."""
            return await run_search(self._search, query, "web")

        @tool()
        async def read_page(url: str) -> str:
            """Read a page. Returns task evidence, source credibility, and outbound links."""
            nonlocal provider_error
            if provider_error is not None:
                return "Provider rejected the model call. Stop calling tools."
            canonical = self._canonicalize_url(url)
            if not canonical:
                return "Invalid URL; choose an http or https URL."
            if canonical in replies:
                return replies[canonical]
            if canonical in known or canonical in claimed:
                return (
                    "Already read in this run; its evidence reaches the report. "
                    "Choose another source."
                )
            if not self._in_scope(canonical, None, request):
                return "Outside the allowed domains; choose another source."
            if budget["reads"] <= 0:
                return _READS_SPENT.format(**budget) if budget["searches"] > 0 else _BUDGET_SPENT
            budget["reads"] -= 1
            claimed.add(canonical)
            await self._emit_trace(
                progress_callback,
                "scrape_started",
                {"task_id": task.task_id, "url_count": 1, "urls": [canonical]},
            )
            pages, _ = await self._scrape.scrape_many([canonical])
            page = pages[0] if pages else None
            final_canonical = (
                (self._canonicalize_url(page.url) or page.url) if page is not None else canonical
            )
            already_read = (
                page is not None
                and page.fetch_error is None
                and final_canonical != canonical
                and (
                    final_canonical in replies
                    or final_canonical in known
                    or final_canonical in claimed
                )
            )
            out_of_scope = (
                page is not None
                and page.fetch_error is None
                and not self._in_scope(page.url, None, request)
            )
            too_old = (
                page is not None
                and page.fetch_error is None
                and request.since is not None
                and _dated_before(page.published_at, request.since)
            )
            readable = (
                page is not None
                and page.fetch_error is None
                and not too_old
                and not out_of_scope
                and not already_read
            )
            await self._emit_trace(
                progress_callback,
                "scrape_completed",
                {
                    "task_id": task.task_id,
                    "scraped": 1 if readable else 0,
                    "missed": 0 if page is not None and page.fetch_error is None else 1,
                    "dated_before_since": 1 if too_old else 0,
                    "urls": [page.url] if readable and page is not None else [],
                },
            )
            if page is None or page.fetch_error is not None:
                claimed.discard(canonical)
                reply = f"Could not read the page ({page.fetch_error if page else 'scrape_failed'})."
            elif out_of_scope:
                claimed.discard(canonical)
                reply = "Redirected outside the allowed domains; choose another source."
            elif already_read:
                claimed.discard(canonical)
                reply = replies.get(
                    final_canonical,
                    "Already read in this run; its evidence reaches the report. "
                    "Choose another source.",
                )
            elif too_old:
                claimed.discard(canonical)
                reply = "The page is dated before the research cutoff; choose another source."
            else:
                claimed.add(final_canonical)
                hit_info = (
                    hits_by_url.get(canonical)
                    or hits_by_url.get(final_canonical)
                    or hits_by_url.get(url)
                )
                try:
                    record = await self._page_evidence(
                        task, page, hit_info, progress_callback, brief
                    )
                except ProviderRejectedError as exc:
                    claimed.discard(canonical)
                    claimed.discard(final_canonical)
                    provider_error = exc
                    return "Provider rejected the model call. Stop calling tools."
                except BaseException:
                    claimed.discard(canonical)
                    claimed.discard(final_canonical)
                    raise
                evidence.append(record)
                reply = json.dumps(
                    {
                        "url": page.url,
                        "title": page.title,
                        "published_at": page.published_at,
                        "source_class": record.source_class,
                        "credibility": record.credibility_score,
                        "evidence": record.extracted_text[:_EVIDENCE_CHARS_FOR_MODEL],
                        "links": [
                            {"url": link.url, "text": link.text}
                            for link in getattr(page, "links", [])[:_LINKS_FOR_MODEL]
                        ],
                    },
                    ensure_ascii=False,
                )
                replies[final_canonical] = reply
            replies[canonical] = reply
            return reply

        tools: list[Tool] = [web_search, read_page]
        scholarly = self._scholarly
        if scholarly is not None:

            @tool()
            async def search_papers(query: str) -> str:
                """Search arXiv, OpenAlex, and PubMed for papers and preprints."""
                return await run_search(scholarly, query, "scholarly")

            tools.append(search_papers)
        worker = Worker(
            name="Researcher",
            model=role_model(self._runtime.settings, "researcher"),
            tools=tools,
            instructions=researcher_instructions(),
        )
        job = Job(
            input=researcher_job(
                {
                    "task_focus": task.focus,
                    "expected_output": task.expected_output,
                    "suggested_queries": task.search_queries,
                    "papers_likely": task.scholarly,
                    "budget": dict(budget),
                    "since": request.since.isoformat() if request.since else None,
                    "include_domains": request.include_domains,
                    "exclude_domains": request.exclude_domains,
                    "today": date.today().isoformat(),
                }
            ),
            # The memo is prose, so it stays plain text: DeepSeek in thinking
            # mode rejects the forced tool_choice that structured retries send.
            expected_output="A findings memo in markdown.",
        )
        memo = ""
        failure: str | None = None
        llm_usage: dict[str, Any] | None = None
        try:
            report = await researcher_call(self._runtime, worker, job)
            if provider_error is not None:
                raise provider_error
            llm_usage = collect_llm_usage(report)
            content = getattr(report, "content", None)
            if report.status == "completed" and isinstance(content, str) and content.strip():
                memo = content.strip()
            else:
                failure = report_failure_reason(report)
                logger.warning("Researcher did not finish %s: %s", task.task_id, failure)
        except ProviderRejectedError:
            raise
        except TimeoutError:
            if provider_error is not None:
                raise provider_error from None
            failure = "researcher loop timed out"
            logger.warning("Researcher loop timed out on %s", task.task_id)
        except Exception as exc:
            if provider_error is not None:
                raise provider_error from exc
            failure = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("Researcher failed on %s", task.task_id, exc_info=True)
        # The pages read before the loop stopped still count as evidence; the
        # run records that this task ended without its memo.
        if failure is not None:
            await self._emit_trace(
                progress_callback,
                "researcher_failed",
                {"task_id": task.task_id, "reason": failure},
            )

        memo_payload: dict[str, Any] = {
            "task_id": task.task_id,
            "focus": task.focus,
            "memo": memo,
            "searches": request.max_searches_per_task - budget["searches"],
            "reads": request.max_pages_per_task - budget["reads"],
        }
        if llm_usage:
            memo_payload["llm_usage"] = llm_usage
        await self._emit_trace(progress_callback, "task_memo", memo_payload)
        return evidence


class ResearcherByRequest:
    """Routes each task to the researcher its request names."""

    def __init__(self, pipeline: SearchSubagentLike, agentic: SearchSubagentLike) -> None:
        self._pipeline = pipeline
        self._agentic = agentic

    async def execute_task(
        self,
        run_scope: str,
        task: SubagentTask,
        request: ResearchRequest,
        progress_callback: SearchTraceCallback | None = None,
        extracted_urls: set[str] | None = None,
        brief: ResearchBrief | None = None,
    ) -> list[EvidenceRecord]:
        researcher = self._agentic if request.researcher == "agentic" else self._pipeline
        return await researcher.execute_task(
            run_scope, task, request, progress_callback, extracted_urls, brief
        )

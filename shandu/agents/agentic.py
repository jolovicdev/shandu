from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from pydantic_ai import Agent, RunContext

from ..contracts import EvidenceRecord
from ..prompts import RESEARCHER_INSTRUCTIONS, researcher_job
from ..runtime.gather import gather_all
from ..runtime.models import RESEARCHER_SECONDS, ModelCallError
from ..services.scrape import canonicalize_url
from ..services.search import SearchHit
from .evidence import (
    Assignment,
    Gathered,
    Researcher,
    SearchBackend,
    in_scope,
    page_key,
    too_old,
    with_sites,
)

# The researcher sees the extractor's evidence, not the raw page, which keeps
# a dozen reads inside the loop's context.
_EVIDENCE_CHARS_FOR_MODEL = 4000
_LINKS_FOR_MODEL = 15
# Model requests a loop gets past one per search and read: its first and last
# turns, and a few that learn a budget is spent.
_SPARE_REQUESTS = 6
_ALREADY_READ = (
    "Already read in this run; its evidence reaches the report. Choose another source."
)


@dataclass(slots=True)
class _Loop:
    """What one task's tool loop has done and may still do."""

    researcher: AgenticResearcher
    job: Assignment
    searches_left: int
    reads_left: int
    evidence: list[EvidenceRecord] = field(default_factory=list)
    hits: dict[str, SearchHit] = field(default_factory=dict)
    replies: dict[str, dict[str, Any] | str] = field(default_factory=dict)


_researcher = Agent(name="researcher", deps_type=_Loop, instructions=RESEARCHER_INSTRUCTIONS)


@_researcher.tool
async def web_search(ctx: RunContext[_Loop], query: str) -> list[dict[str, Any]] | str:
    """Search the web. Returns hits with url, title, snippet, and date."""
    return await ctx.deps.researcher.run_search(ctx.deps, query, papers=False)


@_researcher.tool
async def search_papers(ctx: RunContext[_Loop], query: str) -> list[dict[str, Any]] | str:
    """Search arXiv, OpenAlex, and PubMed for papers and preprints."""
    return await ctx.deps.researcher.run_search(ctx.deps, query, papers=True)


@_researcher.tool
async def read_page(ctx: RunContext[_Loop], url: str) -> dict[str, Any] | str:
    """Read a page. Returns task evidence, source credibility, and outbound links."""
    return await ctx.deps.researcher.run_read(ctx.deps, url)


class AgenticResearcher(Researcher):
    """Runs a task as a tool loop: search, read, follow links to primary sources.

    The budgets live in the tools. One that reports its budget spent lets the
    model finish with a memo, where a limit on the loop itself would end it
    without one.
    """

    async def gather(self, job: Assignment) -> Gathered:
        request = job.request
        loop = _Loop(self, job, request.max_searches_per_task, request.max_pages_per_task)
        prompt = researcher_job(
            {
                "task_focus": job.task.focus,
                "expected_output": job.task.expected_output,
                "suggested_queries": job.task.search_queries,
                "papers_likely": job.task.scholarly,
                "budget": {"searches": loop.searches_left, "reads": loop.reads_left},
                "since": request.since.isoformat() if request.since else None,
                "include_domains": request.include_domains,
                "exclude_domains": request.exclude_domains,
                "today": date.today().isoformat(),
            }
        )
        memo = ""
        try:
            memo = await self._runtime.call(
                _researcher,
                prompt,
                role="researcher",
                usage=job.log.usage,
                deps=loop,
                seconds=RESEARCHER_SECONDS,
                request_limit=loop.searches_left + loop.reads_left + _SPARE_REQUESTS,
            )
        except ModelCallError as exc:
            # The pages read before the loop stopped still count as evidence.
            job.failures.append(str(exc))
            await job.log.fell_back("researcher", "researcher stopped without a memo", exc)
        await job.log.trace(
            "task_memo",
            "researcher finished",
            {
                "searches": request.max_searches_per_task - loop.searches_left,
                "reads": request.max_pages_per_task - loop.reads_left,
            },
            memo=memo,
        )
        return Gathered(loop.evidence, memo)

    async def run_search(
        self, loop: _Loop, query: str, *, papers: bool
    ) -> list[dict[str, Any]] | str:
        if loop.searches_left <= 0:
            return _budget_spent(loop)
        loop.searches_left -= 1
        sites = loop.job.request.include_domains
        searches: list[tuple[SearchBackend, str]]
        if papers:
            # The paper service picks the indexes that can serve the sites.
            searches = [(self._papers, with_sites(query, sites))]
        else:
            searches = [(self._web, with_sites(query, [site])) for site in sites]
        outcomes = await gather_all(
            self.search(loop.job, backend, scoped)
            for backend, scoped in searches or [(self._web, query)]
        )
        hits = {page_key(hit.url): hit for found, _ in outcomes for hit in found}
        loop.hits = {**hits, **loop.hits}
        errors = [error for _, error in outcomes if error]
        if errors and not hits:
            return f"Search failed: {errors[-1]}"
        return [
            {
                "url": hit.url,
                "title": hit.title,
                "snippet": hit.snippet[:300],
                "published_at": hit.published_at,
            }
            for hit in hits.values()
        ]

    async def run_read(self, loop: _Loop, url: str) -> dict[str, Any] | str:
        job = loop.job
        key = canonicalize_url(url)
        if not key:
            return "Invalid URL; choose an http or https URL."
        if key in loop.replies:
            return loop.replies[key]
        if key in job.claimed:
            return _ALREADY_READ
        if not in_scope(key, job.request):
            return "Outside the allowed domains; choose another source."
        if loop.reads_left <= 0:
            return _budget_spent(loop)
        loop.reads_left -= 1
        job.claimed.add(key)
        try:
            reply = await self._read_claimed(loop, key)
        except BaseException:
            # A read cut off by the time limit leaves the page for another task.
            job.claimed.discard(key)
            raise
        loop.replies[key] = reply
        return reply

    async def _read_claimed(self, loop: _Loop, key: str) -> dict[str, Any] | str:
        job = loop.job
        await job.log.trace("scrape_started", "scraping pages", {"url_count": 1})
        page = await self._scraper.scrape(key)
        final = page_key(page.url)
        rejection: dict[str, Any] | str = ""
        if page.fetch_error is not None:
            job.failures.append(page.fetch_error)
            rejection = f"Could not read the page ({page.fetch_error})."
        elif final != key and final in job.claimed:
            rejection = loop.replies.get(final, _ALREADY_READ)
        elif not in_scope(page.url, job.request):
            rejection = "Redirected outside the allowed domains; choose another source."
        elif too_old(page.published_at, job.request):
            rejection = "The page is dated before the research cutoff; choose another source."
        await job.log.trace(
            "scrape_completed",
            "scrape completed",
            {"scraped": int(not rejection), "missed": int(page.fetch_error is not None)},
        )
        if rejection:
            # Another task may have better luck with a page this one could not use.
            job.claimed.discard(key)
            return rejection
        job.claimed.add(final)
        try:
            record = await self.read(job, page, loop.hits.get(key) or loop.hits.get(final))
        except BaseException:
            job.claimed.discard(final)
            raise
        loop.evidence.append(record)
        reply = {
            "url": page.url,
            "title": page.title,
            "published_at": page.published_at,
            "source_class": record.source_class,
            "credibility": record.credibility_score,
            "evidence": record.extracted_text[:_EVIDENCE_CHARS_FOR_MODEL],
            "links": [link.model_dump() for link in page.links[:_LINKS_FOR_MODEL]],
        }
        loop.replies[final] = reply
        return reply


def _budget_spent(loop: _Loop) -> str:
    """Searches and reads are budgeted apart. A reply that only says "stop" when
    one runs out makes the model abandon the other, so it names what is left."""
    if loop.reads_left > 0:
        return (
            f"Search budget spent. You can still read {loop.reads_left} pages: read the best "
            "results you have, then write your memo."
        )
    if loop.searches_left > 0:
        return (
            f"Read budget spent. You can still run {loop.searches_left} searches, or write "
            "your memo."
        )
    return "Budget spent. Stop calling tools and write your memo."

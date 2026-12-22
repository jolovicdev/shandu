from __future__ import annotations

from datetime import date
from itertools import zip_longest

from pydantic import BaseModel
from pydantic_ai import Agent

from ..contracts import EvidenceRecord
from ..prompts import SELECTOR_INSTRUCTIONS, selector_job
from ..runtime.gather import gather_all
from ..runtime.models import ModelCallError
from ..services.scrape import ScrapedPage
from ..services.search import SearchHit
from .evidence import Assignment, Gathered, Researcher, in_scope, page_key, too_old, with_sites

# One scrape of the top candidates, then up to two rounds that replace the
# pages that could not be read.
_SCRAPE_ROUNDS = 3


class _Selection(BaseModel):
    ranked_ids: list[int]


_selector = Agent(name="selector", output_type=_Selection, instructions=SELECTOR_INSTRUCTIONS)


class PipelineResearcher(Researcher):
    """Searches every planned query, ranks the hits, then reads the best pages."""

    async def gather(self, job: Assignment) -> Gathered:
        candidates = await self._rank(job, self._unclaimed(job, await self._search_all(job)))
        # Sibling tasks claim pages while this one ranks.
        pages = await self._scrape(job, self._unclaimed(job, candidates))
        return Gathered(await gather_all(self._to_evidence(job, page, hit) for page, hit in pages))

    async def _to_evidence(
        self, job: Assignment, page: ScrapedPage, hit: SearchHit
    ) -> EvidenceRecord:
        if page.fetch_error is not None:
            return await self.keep_snippet(job, page, hit)
        return await self.read(job, page, hit)

    @staticmethod
    def _unclaimed(job: Assignment, hits: list[SearchHit]) -> list[SearchHit]:
        return [hit for hit in hits if page_key(hit.url) not in job.claimed]

    async def _search_all(self, job: Assignment) -> list[SearchHit]:
        """Hits for every planned query, taking turns so later queries survive the page cap."""
        limit = job.request.max_searches_per_task
        queries = (job.task.search_queries or [job.task.focus])[:limit]
        sites = job.request.include_domains
        # Site by site, so the cap keeps every query on the first site before
        # any query gets a second one.
        web_queries = [with_sites(query, [site]) for site in sites for query in queries] or queries
        searches = [self.search(job, self._web, query) for query in web_queries[:limit]]
        if job.task.scholarly:
            # The paper service picks the indexes that can serve the sites, so
            # one query carries them all.
            searches += [self.search(job, self._papers, with_sites(query, sites)) for query in queries]
        outcomes = await gather_all(searches)
        merged: dict[str, SearchHit] = {}
        for turn in zip_longest(*(hits for hits, _ in outcomes)):
            for hit in turn:
                if hit is not None:
                    merged.setdefault(page_key(hit.url), hit)
        return list(merged.values())

    async def _rank(self, job: Assignment, hits: list[SearchHit]) -> list[SearchHit]:
        """Order hits by expected value for the task.

        Search rank says little about which hit carries the evidence the task
        needs, so the model picks from titles and snippets. The incoming order
        stands when every hit will be read anyway or the call fails.
        """
        limit = job.request.max_pages_per_task
        if len(hits) <= limit:
            return hits
        payload = {
            "task_focus": job.task.focus,
            "task_expected_output": job.task.expected_output,
            "select": limit,
            "today": date.today().isoformat(),
            "candidates": [
                {
                    "id": index,
                    "url": hit.url,
                    "title": hit.title,
                    "snippet": hit.snippet[:300],
                    "published_at": hit.published_at,
                }
                for index, hit in enumerate(hits)
            ],
        }
        try:
            selection = await self._runtime.call(
                _selector, selector_job(payload), role="researcher", usage=job.log.usage
            )
        except ModelCallError as exc:
            await job.log.fell_back("ranking", "ranking fell back to search order", exc)
            return hits
        picked = [index for index in dict.fromkeys(selection.ranked_ids) if 0 <= index < len(hits)]
        rest = [index for index in range(len(hits)) if index not in picked]
        await job.log.trace("urls_ranked", "ranked sources", {"candidates": len(hits)})
        return [hits[index] for index in picked + rest]

    async def _scrape(
        self, job: Assignment, hits: list[SearchHit]
    ) -> list[tuple[ScrapedPage, SearchHit]]:
        """Read pages in order until the task has its share.

        A blocked, empty, or too-old page gives the task nothing to read, so
        the next hits take its place until the hits or the rounds run out. A
        page that failed stays in the result with its error.
        """
        queue = {page_key(hit.url): hit for hit in hits}
        readable: list[tuple[ScrapedPage, SearchHit]] = []
        failed: list[tuple[ScrapedPage, SearchHit]] = []
        stale = 0
        for _ in range(_SCRAPE_ROUNDS):
            open_keys = [key for key in queue if key not in job.claimed]
            batch = open_keys[: job.request.max_pages_per_task - len(readable)]
            if not batch:
                break
            job.claimed.update(batch)
            await job.log.trace("scrape_started", "scraping pages", {"url_count": len(batch)})
            pages, _ = await self._scraper.scrape_many(batch)
            for page in pages:
                requested, final = page_key(page.requested_url), page_key(page.url)
                hit = queue[requested]
                if page.fetch_error is not None:
                    failed.append((page, hit))
                    continue
                if final != requested and final in job.claimed:
                    continue
                job.claimed.add(final)
                if too_old(page.published_at, job.request):
                    stale += 1
                elif in_scope(page.url, job.request):
                    readable.append((page, hit))
        await job.log.trace(
            "scrape_completed",
            "scrape completed",
            {"scraped": len(readable), "missed": len(failed)},
            dated_before_since=stale,
        )
        return readable + failed

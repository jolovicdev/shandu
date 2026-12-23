from __future__ import annotations

import asyncio
import calendar
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from ..contracts import (
    Claim,
    EvidenceRecord,
    QualityFlag,
    ResearchBrief,
    ResearchRequest,
    SourceClass,
    SubagentTask,
)
from ..prompts import EXTRACTOR_INSTRUCTIONS, extractor_job
from ..runtime.models import ModelCallError, ModelRuntime
from ..runtime.run_log import RunLog
from ..services.findings import verified_claims
from ..services.per_loop import PerLoop
from ..services.scrape import ScrapedPage, ScrapeService, canonicalize_url
from ..services.search import SearchHit, host_matches

_SNIPPET_CONFIDENCE = 0.33
_SNIPPET_CREDIBILITY = 0.20
_UNASSESSED_CONFIDENCE = 0.45
_EXTRACTION_CONCURRENCY = 8

_CREDIBILITY: dict[SourceClass, float] = {
    "peer_reviewed": 0.92,
    "primary": 0.90,
    "official": 0.88,
    "technical_reference": 0.80,
    "journalism": 0.72,
    "expert_commentary": 0.62,
    "corporate": 0.52,
    "aggregator": 0.42,
    "community": 0.42,
    "unknown": 0.40,
    "personal_blog": 0.36,
    "advocacy_marketing": 0.30,
    "social_profile": 0.26,
}
_SELF_PUBLISHED_CLASSES = {"personal_blog", "social_profile", "corporate", "advocacy_marketing"}

# Search engines list an arXiv page under its <title>, "[2406.02069] PyramidKV: ...".
_ARXIV_ID_PREFIX = re.compile(r"^\[\d{4}\.\d{4,5}(?:v\d+)?\]\s*")
_ISO_DATE = re.compile(r"(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?")


class _Claim(BaseModel):
    statement: str
    quote: str
    sub_question: int | None


# Every field is required: a provider that fills only required fields would
# otherwise leave confidence at a constant and the source unclassified, and
# the credibility score built from them would be noise.
class _Extraction(BaseModel):
    snippet: str
    extracted_text: str
    confidence: float = Field(ge=0.0, le=1.0)
    source_class: SourceClass
    authorship: Literal["named", "organizational", "anonymous"]
    is_promotional: bool
    self_published: bool
    summarizes_inaccessible_source: bool
    claims: list[_Claim]


_extractor = Agent(name="extractor", output_type=_Extraction, instructions=EXTRACTOR_INSTRUCTIONS)


class SearchBackend(Protocol):
    async def search(self, query: str, max_results: int) -> list[SearchHit]: ...

    def last_error_for(self, query: str, max_results: int) -> str | None: ...


@dataclass(frozen=True, slots=True)
class Assignment:
    """One research task, with what it shares with the rest of its run."""

    task: SubagentTask
    request: ResearchRequest
    brief: ResearchBrief
    log: RunLog
    # Canonical URLs this run has read, or that a task of this iteration is
    # reading; each task adds its pages so no page is extracted twice.
    claimed: set[str] = field(default_factory=set)
    # Searches, pages, and model calls that failed, shared like ``claimed``. An
    # iteration that gathers nothing without one was left empty by its filters.
    failures: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Gathered:
    evidence: list[EvidenceRecord]
    # The researcher's own account of what the evidence shows.
    memo: str = ""


def page_key(url: str) -> str:
    return canonicalize_url(url) or url


def in_scope(url: str, request: ResearchRequest) -> bool:
    """Whether a page is on a site the request allows."""
    if request.include_domains and not host_matches(url, request.include_domains):
        return False
    return not host_matches(url, request.exclude_domains)


def too_old(published_at: str | None, request: ResearchRequest) -> bool:
    """True only when the whole period a date names ends before ``since``.

    A bare year counts as its last day and a year-month as the month's last
    day, so a coarse date never excludes a page that may fall in range.
    """
    match = _ISO_DATE.match(published_at or "")
    if match is None or request.since is None:
        return False
    year, month = int(match[1]), int(match[2] or 12)
    try:
        day = int(match[3] or calendar.monthrange(year, month)[1])
        return date(year, month, day) < request.since
    except ValueError:
        return False


def with_sites(query: str, sites: list[str]) -> str:
    return " ".join([query, *(f"site:{site}" for site in sites)])


def assess_source(
    extraction: _Extraction, has_publish_date: bool
) -> tuple[float, list[QualityFlag]]:
    """Score a source from its class, less penalties for weak provenance.

    A publisher writing about itself is the primary record of its own facts, so
    that is flagged for the writer to attribute rather than scored down.
    """
    score = _CREDIBILITY[extraction.source_class]
    flags: list[QualityFlag] = []
    if not has_publish_date:
        score -= 0.10
        flags.append("undated")
    if extraction.authorship == "anonymous":
        score -= 0.10
        flags.append("no_author")
    if extraction.is_promotional:
        score -= 0.15
        flags.append("promotional")
    if extraction.summarizes_inaccessible_source:
        score -= 0.15
        flags.append("secondhand")
    if extraction.self_published or extraction.source_class in _SELF_PUBLISHED_CLASSES:
        flags.append("self_published")
    return max(0.0, score), flags


def _cased_title(page_title: str, hit_title: str) -> str:
    """Some PDFs set the title in capitals, which also hides words the title
    breaks across lines. The search hit that led to the page names the paper
    in its own casing and reads better when it names mostly the same words; a
    preprint's hit can word the title a little differently from its PDF."""

    def words(title: str) -> set[str]:
        return set(re.sub(r"[\W_]+", " ", title.casefold()).split())

    def mostly_capitals(title: str) -> bool:
        letters = [char for char in title if char.isalpha()]
        return bool(letters) and sum(char.isupper() for char in letters) >= 0.8 * len(letters)

    hit = _ARXIV_ID_PREFIX.sub("", hit_title).strip()
    if mostly_capitals(page_title) and hit and not mostly_capitals(hit):
        page_words, hit_words = words(page_title), words(hit)
        if len(page_words & hit_words) >= 0.6 * len(page_words | hit_words):
            return hit
    return page_title


class Researcher:
    """Gathers the evidence for one task; subclasses choose which pages to read.

    Every page goes through the same extraction and source scoring, whichever
    researcher found it.
    """

    def __init__(
        self,
        runtime: ModelRuntime,
        web: SearchBackend,
        papers: SearchBackend,
        scraper: ScrapeService,
    ) -> None:
        self._runtime = runtime
        self._web = web
        self._papers = papers
        self._scraper = scraper
        self._extraction_slots = PerLoop(lambda: asyncio.Semaphore(_EXTRACTION_CONCURRENCY))

    async def gather(self, job: Assignment) -> Gathered:
        raise NotImplementedError

    async def search(
        self, job: Assignment, backend: SearchBackend, query: str
    ) -> tuple[list[SearchHit], str | None]:
        """The hits the request's filters allow, and why the search failed if it did."""
        limit = job.request.max_results_per_query
        await job.log.trace(
            "query_started",
            "searching papers" if backend is self._papers else "searching the web",
            {"max_results": limit, "query": query},
        )
        hits = [
            hit
            for hit in await backend.search(query, limit)
            if in_scope(hit.url, job.request) and not too_old(hit.published_at, job.request)
        ]
        error = backend.last_error_for(query, limit)
        if error:
            job.failures.append(error)
            await job.log.emit(
                "error", "search failed", {"trace_type": "search_failed", "query": query}, reason=error
            )
        await job.log.trace("query_completed", "query completed", {"hits": len(hits), "query": query})
        return hits, error

    async def read(self, job: Assignment, page: ScrapedPage, hit: SearchHit | None) -> EvidenceRecord:
        """Extract what a page says about the task and score its source."""
        await job.log.trace("extract_started", "extracting page", url=page.url)
        extraction = await self._extract(job, page)
        record = EvidenceRecord(
            evidence_id=uuid4().hex,
            task_id=job.task.task_id,
            query=job.task.focus,
            search_query=hit.query if hit else None,
            requested_url=page.requested_url,
            final_url=page.url,
            domain=page.domain,
            title=_cased_title(page.title, hit.title if hit else ""),
            site_name=page.site_name,
            snippet=page.text[:320].strip() or page.title,
            extracted_text=page.text[:2200].strip() or page.title,
            confidence=_UNASSESSED_CONFIDENCE,
            fetched_at=page.fetched_at,
            published_at=page.published_at,
            quality_flags=["unassessed"],
        )
        if extraction is not None:
            credibility, flags = assess_source(extraction, page.published_at is not None)
            record = record.model_copy(
                update={
                    "snippet": extraction.snippet,
                    "extracted_text": extraction.extracted_text,
                    "confidence": extraction.confidence,
                    "source_class": extraction.source_class,
                    "credibility_score": credibility,
                    "quality_flags": flags,
                    "claims": verified_claims(
                        [Claim(**claim.model_dump()) for claim in extraction.claims],
                        page.text,
                        len(job.brief.sub_questions),
                    ),
                }
            )
        metrics = {"confidence": record.confidence}
        if record.credibility_score is not None:
            metrics["credibility"] = record.credibility_score
        answers = sorted({claim.sub_question for claim in record.claims if claim.sub_question})
        await job.log.trace(
            "extract_completed", "extracted page", metrics, url=page.url, answers=answers
        )
        return record

    async def keep_snippet(self, job: Assignment, page: ScrapedPage, hit: SearchHit) -> EvidenceRecord:
        """The search snippet as weak evidence for a page that could not be read."""
        await job.log.trace(
            "fallback_evidence",
            "fallback evidence added",
            {"confidence": _SNIPPET_CONFIDENCE},
            url=page.url,
            fetch_error=page.fetch_error,
        )
        title = hit.title.strip() or page.url
        snippet = hit.snippet.strip() or title
        return EvidenceRecord(
            evidence_id=uuid4().hex,
            task_id=job.task.task_id,
            query=job.task.focus,
            search_query=hit.query,
            requested_url=page.requested_url,
            domain=page.domain,
            title=title,
            snippet=snippet,
            extracted_text=snippet,
            confidence=_SNIPPET_CONFIDENCE,
            fetched_at=page.fetched_at,
            published_at=hit.published_at,
            credibility_score=_SNIPPET_CREDIBILITY,
            quality_flags=["snippet_only"],
            fetch_error=page.fetch_error,
        )

    async def _extract(self, job: Assignment, page: ScrapedPage) -> _Extraction | None:
        payload = {
            "task_focus": job.task.focus,
            "task_expected_output": job.task.expected_output,
            "sub_questions": [
                {"index": index, "question": question}
                for index, question in enumerate(job.brief.sub_questions, start=1)
            ],
            "url": page.url,
            "title": page.title,
            "text": page.text,
        }
        try:
            async with self._extraction_slots.get():
                return await self._runtime.call(
                    _extractor, extractor_job(payload), role="extractor", usage=job.log.usage
                )
        except ModelCallError as exc:
            await job.log.fell_back("extraction", "extraction fell back to the page's opening", exc, url=page.url)
            return None

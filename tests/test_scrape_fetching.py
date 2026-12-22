from __future__ import annotations

import asyncio
import io
import time

import aiohttp
import fitz
import pytest
from docx import Document
from scrape_fakes import FakeResponse, FakeSession

from shandu.services.scrape import ScrapeService
from shandu.services.scrape.constants import _MAX_DOWNLOAD_BYTES
from shandu.services.scrape.scheduler import _DomainScheduler


def _long_html(title: str = "Title", words: int = 100) -> str:
    text = " ".join(["word"] * words)
    return f"<html><head><title>{title}</title></head><body><article><h1>{title}</h1><p>{text}</p><p>{text}</p></article></body></html>"


def test_scrape_retries_on_429_and_eventually_succeeds() -> None:
    service = ScrapeService()
    responses = [FakeResponse(status=429), FakeResponse(status=429), FakeResponse(_long_html(words=120))]
    session = FakeSession(lambda url: responses.pop(0))
    result = asyncio.run(service.scrape("https://example.com", session=session))
    assert result.fetch_error is None
    assert len(session.requested) == 3


def test_scrape_retries_on_transient_client_error() -> None:
    service = ScrapeService()
    service._backoff_delay = lambda attempt: 0
    responses = [
        FakeResponse(error=aiohttp.ClientConnectionError("connection reset")),
        FakeResponse(_long_html(words=120)),
    ]
    session = FakeSession(lambda url: responses.pop(0))
    result = asyncio.run(service.scrape("https://example.com", session=session))
    assert result.fetch_error is None
    assert len(session.requested) == 2


def test_scrape_does_not_retry_404() -> None:
    service = ScrapeService()
    session = FakeSession(lambda url: FakeResponse("not found", status=404))
    result = asyncio.run(service.scrape("https://example.com", session=session))
    assert result.fetch_error == "scrape_failed"
    assert len(session.requested) == 1


def test_scrape_service_detects_pdf_from_content_type() -> None:
    service = ScrapeService()
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "PDF Title")
    body = doc.tobytes()
    session = FakeSession(
        lambda url: FakeResponse(body, url=url, headers={"content-type": "application/pdf"})
    )
    result = asyncio.run(service.scrape("https://example.com/doc.pdf", session=session))
    assert result.fetch_error is None
    assert result.content_type == "application/pdf"
    assert "PDF Title" in result.text


def test_scrape_service_detects_docx_from_url_extension() -> None:
    service = ScrapeService()
    document = Document()
    document.add_heading("DOCX Title", 0)
    document.add_paragraph("Hello from docx.")
    buffer = io.BytesIO()
    document.save(buffer)
    session = FakeSession(
        lambda url: FakeResponse(
            buffer.getvalue(), url=url, headers={"content-type": "application/octet-stream"}
        )
    )
    result = asyncio.run(service.scrape("https://example.com/doc.docx", session=session))
    assert result.fetch_error is None
    assert "DOCX Title" in result.text


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(headers={"content-length": str(_MAX_DOWNLOAD_BYTES + 1)}),
        # A compressed or chunked body declares no usable length.
        FakeResponse(b"x" * (_MAX_DOWNLOAD_BYTES + 1)),
    ],
    ids=["declared", "streamed"],
)
def test_scrape_service_rejects_an_oversized_body(response) -> None:
    service = ScrapeService()
    session = FakeSession(lambda url: response)
    result = asyncio.run(service.scrape("https://example.com", session=session))
    assert result.fetch_error == "non_text_content"


def test_scraped_page_defaults_blocks_to_empty_list() -> None:
    from shandu.services.scrape import ScrapedPage
    page = ScrapedPage(
        requested_url="https://example.com",
        url="https://example.com",
        title="Test",
        text="text",
        domain="example.com",
    )
    assert page.blocks == []


def test_domain_scheduler_staggers_concurrent_slots() -> None:
    scheduler = _DomainScheduler(max_concurrent_per_domain=2, base_delay=0.2)

    async def timed_acquire() -> float:
        await scheduler.acquire("d.example")
        return time.monotonic()

    async def run_all() -> list[float]:
        stamps = await asyncio.gather(timed_acquire(), timed_acquire())
        await scheduler.release("d.example")
        await scheduler.release("d.example")
        return sorted(stamps)

    first, second = asyncio.run(run_all())

    assert second - first >= 0.15


def test_fetch_acquires_scheduler_slot_for_hop_domain() -> None:
    service = ScrapeService()
    acquired: list[str] = []

    class RecordingScheduler:
        async def acquire(self, domain: str) -> None:
            acquired.append(domain)

        async def release(self, domain: str) -> None:
            del domain

        def bump_backoff(self, domain: str) -> None:
            del domain

        def reset_backoff(self, domain: str) -> None:
            del domain

    service._domain_scheduler = RecordingScheduler()

    session = FakeSession(lambda url: FakeResponse(status=404))

    asyncio.run(
        service._fetch_single_request(
            "https://orig.example/y", "https://hop.example/x", session, 0, 1
        )
    )

    assert acquired == ["hop.example"]


def test_a_pubmed_article_is_read_from_its_api_record() -> None:
    record = (
        b"1. N Engl J Med. 2024 Mar 7;390(10):900-910. doi: 10.1056/NEJMoa2309822.\n\n"
        b"Microplastics and Nanoplastics in Atheromas and Cardiovascular\nEvents.\n\n"
        b"BACKGROUND: Microplastics are emerging as a risk factor."
    )
    requested: list[str] = []

    def respond(url: str) -> FakeResponse:
        requested.append(url)
        return FakeResponse(url=url, body=record, headers={"content-type": "text/plain"})

    page = asyncio.run(
        ScrapeService().scrape("https://pubmed.ncbi.nlm.nih.gov/38446676/", FakeSession(respond))
    )

    assert "efetch.fcgi" in requested[0] and requested[0].endswith("id=38446676")
    assert page.url == "https://pubmed.ncbi.nlm.nih.gov/38446676/"
    assert page.title == "Microplastics and Nanoplastics in Atheromas and Cardiovascular Events."
    assert page.published_at == "2024-03-07"
    assert "risk factor" in page.text

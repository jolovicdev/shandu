"""What a response holds: its format, or why it is not the page asked for."""

from __future__ import annotations

from html import unescape
from urllib.parse import urlsplit

from .constants import (
    _CAPTCHA_PATTERNS,
    _ERROR_PAGE_MAX_WORDS,
    _ERROR_PAGE_TITLE,
    _PAYWALL_PATTERNS,
)
from .page_metadata import _TITLE_TAG


def _detect_fetch_error(html: str | None, text: str) -> str | None:
    if html:
        word_count = len(text.split())
        if word_count < 80:
            if any(p.search(html) for p in _CAPTCHA_PATTERNS):
                return "captcha"
            if any(p.search(html) for p in _PAYWALL_PATTERNS):
                return "paywall"

        if len(html) > 8000 and word_count < 40:
            return "empty_js_shell"

        title = _TITLE_TAG.search(html)
        if (
            title
            and word_count < _ERROR_PAGE_MAX_WORDS
            and _ERROR_PAGE_TITLE.search(unescape(title.group(1)))
        ):
            return "error_page"

    return None


def _error_for_status(status: int | None) -> str:
    if status == 403:
        return "blocked_403"
    if status == 401:
        return "login_required"
    return "scrape_failed"


_EXT_FORMATS: tuple[tuple[str, str], ...] = (
    (".pdf", "pdf"),
    (".docx", "docx"),
    (".xlsx", "xlsx"),
    (".csv", "csv"),
    (".txt", "txt"),
    (".md", "md"),
)


def _guess_format(url: str, content_type: str) -> str:
    ct = content_type.split(";", 1)[0].strip().lower()
    path = urlsplit(url).path.lower()
    if "html" in ct or "xhtml" in ct:
        return "html"
    if "pdf" in ct:
        return "pdf"
    if "wordprocessingml.document" in ct:
        return "docx"
    if "spreadsheetml.sheet" in ct:
        return "xlsx"
    if "csv" in ct:
        return "csv"
    if "text/markdown" in ct or "text/x-markdown" in ct:
        return "md"
    if ct == "text/plain":
        if path.endswith(".csv"):
            return "csv"
        if path.endswith(".md"):
            return "md"
        return "txt"

    for suffix, fmt in _EXT_FORMATS:
        if path.endswith(suffix):
            return fmt

    if ct.startswith("text/") or not ct:
        return "html"

    return ""

"""The title, text, and blocks of an HTML page's article."""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable
from dataclasses import replace
from datetime import datetime
from html import unescape

import lxml.etree
import lxml.html
from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from ..normalize import iso_date
from .constants import (
    _MAX_EXTRACTED_CHARS,
    _MIN_ARTICLE_WORDS,
)
from .models import BlockType, ContentBlock, _ExtractionResult
from .page_metadata import _TITLE_TAG, _extract_published_at, _extract_site_name, _parse_html
from .text import _cap_text

# Feeds and other XML sent as text/xml take the HTML path, which reads their
# title and text; bs4 would warn about each one. The filter covers only the
# parses here, so an application's own bs4 calls keep the warning.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning, module=__name__)


def _cap_blocks(blocks: list[ContentBlock]) -> list[ContentBlock]:
    capped: list[ContentBlock] = []
    current_len = 0
    for block in blocks:
        block_len = len(block.text) + 1
        if current_len + block_len > _MAX_EXTRACTED_CHARS:
            if not capped:
                capped.append(
                    ContentBlock(type=block.type, text=block.text[:_MAX_EXTRACTED_CHARS].rstrip())
                )
            break
        capped.append(block)
        current_len += block_len
    return capped


def _cap_extraction_result(result: _ExtractionResult) -> _ExtractionResult:
    if len(result.text) <= _MAX_EXTRACTED_CHARS:
        return result
    return replace(result, text=_cap_text(result.text), blocks=_cap_blocks(result.blocks))


_XML_BLOCK_TYPES: dict[str, BlockType] = {
    "head": "heading",
    "p": "paragraph",
    "item": "list_item",
    "quote": "blockquote",
    "code": "code",
    "table": "table",
    "figcaption": "caption",
}
_HTML_BLOCK_TYPES: dict[str, BlockType] = {
    **{f"h{level}": "heading" for level in range(1, 7)},
    "p": "paragraph",
    "li": "list_item",
    "blockquote": "blockquote",
    "pre": "code",
    "code": "code",
    "table": "table",
    "figcaption": "caption",
}


def _blocks(
    root: Tag, types: dict[str, BlockType], row_tag: str, cell_tags: list[str]
) -> list[ContentBlock]:
    blocks: list[ContentBlock] = []
    for node in root.find_all(list(types)):
        # A node nested in an already-captured ancestor (p in quote, p in
        # table cell) would emit its text twice.
        if any(parent.name in types for parent in node.parents):
            continue
        kind = types[node.name]
        if kind == "table":
            rows = (
                [
                    cell.get_text(" ", strip=True)
                    for cell in row.find_all(cell_tags, recursive=False)
                ]
                for row in node.find_all(row_tag)
                # A nested table's text is already part of the outer cell.
                if row.find_parent("table") is node
            )
            text = "\n".join(" | ".join(cells) for cells in rows if any(cells))
        else:
            text = node.get_text(" ", strip=True)
        if text:
            blocks.append(ContentBlock(type=kind, text=text))
    return blocks


def _trafilatura_xml_to_blocks(soup: BeautifulSoup) -> list[ContentBlock]:
    return _blocks(soup, _XML_BLOCK_TYPES, "row", ["cell"])


def _soup_to_blocks(soup: Tag) -> list[ContentBlock]:
    return _blocks(soup, _HTML_BLOCK_TYPES, "tr", ["td", "th"])


def _extract_with_trafilatura(html: str) -> _ExtractionResult | None:
    try:
        import trafilatura
        from trafilatura.settings import set_date_params

        xml_result = trafilatura.extract(
            html,
            output_format="xml",
            with_metadata=True,
            include_comments=False,
            include_tables=True,
            include_images=False,
            # The extensive date search reads a copyright footer's year as
            # 1 January of it, which dates an undated page to a day and
            # makes --since skip it. Built per call: it carries today as the
            # latest date it accepts.
            date_extraction_params=set_date_params(False),
        )
        if not xml_result:
            return None
        # Title and date are attributes of <doc>; the body carries the blocks.
        soup = BeautifulSoup(xml_result, "lxml-xml")
        doc = soup.find("doc")
        attributes = doc.attrs if doc is not None else {}
        title = str(attributes.get("title", "")).strip()
        published_at = iso_date(attributes.get("date"))
        blocks = _trafilatura_xml_to_blocks(soup)
        text = "\n".join(block.text for block in blocks).strip()
        if len(text.split()) < _MIN_ARTICLE_WORDS:
            return None
        return _cap_extraction_result(
            _ExtractionResult(title=title, text=text, blocks=blocks, published_at=published_at)
        )
    except Exception:
        return None


def _extract_with_readability(html: str) -> _ExtractionResult | None:
    try:
        from readability import Document

        doc = Document(html)
        title = (doc.title() or "").strip()
        if title == "[no-title]":
            title = ""
        summary = doc.summary()
        if not summary or len(summary) < 100:
            return None
        soup = BeautifulSoup(summary, "lxml")
        blocks = _soup_to_blocks(soup)
        text = "\n".join(b.text for b in blocks).strip()
        if len(text.split()) < _MIN_ARTICLE_WORDS:
            return None
        return _cap_extraction_result(_ExtractionResult(title=title, text=text, blocks=blocks))
    except Exception:
        return None


def _extract_with_bs4(html: str) -> _ExtractionResult:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.select("script,style,noscript,header,footer,nav,aside,form,iframe,svg"):
        tag.decompose()

    title = _extract_title_from_soup(soup)
    section = (
        soup.find("article")
        or soup.find("main")
        or soup.select_one("[role='main']")
        or soup.find("body")
        or soup
    )

    blocks = _soup_to_blocks(section)
    total_words = len(" ".join(b.text for b in blocks).split())
    if total_words < 120:
        fallback_blocks = [
            ContentBlock(type="paragraph", text=line)
            for line in _clean_blocks(section.get_text("\n").splitlines())
        ]
        fallback_words = len(" ".join(b.text for b in fallback_blocks).split())
        if fallback_words > total_words:
            blocks = fallback_blocks

    text = "\n".join(b.text for b in blocks).strip()
    return _cap_extraction_result(_ExtractionResult(title=title, text=text, blocks=blocks))


_ARXIV_STAMP = re.compile(
    r"arXiv:\d{4}\.\d{4,5}(?:v\d+)?\s*\[[\w.-]+\]\s*(\d{1,2} [A-Z][a-z]{2} \d{4})"
)


def _arxiv_stamp_date(html: str) -> str | None:
    # arXiv HTML papers carry no date metadata, only the version stamp
    # "arXiv:2309.17453v4 [cs.CL] 07 Apr 2024"; without it the date falls to
    # a guess from body text, which lands on dates inside the references.
    match = _ARXIV_STAMP.search(html)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), "%d %b %Y").date().isoformat()
    except ValueError:
        return None


def _extract_html(
    html: str, document: lxml.html.HtmlElement | None = None
) -> _ExtractionResult:
    result = _extract_with_trafilatura(html)
    if result is None:
        result = _extract_with_readability(html)
    if result is None:
        result = _extract_with_bs4(html)
    doc = document if document is not None else _parse_html(html)
    result.site_name = _extract_site_name(html, document=doc)
    is_latexml = "ltx_document" in html or "ltx_title_document" in html
    if is_latexml:
        result.published_at = (
            _arxiv_stamp_date(html)
            or result.published_at
            or _extract_published_at(html, document=doc)
        )
    else:
        result.published_at = (
            result.published_at
            or _extract_published_at(html, document=doc)
            or _arxiv_stamp_date(html)
        )
    if "ltx_title_document" in html:
        result.title = _latexml_title(html, document=doc) or result.title
    return result


def _latexml_title(
    html: str, document: lxml.html.HtmlElement | None = None
) -> str:
    """The title of a LaTeXML page (arXiv HTML) from its heading.

    The heading carries the author footnotes and each formula's TeX source,
    which go, and line breaks that the page's <title> drops without a space,
    as in "ChangesKV-Cache".
    """
    doc = document if document is not None else _parse_html(html)
    headings = doc.find_class("ltx_title_document") if doc is not None else []
    for heading in headings:
        for note in heading.xpath(
            './/*[contains(@class, "ltx_note") or contains(@class, "ltx_pubnotes")]'
            " | .//annotation | .//annotation-xml"
        ):
            note.drop_tree()
        for line_break in heading.iter("br"):
            line_break.tail = " " + (line_break.tail or "")
        title = " ".join(heading.text_content().replace("\N{ZERO WIDTH SPACE}", "").split())
        if title:
            return title
    page_title = _TITLE_TAG.search(html)
    return " ".join(unescape(page_title.group(1)).split()) if page_title else ""


def _extract_title_from_soup(soup: BeautifulSoup) -> str:
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content"):
        return str(og_title["content"]).strip()
    title_tag = soup.find("title")
    if title_tag and title_tag.text:
        return title_tag.text.strip()
    h1 = soup.find("h1")
    if h1 and h1.text:
        return h1.text.strip()
    return ""


def _clean_blocks(lines: Iterable[str]) -> Iterable[str]:
    seen: set[str] = set()
    for raw in lines:
        line = " ".join(raw.split()).strip()
        if len(line) < 35:
            continue
        lowered = line.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        yield line

from __future__ import annotations

import csv
import io
import json
import re
import threading
import warnings
import zipfile
from collections.abc import Iterable
from datetime import date, datetime
from html import unescape
from typing import Any
from urllib.parse import urljoin, urlsplit

import lxml.etree
import lxml.html
from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from .constants import (
    _CAPTCHA_PATTERNS,
    _ERROR_PAGE_MAX_WORDS,
    _ERROR_PAGE_TITLE,
    _MAX_EXTRACTED_CHARS,
    _MAX_PAGE_LINKS,
    _MAX_XLSX_ROWS,
    _MIN_ARTICLE_WORDS,
    _PAYWALL_PATTERNS,
)
from .models import ContentBlock, PageLink, _ExtractionResult, _ParseError

# Feeds and other XML sent as text/xml take the HTML path, which reads their
# title and text; bs4 would warn about each one. The filter covers only the
# parses here, so an application's own bs4 calls keep the warning.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning, module=__name__)


def _cap_text(text: str) -> str:
    text = text.strip()
    if len(text) <= _MAX_EXTRACTED_CHARS:
        return text
    return text[:_MAX_EXTRACTED_CHARS].rstrip()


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
    blocks = _cap_blocks(result.blocks) if result.blocks else []
    return _ExtractionResult(
        title=result.title,
        text=_cap_text(result.text),
        blocks=blocks,
        published_at=result.published_at,
        site_name=result.site_name,
    )


_XML_CAPTURED_TAGS = {"head", "p", "item", "quote", "code", "table", "figcaption"}
_HTML_CAPTURED_TAGS = {
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "li",
    "blockquote",
    "pre",
    "code",
    "table",
    "figcaption",
}


def _trafilatura_xml_to_blocks(xml_or_soup: str | BeautifulSoup) -> list[ContentBlock]:
    blocks: list[ContentBlock] = []
    if not xml_or_soup:
        return blocks
    try:
        soup = (
            xml_or_soup
            if isinstance(xml_or_soup, BeautifulSoup)
            else BeautifulSoup(xml_or_soup, "lxml-xml")
        )
        for elem in soup.find_all(sorted(_XML_CAPTURED_TAGS)):
            # A node nested in an already-captured ancestor (p in quote,
            # p in table cell) would emit its text twice.
            if any(parent.name in _XML_CAPTURED_TAGS for parent in elem.parents):
                continue
            tag = elem.name
            text = elem.get_text(" ", strip=True)
            if not text:
                continue
            if tag == "head":
                blocks.append(ContentBlock(type="heading", text=text))
            elif tag == "p":
                blocks.append(ContentBlock(type="paragraph", text=text))
            elif tag == "item":
                blocks.append(ContentBlock(type="list_item", text=text))
            elif tag == "quote":
                blocks.append(ContentBlock(type="blockquote", text=text))
            elif tag == "code":
                blocks.append(ContentBlock(type="code", text=text))
            elif tag == "table":
                rows: list[str] = []
                for row in elem.find_all("row"):
                    cells = [cell.get_text(" ", strip=True) for cell in row.find_all("cell")]
                    if any(cells):
                        rows.append(" | ".join(cells))
                if rows:
                    blocks.append(ContentBlock(type="table", text="\n".join(rows)))
            elif tag == "figcaption":
                blocks.append(ContentBlock(type="caption", text=text))
    except Exception:
        pass
    return blocks


def _soup_to_blocks(soup: Tag) -> list[ContentBlock]:
    blocks: list[ContentBlock] = []
    for node in soup.find_all(sorted(_HTML_CAPTURED_TAGS)):
        if any(parent.name in _HTML_CAPTURED_TAGS for parent in node.parents):
            continue
        tag_name = node.name
        text = node.get_text(" ", strip=True)
        if not text:
            continue
        if tag_name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            blocks.append(ContentBlock(type="heading", text=text))
        elif tag_name == "li":
            blocks.append(ContentBlock(type="list_item", text=text))
        elif tag_name == "blockquote":
            blocks.append(ContentBlock(type="blockquote", text=text))
        elif tag_name in ("pre", "code"):
            blocks.append(ContentBlock(type="code", text=text))
        elif tag_name == "table":
            rows: list[str] = []
            for tr in node.find_all("tr"):
                cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
                rows.append(" | ".join(cells))
            blocks.append(ContentBlock(type="table", text="\n".join(rows)))
        elif tag_name == "figcaption":
            blocks.append(ContentBlock(type="caption", text=text))
        else:
            blocks.append(ContentBlock(type="paragraph", text=text))
    return blocks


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
        raw_title = doc.get("title", "") if doc is not None else ""
        raw_date = doc.get("date", "") if doc is not None else ""
        title = raw_title.strip() if isinstance(raw_title, str) else ""
        published_at = (raw_date.strip() if isinstance(raw_date, str) else "") or None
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
            for line in _clean_blocks(line for line in section.get_text("\n").splitlines())
        ]
        fallback_words = len(" ".join(b.text for b in fallback_blocks).split())
        if fallback_words > total_words:
            blocks = fallback_blocks

    text = "\n".join(b.text for b in blocks).strip()
    if len(text) > _MAX_EXTRACTED_CHARS:
        truncated = _cap_blocks(blocks)
        text = "\n".join(b.text for b in truncated).strip()
        blocks = truncated

    return _ExtractionResult(title=title, text=text, blocks=blocks)


_ARXIV_STAMP = re.compile(
    r"arXiv:\d{4}\.\d{4,5}(?:v\d+)?\s*\[[\w.-]+\]\s*(\d{1,2} [A-Z][a-z]{2} \d{4})"
)


_TITLE_TAG = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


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


_FITZ_BOLD_FLAG = 16


def _inked_size(spans: list[dict[str, Any]]) -> float:
    return max((span["size"] for span in spans if span.get("text", "").strip()), default=0.0)


def _body_size(spans: list[dict[str, Any]]) -> float:
    """Type size weighted by characters, so small caps count at their small size.

    A small-caps section heading sets one capital per word in type larger
    than the title, which would otherwise outrank the title.
    """
    inked = [(span["size"], len(span["text"].strip())) for span in spans if span.get("text", "").strip()]
    chars = sum(length for _, length in inked)
    return sum(size * length for size, length in inked) / chars


def _horizontal_lines(block: dict[str, Any]) -> list[list[dict[str, Any]]]:
    # Preprint servers stamp a rotated identifier in the margin in larger type
    # than the title.
    return [
        line.get("spans", [])
        for line in block.get("lines", [])
        if tuple(line.get("dir", (1, 0))) == (1, 0) and _inked_size(line.get("spans", []))
    ]


def _title_text(lines: list[list[dict[str, Any]]], page_text: str) -> str:
    # Word spaces can be spans of their own, so spans join with nothing between.
    text = "\n".join("".join(span.get("text", "") for span in spans) for spans in lines)

    # A hyphen at a title's line end is usually the compound's own, as in
    # "Retrieval-augmented". It splits one word only when the page spells
    # that word whole, as an abstract does with "pyramidal".
    def join(match: re.Match[str]) -> str:
        whole = match[1] + match[2]
        if re.search(rf"\b{re.escape(whole)}\b", page_text, re.IGNORECASE):
            return whole
        return f"{match[1]}-{match[2]}"

    title = " ".join(re.sub(r"(\w+)-[ \t]*\n[ \t]*(\w+)", join, text).split())
    return title if 10 < len(title) < 300 else ""


def _pdf_layout_title(page: Any) -> str:
    """Title from the first-page block set in the largest horizontal type.

    Within that block, every line set near the largest size is kept whole,
    since small caps put most letters of a title in smaller spans than its
    capitals.
    """
    best_size = 0.0
    best_lines: list[list[dict[str, Any]]] = []
    for block in page.get_text("dict").get("blocks", []):
        lines = _horizontal_lines(block)
        if not lines:
            continue
        size = max(_body_size(spans) for spans in lines)
        if size > best_size:
            best_size = size
            best_lines = lines
    top = max((_inked_size(spans) for spans in best_lines), default=0.0)
    return _title_text(
        [spans for spans in best_lines if _inked_size(spans) >= 0.9 * top], page.get_text()
    )


def _pdf_bold_title(page: Any) -> str:
    """Title from the first mostly bold block in the top third of the page.

    Some journal styles set the title in bold at body size, so the largest
    type on the page belongs to the body text.
    """
    for block in page.get_text("dict").get("blocks", []):
        if block.get("bbox", (0, 0, 0, 0))[1] > page.rect.height / 3:
            continue
        lines = _horizontal_lines(block)
        inked = [span for spans in lines for span in spans if span.get("text", "").strip()]
        bold = sum(len(span["text"]) for span in inked if span.get("flags", 0) & _FITZ_BOLD_FLAG)
        if 2 * bold > sum(len(span["text"]) for span in inked):
            title = _title_text(lines, page.get_text())
            if title:
                return title
    return ""


# Document templates leave their placeholders in the PDF title field: the bare
# word "Title", a style hint, a font note, or only the document date. Office's
# print to PDF writes the app name and the file name instead.
_PDF_PLACEHOLDER_TITLE = re.compile(
    r"^title$|style here\W*\)$|\(\s*[\w ]+\d+(?:\.\d+)?\s*pt\s*\)$|^[a-z]+ \d{1,2}, \d{4}$"
    r"|^microsoft (?:word|powerpoint|excel) - ",
    re.IGNORECASE,
)


def _pdf_creation_date(metadata: dict[str, Any]) -> str | None:
    # PDF dates look like D:20251029105853-04'00'.
    match = re.match(r"D:(\d{4})(\d{2})(\d{2})", metadata.get("creationDate") or "")
    if match is None:
        return None
    try:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3))).isoformat()
    except ValueError:
        return None


# MuPDF is not thread-safe and pages are parsed in worker threads, so one
# document is read at a time. Reading several at once needs a process each.
_PDF_LOCK = threading.Lock()


def _parse_pdf(data: bytes) -> _ExtractionResult:
    try:
        import fitz

        with _PDF_LOCK:
            doc = fitz.open(stream=data, filetype="pdf")
            try:
                metadata = doc.metadata or {}
                title = (metadata.get("title") or "").strip()
                if _PDF_PLACEHOLDER_TITLE.search(title):
                    title = ""
                if not title and len(doc) > 0:
                    title = _pdf_layout_title(doc[0]) or _pdf_bold_title(doc[0])
                # A long report is read from the front until the text cap is
                # full, which keeps its summary and opening chapters.
                full_text: list[str] = []
                length = 0
                for page in doc:
                    page_text = page.get_text()
                    full_text.append(page_text)
                    length += len(page_text)
                    if length >= _MAX_EXTRACTED_CHARS:
                        break
                text = _cap_text("\n".join(full_text))
                if not text:
                    raise _ParseError("pdf_parse_failed", "Empty PDF text")
                return _ExtractionResult(
                    title=title, text=text, published_at=_pdf_creation_date(metadata)
                )
            finally:
                doc.close()
    except _ParseError:
        raise
    except Exception as exc:
        raise _ParseError("pdf_parse_failed", str(exc)) from exc


_MAX_ZIP_UNCOMPRESSED_BYTES = 100 * 1024 * 1024


def _check_zip_size(data: bytes) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(info.file_size for info in archive.infolist()) > _MAX_ZIP_UNCOMPRESSED_BYTES:
            raise _ParseError("non_text_content", "Archive exceeds uncompressed size limit")


_META_CHARSET = re.compile(
    rb'<meta[^>]+charset\s*=\s*["\']?\s*([A-Za-z0-9._-]+)',
    re.IGNORECASE,
)


def _decode_text_bytes(
    data: bytes, charset: str | None, *, inspect_html_meta: bool = False
) -> str:
    if charset:
        try:
            return data.decode(charset, errors="replace").lstrip("\ufeff")
        except LookupError:
            pass
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    if inspect_html_meta:
        meta = _META_CHARSET.search(data[:4096])
        if meta:
            declared = meta.group(1).decode("ascii", errors="ignore").strip()
            if declared:
                try:
                    return data.decode(declared, errors="replace").lstrip("\ufeff")
                except LookupError:
                    pass
    try:
        import chardet

        detected = chardet.detect(data[:32768]).get("encoding")
        if detected:
            return data.decode(detected, errors="replace").lstrip("\ufeff")
    except Exception:
        pass
    return data.decode("utf-8-sig", errors="replace")


def _iter_docx_blocks(container: Any, qn: Any) -> Iterable[Any]:
    w_p = qn("w:p")
    w_tbl = qn("w:tbl")
    w_sdt = qn("w:sdt")
    w_sdt_content = qn("w:sdtContent")
    for child in container:
        if child.tag in (w_p, w_tbl):
            yield child
        elif child.tag == w_sdt:
            content = child.find(w_sdt_content)
            if content is not None:
                yield from _iter_docx_blocks(content, qn)


def _docx_paragraph_text(paragraph: Any, qn: Any) -> str:
    w_t = qn("w:t")
    w_br = qn("w:br")
    w_cr = qn("w:cr")
    w_tab = qn("w:tab")
    parts: list[str] = []
    for node in paragraph.iter():
        if node.tag == w_t:
            parts.append(node.text or "")
        elif node.tag in (w_br, w_cr):
            parts.append("\n")
        elif node.tag == w_tab:
            parts.append(" ")
    return "".join(parts).strip()


def _parse_docx(data: bytes) -> _ExtractionResult:
    try:
        _check_zip_size(data)
        from docx import Document
        from docx.oxml.ns import qn

        doc = Document(io.BytesIO(data))
        title = (doc.core_properties.title or "").strip()
        lines: list[str] = []
        chars = 0
        for child in _iter_docx_blocks(doc.element.body, qn):
            if chars >= _MAX_EXTRACTED_CHARS:
                break
            if child.tag == qn("w:p"):
                pending = [_docx_paragraph_text(child, qn)]
            else:
                pending = []
                for row in child.findall(qn("w:tr")):
                    cells: list[str] = []
                    for cell in row.findall(qn("w:tc")):
                        paragraphs = [
                            text
                            for p in cell.findall(qn("w:p"))
                            if (text := _docx_paragraph_text(p, qn))
                        ]
                        cell_text = " ".join(paragraphs) if paragraphs else _docx_paragraph_text(cell, qn)
                        if cell_text:
                            cells.append(cell_text)
                    if cells:
                        pending.append(" | ".join(cells))
            for line in pending:
                if not line or chars >= _MAX_EXTRACTED_CHARS:
                    continue
                lines.append(line)
                chars += len(line) + 1
        if not title and lines:
            for line in lines:
                if len(line) > 5:
                    title = line
                    break
        text = _cap_text("\n".join(lines))
        if not text:
            raise _ParseError("non_text_content", "Empty DOCX")
        return _ExtractionResult(title=title, text=text)
    except _ParseError:
        raise
    except Exception as exc:
        raise _ParseError("non_text_content", str(exc)) from exc


def _parse_xlsx(data: bytes) -> _ExtractionResult:
    try:
        _check_zip_size(data)
        from openpyxl import load_workbook

        wb = load_workbook(io.BytesIO(data), data_only=True, read_only=True)
        try:
            rows: list[str] = []
            non_empty = 0
            scanned = 0
            chars = 0
            max_scan = _MAX_XLSX_ROWS * 4
            for sheet in wb:
                for row in sheet.iter_rows(values_only=True):
                    scanned += 1
                    cells = [str(c) for c in row if c is not None]
                    if cells:
                        line = " | ".join(cells)
                        rows.append(line)
                        non_empty += 1
                        chars += len(line) + 1
                    if non_empty >= _MAX_XLSX_ROWS or chars >= _MAX_EXTRACTED_CHARS or scanned >= max_scan:
                        break
                if non_empty >= _MAX_XLSX_ROWS or chars >= _MAX_EXTRACTED_CHARS or scanned >= max_scan:
                    break
            text = _cap_text("\n".join(rows))
            if not text:
                raise _ParseError("non_text_content", "Empty XLSX")
            title = wb.properties.title or ""
        finally:
            wb.close()
        return _ExtractionResult(title=title, text=text)
    except _ParseError:
        raise
    except Exception as exc:
        raise _ParseError("non_text_content", str(exc)) from exc


def _parse_csv(data: bytes, charset: str | None = None) -> _ExtractionResult:
    try:
        text = _decode_text_bytes(data, charset)
        reader = csv.reader(io.StringIO(text))
        rows: list[str] = []
        chars = 0
        try:
            for row in reader:
                if row:
                    line = " | ".join(row)
                    rows.append(line)
                    chars += len(line) + 1
                    if chars >= _MAX_EXTRACTED_CHARS:
                        break
        except csv.Error:
            # A field past the reader's size limit, often an unclosed quote
            # that runs on to the end of the file, stops the parse; the file
            # is read as plain text so its rows still reach extraction.
            return _parse_plaintext(data, charset)
        text = _cap_text("\n".join(rows))
        if not text:
            raise _ParseError("non_text_content", "Empty CSV")
        return _ExtractionResult(title="", text=text)
    except _ParseError:
        raise
    except Exception as exc:
        raise _ParseError("non_text_content", str(exc)) from exc


def _parse_plaintext(data: bytes, charset: str | None = None) -> _ExtractionResult:
    text = _cap_text(_decode_text_bytes(data, charset))
    if not text:
        raise _ParseError("non_text_content", "Empty text file")
    return _ExtractionResult(title="", text=text)


def _parse_html(html: str) -> lxml.html.HtmlElement | None:
    # Plain lxml: a second BeautifulSoup tree per page costs about 20 times
    # more. UTF-8 bytes, because lxml rejects a str that carries an XML
    # encoding declaration. A fresh parser per call avoids sharing mutable
    # libxml2 parser state across worker threads.
    try:
        return lxml.html.fromstring(
            html.encode("utf-8"), parser=lxml.html.HTMLParser(encoding="utf-8")
        )
    except (ValueError, lxml.etree.ParserError):
        return None


def _first_meta_content(
    metas: list[lxml.html.HtmlElement], attribute: str, value: str
) -> str | None:
    target = value.lower()
    for meta in metas:
        if (meta.get(attribute) or "").strip().lower() == target:
            content = (meta.get("content") or "").strip()
            if content:
                return content
    return None


def _extract_links(
    html: str, base_url: str, document: lxml.html.HtmlElement | None = None
) -> list[PageLink]:
    """Outbound links with their anchor text, links to other hosts first.

    Links to other hosts are where a page cites its sources, so they lead;
    site chrome is dropped before the scan so menus do not fill the list.
    """
    doc = document if document is not None else _parse_html(html)
    if doc is None:
        return []
    for tag in doc.xpath("//nav|//header|//footer|//aside|//script|//style"):
        tag.drop_tree()
    try:
        base_host = (urlsplit(base_url).hostname or "").lower().rstrip(".").removeprefix("www.")
        resolve_from = base_url
    except ValueError:
        base_host = ""
        resolve_from = ""
    # A <base href> sets what relative links resolve against, as a browser
    # reads them; the page's own host still decides which links are internal.
    base = doc.find(".//base[@href]")
    if base is not None:
        try:
            declared = urljoin(base_url, (base.get("href") or "").strip())
        except ValueError:
            declared = ""
        if declared.lower().startswith(("http://", "https://")):
            resolve_from = declared
    external: list[PageLink] = []
    internal: list[PageLink] = []
    seen = {base_url}
    for anchor in doc.iter("a"):
        href = anchor.get("href")
        if not href:
            continue
        try:
            url = urljoin(resolve_from, href.strip()).split("#", 1)[0]
            if not url.lower().startswith(("http://", "https://")) or url in seen:
                continue
            host = (urlsplit(url).hostname or "").lower().rstrip(".").removeprefix("www.")
            if not host:
                continue
        except ValueError:
            continue
        text = " ".join(anchor.text_content().split())
        if len(text) < 3:
            continue
        seen.add(url)
        target = internal if host == base_host else external
        target.append(PageLink(url=url, text=text[:120]))
    return (external + internal)[:_MAX_PAGE_LINKS]


_JSONLD_DATE_KEYS = ("datePublished", "dateCreated", "dateModified", "uploadDate")


def _jsonld_date(data: Any, key: str) -> str | None:
    if isinstance(data, dict):
        pub = data.get(key)
        if isinstance(pub, str) and pub.strip():
            return pub.strip()
        graph = data.get("@graph")
        if isinstance(graph, list):
            return _jsonld_date(graph, key)
    elif isinstance(data, list):
        for item in data:
            found = _jsonld_date(item, key)
            if found:
                return found
    return None


def _extract_published_at(
    html: str, document: lxml.html.HtmlElement | None = None
) -> str | None:
    doc = document if document is not None else _parse_html(html)
    if doc is None:
        return None
    metas = list(doc.iter("meta"))

    og_time = _first_meta_content(metas, "property", "article:published_time")
    if og_time:
        return og_time

    jsonld: list[Any] = []
    for script in doc.iter("script"):
        media_type = (script.get("type") or "").split(";", 1)[0].strip().lower()
        if media_type != "application/ld+json":
            continue
        try:
            jsonld.append(json.loads(script.text or ""))
        except (json.JSONDecodeError, TypeError):
            continue
    # The first node that carries a date can be the page's WebPage or an
    # embedded video, so every node is searched for the publication date
    # before any is taken for a modified or upload date.
    for key in _JSONLD_DATE_KEYS:
        found = _jsonld_date(jsonld, key)
        if found:
            return found

    # Microdata marks the publication date on a meta or time element; the
    # first <time> below may be a clock in the site header.
    for node in doc.xpath("//*[@itemprop]"):
        if (node.get("itemprop") or "").strip().lower() == "datepublished":
            stamp = (node.get("content") or node.get("datetime") or "").strip()
            if stamp:
                return stamp

    meta_names = (
        # The Open Graph tag under name= instead of property=, and the
        # Highwire tag that journal pages carry.
        "article:published_time",
        "citation_publication_date",
        "date",
        "pubdate",
        "dc.date",
        "dc.date.issued",
        "prism.publicationDate",
        "sailthru.date",
        "parsely-pub-date",
        "datePublished",
        "dateModified",
        "uploadDate",
    )
    for meta_name in meta_names:
        content = _first_meta_content(metas, "name", meta_name)
        if content:
            return content

    for time_tag in doc.iter("time"):
        stamp = (time_tag.get("datetime") or "").strip()
        if stamp:
            return stamp

    return None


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


def _extract_site_name(
    html: str, document: lxml.html.HtmlElement | None = None
) -> str | None:
    doc = document if document is not None else _parse_html(html)
    if doc is None:
        return None
    content = _first_meta_content(list(doc.iter("meta")), "property", "og:site_name")
    cleaned = " ".join(content.split()) if content else ""
    return cleaned[:160] or None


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

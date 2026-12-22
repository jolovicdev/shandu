from __future__ import annotations

import re
import threading
from datetime import date
from typing import Any

from .constants import _MAX_EXTRACTED_CHARS
from .models import _ExtractionResult, _ParseError
from .text import _cap_text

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

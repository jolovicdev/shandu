"""DOCX, XLSX, CSV, and plain text files."""

from __future__ import annotations

import csv
import io
import zipfile
from collections.abc import Iterable, Iterator
from itertools import islice
from typing import Any

from .constants import (
    _MAX_EXTRACTED_CHARS,
    _MAX_XLSX_ROWS,
)
from .models import _ExtractionResult, _ParseError
from .text import _cap_text, _decode_text_bytes

_MAX_ZIP_UNCOMPRESSED_BYTES = 100 * 1024 * 1024


def _check_zip_size(data: bytes) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(info.file_size for info in archive.infolist()) > _MAX_ZIP_UNCOMPRESSED_BYTES:
            raise _ParseError("non_text_content", "Archive exceeds uncompressed size limit")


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
        title = title or next((line for line in lines if len(line) > 5), "")
        text = _cap_text("\n".join(lines))
        if not text:
            raise _ParseError("non_text_content", "Empty DOCX")
        return _ExtractionResult(title=title, text=text)
    except _ParseError:
        raise
    except Exception as exc:
        raise _ParseError("non_text_content", str(exc)) from exc


def _sheet_rows(workbook: Any) -> Iterator[tuple[Any, ...]]:
    for sheet in workbook:
        # Read-only mode stops at the dimensions the file declares, which some
        # writers leave at A1.
        sheet.reset_dimensions()
        yield from sheet.iter_rows(values_only=True)


def _parse_xlsx(data: bytes) -> _ExtractionResult:
    try:
        _check_zip_size(data)
        from openpyxl import load_workbook

        wb = load_workbook(io.BytesIO(data), data_only=True, read_only=True)
        try:
            rows: list[str] = []
            chars = 0
            for row in islice(_sheet_rows(wb), _MAX_XLSX_ROWS * 4):
                cells = [str(c) for c in row if c is not None]
                if cells:
                    line = " | ".join(cells)
                    rows.append(line)
                    chars += len(line) + 1
                    if len(rows) >= _MAX_XLSX_ROWS or chars >= _MAX_EXTRACTED_CHARS:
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

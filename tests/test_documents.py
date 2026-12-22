from __future__ import annotations

import io
import zipfile

import pytest
from docx import Document
from openpyxl import Workbook

from shandu.services.scrape.documents import _parse_csv, _parse_docx, _parse_plaintext, _parse_xlsx


def test_parse_docx_extracts_title_and_text() -> None:
    document = Document()
    document.add_heading("DOCX Title", 0)
    document.add_paragraph("This is a paragraph.")
    buffer = io.BytesIO()
    document.save(buffer)
    buffer.seek(0)
    result = _parse_docx(buffer.read())
    assert result.title == "DOCX Title"
    assert "paragraph" in result.text


def _docx_bytes(build) -> bytes:
    document = Document()
    build(document)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_parse_docx_keeps_paragraphs_and_tables_in_order() -> None:
    def build(document: Document) -> None:
        document.add_paragraph("Intro paragraph here.")
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Name"
        table.cell(0, 1).text = "Value"
        table.cell(1, 0).text = "Alice"
        table.cell(1, 1).text = "100"
        document.add_paragraph("Closing paragraph here.")

    result = _parse_docx(_docx_bytes(build))

    assert result.text.splitlines() == [
        "Intro paragraph here.",
        "Name | Value",
        "Alice | 100",
        "Closing paragraph here.",
    ]


def test_parse_xlsx_extracts_rows() -> None:
    wb = Workbook()
    ws = wb.active
    ws.append(["Name", "Value"])
    ws.append(["Alice", 100])
    buffer = io.BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    result = _parse_xlsx(buffer.read())
    assert "Alice | 100" in result.text


def test_parse_csv_extracts_rows() -> None:
    result = _parse_csv(b"Name,Value\nAlice,100\nBob,200")
    assert "Alice | 100" in result.text
    assert "Bob | 200" in result.text


@pytest.mark.parametrize(
    "data",
    [
        b'id,abstract\n1,"' + b"long abstract text " * 8000 + b'"\n2,short\n',
        b'id,name\n1,"Smith, John\n' + b"2,row after the stray quote\n" * 6000,
    ],
)
def test_parse_csv_reads_as_text_when_a_field_outgrows_the_csv_reader(data: bytes) -> None:
    result = _parse_csv(data)
    assert result.text.startswith("id,")
    assert "Smith" in result.text or "long abstract text" in result.text


def test_parse_plaintext_extracts_text() -> None:
    result = _parse_plaintext(b"Hello world")
    assert result.text == "Hello world"


def test_parse_xlsx_reads_past_an_understated_sheet_dimension() -> None:
    workbook = Workbook()
    workbook.active.append(["Name", "Value"])
    workbook.active.append(["Alice", 100])
    saved = io.BytesIO()
    workbook.save(saved)
    patched = io.BytesIO()
    with zipfile.ZipFile(saved) as source, zipfile.ZipFile(patched, "w") as target:
        for info in source.infolist():
            data = source.read(info)
            if info.filename == "xl/worksheets/sheet1.xml":
                data = data.replace(b'<dimension ref="A1:B2"', b'<dimension ref="A1"')
            target.writestr(info, data)

    assert _parse_xlsx(patched.getvalue()).text == "Name | Value\nAlice | 100"

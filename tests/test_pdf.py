from __future__ import annotations

import fitz
import pytest

from shandu.services.scrape.pdf import _parse_pdf


def test_parse_pdf_extracts_title_and_text() -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "PDF Document Title")
    page.insert_text((72, 100), "This is the body text of the PDF document.")
    data = doc.tobytes()
    result = _parse_pdf(data)
    assert result.title == "PDF Document Title"
    assert "body text" in result.text


def test_parse_pdf_reads_a_long_report_from_the_front() -> None:
    doc = fitz.open()
    for number in range(260):
        doc.new_page().insert_text((72, 72), f"Chapter text on page {number}.")

    result = _parse_pdf(doc.tobytes())

    assert "Chapter text on page 0." in result.text
    assert "Chapter text on page 259." in result.text


def test_parse_pdf_prefers_largest_type_for_title_and_reads_creation_date() -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Proceedings of the 2025 Conference, pages 1-17", fontsize=8)
    page.insert_text((72, 110), "Lookahead Caching for Long Contexts", fontsize=18)
    page.insert_text((300, 500), "preprint:2405.14366v2 7 Sep 2024", fontsize=24, rotate=90)
    page.insert_text((72, 150), "This is the body text of the paper.")
    doc.set_metadata({"creationDate": "D:20251029105853-04'00'"})
    result = _parse_pdf(doc.tobytes())
    assert result.title == "Lookahead Caching for Long Contexts"
    assert result.published_at == "2025-10-29"


def test_parse_pdf_reads_small_caps_titles_whole() -> None:
    doc = fitz.open()
    page = doc.new_page()
    # Small caps: capitals at 18 pt, the rest at 14 pt. The word space is set
    # in another font, so it comes out as a span of its own.
    for baseline, spans in [
        (100, [("SCB", 18), ("ENCH", 14), (": KV", 18), (" ", 18), ("C", 18), ("ACHE", 14)]),
        (121, [("L", 17.6), ("ONG", 14), ("-C", 17.6), ("ONTEXT", 14)]),
    ]:
        x = 72.0
        for text, size in spans:
            fontname = "tiro" if text == " " else "helv"
            page.insert_text((x, baseline), text, fontsize=size, fontname=fontname)
            x += fitz.get_text_length(text, fontsize=size, fontname=fontname)
    page.insert_text((72, 136), "Yucheng Li, Huiqiang Jiang", fontsize=10)
    result = _parse_pdf(doc.tobytes())
    assert result.title == "SCBENCH: KV CACHE LONG-CONTEXT"


@pytest.mark.parametrize(
    ("first", "second", "body", "title"),
    [
        (
            "Cache Compression by Pyra-",
            "midal Funneling",
            "Attention narrows in a pyramidal shape across layers.",
            "Cache Compression by Pyramidal Funneling",
        ),
        (
            "Retrieval-",
            "augmented Generation at Scale",
            "Retrieval-augmented generation grounds answers in documents.",
            "Retrieval-augmented Generation at Scale",
        ),
        (
            "Cache Compression: A Mini-",
            "Review of Methods",
            "This is the body text of the paper.",
            "Cache Compression: A Mini-Review of Methods",
        ),
    ],
)
def test_parse_pdf_joins_title_lines_broken_at_a_hyphen(
    first: str, second: str, body: str, title: str
) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), first, fontsize=18)
    page.insert_text((72, 121), second, fontsize=18)
    page.insert_text((72, 160), body)
    assert _parse_pdf(doc.tobytes()).title == title


def test_parse_pdf_skips_a_small_caps_heading_whose_capitals_outsize_the_title() -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 88), "External Technical Root Cause Analysis", fontsize=16)
    x = 72.0
    for text, size in [("I", 18), ("NTRODUCTION", 14.5)]:
        page.insert_text((x, 200), text, fontsize=size)
        x += fitz.get_text_length(text, fontsize=size)
    page.insert_text((72, 230), "This report elaborates on the information shared earlier.", fontsize=11)
    assert _parse_pdf(doc.tobytes()).title == "External Technical Root Cause Analysis"


def test_parse_pdf_reads_bold_titles_set_at_body_size() -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 50), "Draft version October 29, 2024", fontsize=8)
    page.insert_text((72, 110), "JWST Validates HST Distance Measurements", fontsize=10, fontname="hebo")
    page.insert_text((72, 140), "Adam G. Riess, Dan Scolnic", fontsize=9)
    body = "The distance ladder calibrates type Ia supernovae with Cepheids. " * 6
    page.insert_textbox(fitz.Rect(72, 420, 540, 700), body, fontsize=10.1)
    result = _parse_pdf(doc.tobytes())
    assert result.title == "JWST Validates HST Distance Measurements"


def test_parse_pdf_never_takes_a_lower_bold_heading_for_the_title() -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 110), "A Title Set in Regular Type", fontsize=10)
    page.insert_text((72, 400), "1. Introduction and Motivation", fontsize=10, fontname="hebo")
    body = "The distance ladder calibrates type Ia supernovae with Cepheids. " * 6
    page.insert_textbox(fitz.Rect(72, 420, 540, 700), body, fontsize=10.1)
    assert _parse_pdf(doc.tobytes()).title != "1. Introduction and Motivation"


@pytest.mark.parametrize(
    "placeholder",
    [
        "Title",
        "Title (Use “Title” style here)",
        "Acknowledgement Title (Trebuchet MS Bold 15 pt)",
        "July 7, 2020",
        "Microsoft PowerPoint - EASD25 CVOT Symposium_Lilly Deck_FINAL_18SEP2025",
        "Microsoft Word - field_trial_v2.docx",
    ],
)
def test_parse_pdf_ignores_template_placeholder_titles(placeholder: str) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 110), "Heat Pump Field Trial Results", fontsize=18)
    page.insert_text((72, 150), "This is the body text of the report.")
    doc.set_metadata({"title": placeholder})
    result = _parse_pdf(doc.tobytes())
    assert result.title == "Heat Pump Field Trial Results"

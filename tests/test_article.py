from __future__ import annotations

import io
from unittest import mock

import pytest
from bs4 import BeautifulSoup
from docx import Document

from shandu.services.scrape.article import (
    _extract_html,
    _extract_with_bs4,
    _extract_with_readability,
    _extract_with_trafilatura,
    _soup_to_blocks,
    _trafilatura_xml_to_blocks,
)
from shandu.services.scrape.documents import _parse_docx
from shandu.services.scrape.page_metadata import _extract_published_at
from shandu.services.scrape.response import _detect_fetch_error


def _long_html(title: str = "Title", words: int = 100) -> str:
    text = " ".join(["word"] * words)
    return f"<html><head><title>{title}</title></head><body><article><h1>{title}</h1><p>{text}</p><p>{text}</p></article></body></html>"


@pytest.mark.parametrize(
    "extract,title",
    [
        (_extract_with_trafilatura, "Trafilatura Article"),
        (_extract_with_readability, "Readability Article"),
        (_extract_with_bs4, "BS4 Article"),
    ],
)
def test_extract_backends_return_title_text_and_blocks(extract, title) -> None:
    result = extract(_long_html(title, words=100))
    assert result is not None
    assert result.title == title
    assert len(result.text.split()) >= 100
    assert len(result.blocks) > 0


def test_extract_html_captures_og_site_name() -> None:
    html = (
        '<html><head><title>Article</title>'
        '<meta property="og:site_name" content="Example News" />'
        "</head><body><article><h1>Article</h1>"
        f"<p>{' '.join(['word'] * 120)}</p></article></body></html>"
    )

    assert _extract_html(html).site_name == "Example News"
    assert _extract_html(_long_html("No Site Name", words=120)).site_name is None


def test_extract_cascade_prefers_trafilatura_then_readability_then_bs4() -> None:
    result = _extract_html(_long_html("Cascade", words=120))
    assert result.title == "Cascade"
    assert len(result.text.split()) >= 120


def test_trafilatura_returns_none_for_short_content() -> None:
    html = "<html><body><article><p>Short text.</p></article></body></html>"
    assert _extract_with_trafilatura(html) is None


def test_readability_returns_none_for_short_content() -> None:
    html = "<html><body><article><p>Short text.</p></article></body></html>"
    assert _extract_with_readability(html) is None


def test_soup_to_blocks_emits_nested_text_once() -> None:
    soup = BeautifulSoup(
        "<article>"
        "<ul><li><p>list item text</p></li></ul>"
        "<blockquote><p>quoted text</p></blockquote>"
        "<pre><code>code text</code></pre>"
        "<table><tr><td><p>cell text</p></td></tr></table>"
        "</article>",
        "lxml",
    )

    texts = [block.text for block in _soup_to_blocks(soup)]

    assert texts == [
        "list item text",
        "quoted text",
        "code text",
        "cell text",
    ]


def test_trafilatura_xml_to_blocks_skips_nested_nodes() -> None:
    xml_str = (
        "<doc><main>"
        "<quote><p>quoted text</p></quote>"
        "<table><row><cell><p>cell text</p></cell></row></table>"
        "</main></doc>"
    )

    blocks = _trafilatura_xml_to_blocks(BeautifulSoup(xml_str, "lxml-xml"))

    assert [(block.type, block.text) for block in blocks] == [
        ("blockquote", "quoted text"),
        ("table", "cell text"),
    ]


def test_trafilatura_extracts_title_date_and_blocks_in_one_pass() -> None:
    filler = " ".join(["word"] * 80)
    xml_str = (
        '<doc title="Mocked Title" date="2026-03-01"><main>'
        "<head>Mocked Title</head>"
        f"<p>{filler}</p>"
        "</main></doc>"
    )
    with mock.patch("trafilatura.extract", return_value=xml_str) as extract:
        result = _extract_with_trafilatura("<html></html>")

    assert extract.call_count == 1
    assert result is not None
    assert result.title == "Mocked Title"
    assert result.published_at == "2026-03-01"
    assert [block.type for block in result.blocks] == ["heading", "paragraph"]
    assert len(result.text.split()) >= 80


def test_extract_html_takes_a_latexml_title_without_its_author_footnote() -> None:
    body = " ".join(["The outage began when one content update reached every sensor."] * 12)
    html = (
        "<html><head><title>Channel File 291: An Engineering Analysis</title></head><body>"
        '<article class="ltx_document"><h1 class="ltx_title ltx_title_document">'
        "Channel File 291: An Engineering Analysis"
        '<span class="ltx_pubnotes"><span class="ltx_role_thanks">'
        "Thanks: The author is with Purdue University.</span></span></h1>"
        f"<p>{body}</p></article></body></html>"
    )
    assert _extract_html(html).title == "Channel File 291: An Engineering Analysis"


def test_extract_html_keeps_the_spaces_where_a_latexml_title_breaks_lines() -> None:
    body = " ".join(["Query visibility changes how compression methods rank."] * 12)
    html = (
        "<html><head><title>How Query Visibility ChangesKV-Cache Rankings:A Matched Audit"
        '</title></head><body><article class="ltx_document">'
        '<h1 class="ltx_title ltx_title_document">How Query Visibility Changes\n'
        '<br class="ltx_break">KV-Cache Rankings:<br class="ltx_break">A Matched\N{ZERO WIDTH SPACE} Audit'
        '<span class="ltx_note ltx_role_thanks"><sup>1</sup>Work done at a lab.</span>'
        ' at <math alttext="z=10"><semantics><mi>z</mi><mo>=</mo><mn>10</mn>'
        '<annotation encoding="application/x-tex">z=10</annotation></semantics></math></h1>'
        f"<p>{body}</p></article></body></html>"
    )
    assert _extract_html(html).title == (
        "How Query Visibility Changes KV-Cache Rankings: A Matched Audit at z=10"
    )


def test_extract_html_dates_arxiv_paper_from_version_stamp() -> None:
    html = _long_html("Streaming Models", words=200).replace(
        "<body>", "<body><div>arXiv:2309.17453v4 [cs.CL] 07 Apr 2024</div>", 1
    )
    assert "arXiv:2309" in html
    assert _extract_html(html).published_at == "2024-04-07"


def test_extract_html_never_dates_a_page_by_its_copyright_footer() -> None:
    footer = "<footer><p>Copyright © 2025 Example Media Group. All rights reserved.</p></footer>"
    undated = _long_html("Guide", words=200).replace("</body>", f"{footer}</body>", 1)
    assert _extract_html(undated).published_at is None

    dated = undated.replace(
        "<head>", '<head><meta property="article:published_time" content="2025-09-09">', 1
    )
    assert _extract_html(dated).published_at == "2025-09-09"


def test_extract_html_caps_long_successful_extraction() -> None:
    html = _long_html("Long Article", words=30000)
    result = _extract_html(html)
    assert len(result.text) <= 120_000


def test_extract_produces_structured_blocks() -> None:
    long_para = " ".join(["word"] * 60)
    html = (
        f"<html><body><article>"
        f"<h2>Heading</h2>"
        f"<p>{long_para}</p>"
        f"<p>{long_para}</p>"
        f"<ul><li>List item one with enough words.</li><li>List item two with enough words.</li></ul>"
        f"<blockquote>A quote that is long enough to pass the filter.</blockquote>"
        f"<pre><code>print(hello)</code></pre>"
        f"</article></body></html>"
    )
    result = _extract_with_bs4(html)
    types = [b.type for b in result.blocks]
    assert "heading" in types
    assert "paragraph" in types
    assert "list_item" in types
    assert "blockquote" in types
    assert "code" in types


def test_extraction_latexml_xml_declaration_empty_time_and_captcha_order() -> None:
    from shandu.services.scrape.article import _latexml_title
    from shandu.services.scrape.text import _decode_text_bytes

    xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<html><head><title>ChangesKV-Cache</title></head>'
        '<body><h1 class="ltx_title_document">Changes<br/>KV-Cache</h1></body></html>'
    )
    assert _latexml_title(xhtml) == "Changes KV-Cache"
    html_time = '<html><body><time datetime=""></time><time datetime="2025-04-01"></time></body></html>'
    assert _extract_published_at(html_time) == "2025-04-01"
    big_captcha = '<html><body>' + ("x" * 9000) + '<div class="cf-turnstile"></div></body></html>'
    assert _detect_fetch_error(big_captcha, "verify human") == "captcha"
    latin1 = "caf\xe9".encode("latin-1")
    assert "café" in _decode_text_bytes(latin1, None, inspect_html_meta=True)


def test_bs4_keeps_short_structured_page_and_non_arxiv_keeps_pub_date() -> None:
    from shandu.services.scrape.article import _extract_with_bs4
    from shandu.services.scrape.page_metadata import _extract_links

    # Short structured page with lines under 35 chars must not be wiped to empty_content.
    short_html = (
        "<html><head><title>Metrics</title></head><body><main>"
        "<h1>Latency</h1><p>P50: 12 ms</p><p>P99: 45 ms</p>"
        "<table><tr><th>Mode</th><th>ms</th></tr><tr><td>Fast</td><td>12</td></tr></table>"
        "</main></body></html>"
    )
    res = _extract_with_bs4(short_html)
    assert "P50: 12 ms" in res.text
    assert "Fast | 12" in res.text

    # Non-arXiv article citing an arXiv version stamp keeps its own publication date.
    blog_body = " ".join(["This 2026 review evaluates prior quantization studies in depth."] * 15)
    blog_html = (
        '<html><head><meta property="article:published_time" content="2026-05-15">'
        "<title>2026 Quantization Review</title></head><body><article>"
        f"<p>{blog_body} See arXiv:2309.17453v4 [cs.CL] 07 Apr 2024 for details.</p>"
        "</article></body></html>"
    )
    assert _extract_html(blog_html).published_at == "2026-05-15"

    # Hostless http:///path links are dropped, and malformed base_url does not crash.
    links = _extract_links(
        '<html><body><a href="http:///path">triple slash</a>'
        '<a href="https://good.example/doc">valid target</a></body></html>',
        "http://[invalid",
    )
    assert [link.url for link in links] == ["https://good.example/doc"]

    # DOCX table cells with multiple paragraphs and <w:br/> keep word separation.

    doc = Document()
    p = doc.add_paragraph("Line one")
    p.runs[0].add_break()
    p.add_run("Line two")
    table = doc.add_table(rows=1, cols=1)
    cell = table.cell(0, 0)
    cell.text = "First para"
    cell.add_paragraph("Second para")
    buf = io.BytesIO()
    doc.save(buf)
    parsed = _parse_docx(buf.getvalue())
    assert "Line one\nLine two" in parsed.text
    assert "First para Second para" in parsed.text


def test_readability_leaves_an_untitled_page_untitled() -> None:
    html = f"<html><body><article><p>{' '.join(['word'] * 120)}</p></article></body></html>"
    result = _extract_with_readability(html)
    assert result is not None
    assert result.title == ""


def test_soup_to_blocks_emits_a_nested_table_once() -> None:
    soup = BeautifulSoup(
        "<table><tr><td>menu</td><td><table><tr><td>cell text</td></tr></table></td></tr></table>",
        "lxml",
    )
    assert [block.text for block in _soup_to_blocks(soup)] == ["menu | cell text"]

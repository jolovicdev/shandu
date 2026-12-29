from __future__ import annotations

import pytest

from shandu.services.normalize import printable
from shandu.services.scrape.text import _decode_text_bytes

_SENTENCE = "Sales rose 5\u201310% in 1990\u20131995, and it\u2019s \u201cfine\u201d."


@pytest.mark.parametrize("label", ["iso-8859-1", "ISO-8859-1", "latin1", "us-ascii", "iso-8859-9"])
def test_a_page_labelled_latin_1_keeps_its_windows_dashes_and_quotes(label) -> None:
    data = _SENTENCE.encode("cp1252")
    page = f'<meta charset="{label}">'.encode() + data

    assert _decode_text_bytes(data, label) == _SENTENCE
    assert _decode_text_bytes(page, None, inspect_html_meta=True).endswith(_SENTENCE)


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        # Text a search API or a PDF hands over already decoded as Latin-1.
        (_SENTENCE.encode("cp1252").decode("latin-1"), _SENTENCE),
        ("and so on\x85", "and so on\u2026"),
        ("France,12\rSpain,34\r\nItaly,56", "France,12\nSpain,34\nItaly,56"),
        ("page 2023\x0c12 items", "page 2023\n12 items"),
        ("a\x1b[31mb\x00c\x81d", "a[31mbcd"),
        ("launch \ud83d day \U0001f680", "launch  day \U0001f680"),
        ("a\tb\nc", "a\tb\nc"),
    ],
)
def test_dropping_unprintable_characters_joins_no_words_or_numbers(text, shown) -> None:
    assert printable(text) == shown

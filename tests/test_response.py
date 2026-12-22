from __future__ import annotations

import pytest

from shandu.services.scrape.response import _detect_fetch_error


def test_detect_fetch_error_detects_paywall() -> None:
    html = '<html><body><div class="paywall">Subscribe to read more.</div></body></html>'
    assert _detect_fetch_error(html, "") == "paywall"


def test_detect_fetch_error_detects_captcha() -> None:
    html = '<html><body><div class="g-recaptcha"></div></body></html>'
    assert _detect_fetch_error(html, "") == "captcha"


def test_detect_fetch_error_detects_empty_js_shell() -> None:
    html = '<html><body>' + ' ' * 9000 + '<div id="root"></div></body></html>'
    assert _detect_fetch_error(html, "") == "empty_js_shell"


@pytest.mark.parametrize(
    "html,text",
    [
        (
            "<html><body><p>This is a normal page with plenty of content.</p></body></html>",
            "normal content here",
        ),
        (
            "<html><body><article><p>"
            + " ".join(["word"] * 120)
            + "</p></article><script>g-recaptcha</script></body></html>",
            " ".join(["word"] * 120),
        ),
    ],
)
def test_detect_fetch_error_returns_none_for_benign_pages(html, text) -> None:
    assert _detect_fetch_error(html, text) is None


@pytest.mark.parametrize(
    "title",
    [
        "EIA - Sorry! Unexpected Error",
        "Indisponibilité du site Web d’Hydro-Québec à partir de l’étranger | Hydro-Québec",
        "404 Not Found",
        "Page not found | Example Utility",
    ],
)
def test_detect_fetch_error_flags_short_error_pages(title) -> None:
    text = "Our website is temporarily unavailable. Please try again later. " * 8
    html = f"<html><head><title>{title}</title></head><body><p>{text}</p></body></html>"

    assert _detect_fetch_error(html, text) == "error_page"


def test_detect_fetch_error_keeps_long_pages_whose_title_mentions_errors() -> None:
    text = " ".join(["measured"] * 400)
    html = (
        "<html><head><title>Why sizing errors leave heat pumps unavailable at night</title>"
        f"</head><body><p>{text}</p></body></html>"
    )

    assert _detect_fetch_error(html, text) is None


def test_a_cookie_wall_is_not_a_page() -> None:
    html = "<html><body><p>Checking your browser... Cookies must be enabled.</p></body></html>"

    assert _detect_fetch_error(html, "Checking your browser...") == "captcha"

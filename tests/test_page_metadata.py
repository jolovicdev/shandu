from __future__ import annotations

from unittest import mock

import pytest

from shandu.services.scrape.page_metadata import _extract_published_at, _extract_site_name


@pytest.mark.parametrize(
    "head,expected",
    [
        (
            '<meta name="prism.publicationDate" content="2024-03-01">'
            '<meta name="sailthru.date" content="2024-03-02">',
            "2024-03-01",
        ),
        (
            '<meta name="dc.date.issued" content="2024-04-01">',
            "2024-04-01",
        ),
        (
            '<meta name="parsely-pub-date" content="2024-05-01">',
            "2024-05-01",
        ),
        (
            '<script type="application/ld+json">{"uploadDate":"2024-06-01"}</script>',
            "2024-06-01",
        ),
    ],
)
def test_extract_published_at_finds_known_sources(head, expected) -> None:
    html = f"<html><head>{head}</head><body></body></html>"
    assert _extract_published_at(html) == expected


@pytest.mark.parametrize(
    "head,expected",
    [
        (
            '<script type="application/ld+json">{"@graph": ['
            '{"@type": "WebPage", "dateModified": "2026-11-01"},'
            '{"@type": "Article", "datePublished": "2015-03-02"}]}</script>',
            "2015-03-02",
        ),
        (
            '<script type="application/ld+json">'
            '{"@type": "VideoObject", "uploadDate": "2026-10-10"}</script>'
            '<script type="application/ld+json">'
            '{"@type": "NewsArticle", "datePublished": "2012-05-05"}</script>',
            "2012-05-05",
        ),
        ('<meta name="citation_publication_date" content="2013/04/04">', "2013-04-04"),
        ('<meta itemprop="datePublished" content="2011-02-02">', "2011-02-02"),
        ('<meta name="article:published_time" content="2016-08-08">', "2016-08-08"),
    ],
)
def test_extract_published_at_prefers_the_publication_date_over_other_dates(
    head, expected
) -> None:
    html = (
        f"<html><head>{head}</head><body>"
        '<header><time datetime="2026-11-30">Today</time></header></body></html>'
    )
    assert _extract_published_at(html) == expected


def test_site_name_and_published_date_are_read_without_a_beautifulsoup_tree() -> None:
    html = (
        '<html><head><meta property="og:site_name" content="Example News">'
        '<meta property="article:published_time" content="2024-03-01"></head>'
        "<body></body></html>"
    )
    with mock.patch("bs4.BeautifulSoup.__init__", side_effect=AssertionError):
        assert _extract_site_name(html) == "Example News"
        assert _extract_published_at(html) == "2024-03-01"


def test_extract_links_leads_with_other_hosts_and_skips_site_chrome() -> None:
    from shandu.services.scrape.page_metadata import _extract_links

    html = """<html><body>
    <nav><a href="https://other.org/menu">Menu item</a></nav>
    <main><p>See <a href="/docs/spec">the spec page</a> and
    <a href="https://arxiv.org/abs/1">the paper</a>, <a href="#top">back to top</a>,
    <a href="mailto:a@b.org">mail us</a>, <a href="https://arxiv.org/abs/1#s2">same paper</a>,
    <a href="https://x.org/y">ok</a>, <a href="https://example.com:443/about">about the site</a></p></main>
    <footer><a href="https://other.org/legal">Legal notice</a></footer>
    </body></html>"""

    links = _extract_links(html, "https://example.com/post")

    assert [(link.url, link.text) for link in links] == [
        ("https://arxiv.org/abs/1", "the paper"),
        ("https://example.com/docs/spec", "the spec page"),
        ("https://example.com:443/about", "about the site"),
    ]


def test_extract_links_resolve_against_the_base_href() -> None:
    from shandu.services.scrape.page_metadata import _extract_links

    html = """<html><head><base href="/"></head><body><main>
    <a href="papers/a.pdf">The cited paper</a>
    <a href="https://cdn.example.com/b.pdf">Mirror of the paper</a>
    </main></body></html>"""

    links = _extract_links(html, "https://example.com/blog/2024/post")

    # The split into other hosts and this one is still by the page's host.
    assert [link.url for link in links] == [
        "https://cdn.example.com/b.pdf",
        "https://example.com/papers/a.pdf",
    ]


def test_malformed_urls_do_not_crash_scrape_links_or_contracts() -> None:
    from shandu.contracts import ResearchRequest
    from shandu.services.scrape.page_metadata import _extract_links
    from shandu.services.scrape.service import canonicalize_url
    from shandu.services.search import host_matches

    assert canonicalize_url("http://[invalid") == ""
    assert canonicalize_url("  HTTPS://Example.COM/Path#frag ") == "https://example.com/Path"
    assert host_matches("http://[invalid", ["example.com"]) is False
    links = _extract_links(
        '<html><body><a href="http://[invalid">bad</a><a href="https://good.example/a">Good link</a></body></html>',
        "https://base.example/",
    )
    assert [link.url for link in links] == ["https://good.example/a"]
    req = ResearchRequest(
        query="q",
        include_domains=["https://nature.com/login?next=https://evil.com"],
    )
    assert req.include_domains == ["nature.com"]


@pytest.mark.parametrize(
    "head",
    [
        '<meta name="date" content="May 3, 2024">',
        '<meta property="article:published_time" content="03/05/2024">'
        '<script type="application/ld+json">{"datePublished": "2024-05-03T23:00:00-05:00"}</script>',
        '<script type="application/ld+json">[{"datePublished": "soon"}, {"datePublished": "2024/05/03"}]</script>',
    ],
)
def test_extract_published_at_returns_the_first_readable_date_as_iso(head) -> None:
    assert _extract_published_at(f"<html><head>{head}</head><body></body></html>") == "2024-05-03"

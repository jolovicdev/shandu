"""What an HTML page says about itself: its date, its site, and its links."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any
from urllib.parse import urljoin, urlsplit

import lxml.etree
import lxml.html

from ..normalize import iso_date, normalize_host
from .constants import _MAX_PAGE_LINKS
from .models import PageLink

_TITLE_TAG = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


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
        base_host = normalize_host(urlsplit(base_url).hostname or "")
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
            host = normalize_host(urlsplit(url).hostname or "")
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


def _jsonld_values(data: Any, key: str) -> Iterator[Any]:
    if isinstance(data, dict):
        yield data.get(key)
        yield from _jsonld_values(data.get("@graph"), key)
    elif isinstance(data, list):
        for item in data:
            yield from _jsonld_values(item, key)


def _date_candidates(doc: lxml.html.HtmlElement) -> Iterator[Any]:
    """Every place a page states a date, the most trustworthy first."""
    metas = list(doc.iter("meta"))
    yield _first_meta_content(metas, "property", "article:published_time")

    jsonld: list[Any] = []
    for script in doc.iter("script"):
        media_type = (script.get("type") or "").split(";", 1)[0].strip().lower()
        if media_type != "application/ld+json":
            continue
        try:
            jsonld.append(json.loads(script.text or ""))
        except json.JSONDecodeError:
            continue
    # The first node that carries a date can be the page's WebPage or an
    # embedded video, so every node is searched for the publication date
    # before any is taken for a modified or upload date.
    for key in _JSONLD_DATE_KEYS:
        yield from _jsonld_values(jsonld, key)

    # Microdata marks the publication date on a meta or time element; the
    # first <time> below may be a clock in the site header.
    for node in doc.xpath("//*[@itemprop]"):
        if (node.get("itemprop") or "").strip().lower() == "datepublished":
            yield node.get("content") or node.get("datetime")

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
        yield _first_meta_content(metas, "name", meta_name)

    for time_tag in doc.iter("time"):
        yield time_tag.get("datetime")


def _extract_published_at(
    html: str, document: lxml.html.HtmlElement | None = None
) -> str | None:
    doc = document if document is not None else _parse_html(html)
    if doc is None:
        return None
    return next((found for raw in _date_candidates(doc) if (found := iso_date(raw))), None)


def _extract_site_name(
    html: str, document: lxml.html.HtmlElement | None = None
) -> str | None:
    doc = document if document is not None else _parse_html(html)
    if doc is None:
        return None
    content = _first_meta_content(list(doc.iter("meta")), "property", "og:site_name")
    cleaned = " ".join(content.split()) if content else ""
    return cleaned[:160] or None

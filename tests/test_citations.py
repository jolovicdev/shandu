from __future__ import annotations

from datetime import datetime, timezone

import pytest

from shandu.contracts import EvidenceRecord
from shandu.services.citations import build_citations

PAPER_TITLE = "The Illusion of Diminishing Returns: Measuring Long Horizon Execution"


def _record(
    evidence_id: str, url: str, title: str, credibility: float | None = None, **fields
) -> EvidenceRecord:
    defaults = {"confidence": 0.7, "snippet": "s", "extracted_text": "x"}
    return EvidenceRecord(
        evidence_id=evidence_id,
        task_id="t",
        query="q",
        requested_url=url,
        title=title,
        credibility_score=credibility,
        **{**defaults, **fields},
    )


def test_one_url_gets_one_numbered_entry_with_all_its_evidence() -> None:
    citations = build_citations(
        [
            _record("e1", "https://example.com/a", "Title A"),
            _record("e2", "https://example.com/a", "Title A Second Record"),
            _record("e3", "https://another.net/b", "Title B"),
        ]
    )

    assert [(entry.citation_id, entry.url, entry.evidence_ids) for entry in citations] == [
        (1, "https://example.com/a", ["e1", "e2"]),
        (2, "https://another.net/b", ["e3"]),
    ]


def test_the_access_date_is_the_day_the_page_was_fetched() -> None:
    fetched = datetime(2025, 3, 4, 12, tzinfo=timezone.utc)

    citations = build_citations(
        [_record("e1", "https://example.com/a", "Title A", fetched_at=fetched)]
    )

    assert citations[0].accessed_at == "2025-03-04"


def test_variants_of_one_work_merge() -> None:
    citations = build_citations(
        [
            _record("e1", "https://arxiv.org/abs/2509.09677", PAPER_TITLE),
            _record("e2", "https://arxiv.org/html/2509.09677", PAPER_TITLE),
            _record("e3", "https://mirror.example/paper", PAPER_TITLE),
        ]
    )

    assert [(entry.url, entry.evidence_ids) for entry in citations] == [
        ("https://arxiv.org/abs/2509.09677", ["e1", "e2", "e3"])
    ]


def test_a_journal_name_after_the_title_does_not_hide_a_copy() -> None:
    citations = build_citations(
        [
            _record("e1", "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/", PAPER_TITLE),
            _record(
                "e2",
                "https://link.springer.com/article/10.1186/s1",
                f"{PAPER_TITLE} - Journal of Nanobiotechnology",
                site_name="SpringerLink",
            ),
        ]
    )

    assert [entry.evidence_ids for entry in citations] == [["e1", "e2"]]


@pytest.mark.parametrize(
    ("first", "second", "site"),
    [
        ("2024", "2025", None),
        ("Germany", "France", None),
        ("Proceedings 2024", "Proceedings 2025", None),
        ("Example 2024", "Example 2025", "Example"),
    ],
)
def test_a_title_suffix_telling_two_works_apart_keeps_them_apart(first, second, site) -> None:
    title = "Annual review of electricity generation in Europe"

    citations = build_citations(
        [
            _record("e1", "https://energy.example/a", f"{title} - {first}", site_name=site),
            _record("e2", "https://energy.example/b", f"{title} - {second}", site_name=site),
        ]
    )

    assert [(entry.title, entry.evidence_ids) for entry in citations] == [
        (f"{title} - {first}", ["e1"]),
        (f"{title} - {second}", ["e2"]),
    ]


def test_short_titles_do_not_merge() -> None:
    citations = build_citations(
        [
            _record("e1", "https://sec.example/filings/a", "10-K"),
            _record("e2", "https://sec.example/filings/b", "10-K"),
        ]
    )

    assert len(citations) == 2


def test_weak_and_off_topic_pages_earn_no_reference() -> None:
    citations = build_citations(
        [
            _record("e1", "https://journal.example/a", "Strong Journal Article Title", 0.8),
            _record("e2", "https://blog.example/b", "Weak Blog Post Title Here", 0.2),
            _record("e3", "https://docs.example/c", "Unassessed Documentation Page"),
            _record("e4", "https://utility.example/d", "Electric Supply Rates", 0.6, confidence=0.2),
        ]
    )

    assert [entry.url for entry in citations] == [
        "https://journal.example/a",
        "https://docs.example/c",
    ]


def test_a_corpus_with_nothing_citable_keeps_every_page() -> None:
    citations = build_citations(
        [
            _record("e1", "https://blog.example/a", "First Weak Blog Post Title", 0.2),
            _record("e2", "https://feed.example/b", "Second Weak Feed Page Title", 0.1),
        ]
    )

    assert len(citations) == 2
    assert build_citations([]) == []


def test_titles_lose_line_breaks_and_a_bare_address_is_no_title() -> None:
    citations = build_citations(
        [
            _record("e1", "https://example.com/a", "Line One\nLine   Two Extended Title"),
            _record("e2", "https://example.com/b", "https://example.com/b"),
        ]
    )

    assert [entry.title for entry in citations] == [
        "Line One Line Two Extended Title",
        "example.com",
    ]


def test_markup_is_stripped_and_copies_differing_only_by_it_merge() -> None:
    citations = build_citations(
        [
            _record(
                "e1",
                "https://journal.example/doi/full/1",
                "Efficacy of <fc>GLP</fc>\u2010 1 agonists in trials",
            ),
            _record(
                "e2", "https://journal.example/doi/pdf/1", "Efficacy of GLP-1 agonists in trials"
            ),
        ]
    )

    assert [(entry.title, entry.evidence_ids) for entry in citations] == [
        ("Efficacy of GLP\u2010 1 agonists in trials", ["e1", "e2"])
    ]


def test_math_in_a_title_is_not_markup() -> None:
    title = "Achieving <1% Error with Latency >10ms in Models"

    assert build_citations([_record("e1", "https://example.com/a", title)])[0].title == title


def test_copies_of_one_paper_merge() -> None:
    evidence = [
        _record(
            "e1",
            "https://www.nature.com/articles/s41591-024-03453-1",
            "Bioaccumulation of microplastics in decedent human brains - Nature Medicine",
            site_name="Nature",
        ),
        _record(
            "e2",
            "https://www.nature.com/articles/s41591-024-03453-1.pdf",
            "Bioaccumulation of microplastics",
        ),
        _record(
            "e3",
            "https://www.science.org/doi/full/10.1126/science.adk1234",
            "Grid inertia in practice",
        ),
        _record("e4", "https://doi.org/10.1126/science.adk1234", "Science article"),
        _record("e5", "https://arxiv.org/abs/2401.01234v2", "Paper A abstract page"),
        _record("e6", "https://arxiv.org/pdf/2401.01234", "Paper A full text"),
        _record("e7", "https://journal.example/doi/10.1126/science.adk1234/full", "Full text view"),
        _record("e8", "https://doi.org/10.48550/arXiv.2401.01234", "Paper A record"),
        _record("e9", "https://data.example/report?id=1", "First data table"),
        _record("e10", "https://data.example/report?id=2", "Second data table"),
        _record("e11", "https://docs.vllm.ai/quantized_kvcache", "Quantized KV Cache"),
        _record("e12", "https://docs.sglang.io/quantized_kv_cache", "Quantized KV Cache"),
    ]

    citations = build_citations(evidence)

    assert [entry.evidence_ids for entry in citations] == [
        ["e1", "e2"],
        ["e3", "e4", "e7"],
        ["e5", "e6", "e8"],
        ["e9"],
        ["e10"],
        ["e11"],
        ["e12"],
    ]


def test_every_copy_of_an_rfc_merges() -> None:
    citations = build_citations(
        [
            _record("e1", "https://datatracker.ietf.org/doc/html/rfc9002", "RFC 9002"),
            _record("e2", "https://www.rfc-editor.org/rfc/rfc9002.txt", "rfc-editor.org"),
            _record("e3", "https://www.rfc-editor.org/rfc/rfc9000.html", "RFC 9000"),
        ]
    )

    assert [entry.evidence_ids for entry in citations] == [["e1", "e2"], ["e3"]]


@pytest.mark.parametrize(
    ("path", "same"),
    [
        ("www.rfc-editor.org/rfc/rfc9110", True),
        ("www.rfc-editor.org/rfc/pdfrfc/rfc9110.txt.pdf", True),
        ("www.rfc-editor.org/info/rfc9110", True),
        ("datatracker.ietf.org/doc/rfc9110/", True),
        ("datatracker.ietf.org/doc/html/rfc9110", True),
        ("tools.ietf.org/html/rfc9110", True),
        ("www.ietf.org/rfc/rfc9110.txt", True),
        ("www.rfc-editor.org/errata/rfc9110", False),
        ("www.rfc-editor.org/rfc/inline-errata/rfc9110.html", False),
        ("datatracker.ietf.org/doc/rfc9110/referencedby/", False),
    ],
)
def test_only_the_text_of_an_rfc_is_that_rfc(path, same) -> None:
    citations = build_citations(
        [
            _record("e1", "https://www.rfc-editor.org/rfc/rfc9110.html", "RFC 9110: HTTP Semantics"),
            _record("e2", f"https://{path}", "Another page title"),
        ]
    )

    assert len(citations) == (1 if same else 2)


def test_works_with_different_identifiers_stay_apart() -> None:
    title = "Coordinated grid inertia estimation across interconnected regions"
    urls = [
        "https://doi.org/10.1126/science.adk1111",
        "https://doi.org/10.1126/science.adk2222",
        "https://arxiv.org/abs/2401.01234v2",
        "https://arxiv.org/abs/2402.04321",
        "https://www.science.org/doi/full/10.1126/science.adk1111",
    ]

    citations = build_citations([_record(f"e{n}", url, title) for n, url in enumerate(urls, 1)])

    assert [entry.evidence_ids for entry in citations] == [["e1", "e3", "e5"], ["e2"], ["e4"]]


def test_every_copy_of_a_preprint_merges() -> None:
    title = "Neutralizing antibody responses to SARS-CoV-2 in convalescent patients"
    landing = "https://www.medrxiv.org/content/10.1101/2020.03.30.20047365"
    urls = [
        "https://doi.org/10.1101/2020.03.30.20047365",
        landing + "v2",
        landing + "v2.full",
        landing + "v2.full.pdf",
        landing + "v1.abstract",
        "https://www.biorxiv.org/content/10.1101/2021.01.15.426911v1",
    ]

    citations = build_citations([_record(f"e{n}", url, title) for n, url in enumerate(urls, 1)])

    assert [entry.evidence_ids for entry in citations] == [["e1", "e2", "e3", "e4", "e5"], ["e6"]]


def test_a_doi_redirect_merges_with_the_arxiv_page_it_lands_on() -> None:
    title = "PyramidKV Paper Title Long Enough"

    citations = build_citations(
        [
            _record(
                "e1",
                "https://doi.org/10.48550/arXiv.2406.02069v2",
                title,
                final_url="https://arxiv.org/abs/2406.02069v2",
            ),
            _record("e2", "https://arxiv.org/abs/2406.02069v2", title),
        ]
    )

    assert [entry.publisher for entry in citations] == ["arxiv.org"]


def test_a_lookalike_of_arxiv_is_another_site() -> None:
    citations = build_citations(
        [
            _record("e1", "https://arxiv.org/abs/2501.01234", "Original Paper Title"),
            _record("e2", "https://notarxiv.org/abs/2501.01234", "Unrelated Page on Lookalike"),
        ]
    )

    assert len(citations) == 2


def test_a_title_suffix_naming_the_publisher_is_dropped() -> None:
    pages = [
        ("https://www.crowdstrike.com/blog/report/", "Falcon Content Update Preliminary Report | CrowdStrike", None),
        ("https://blogs.microsoft.com/blog/help/", "Helping our customers through the outage - The Official Microsoft Blog", "The Official Microsoft Blog"),
        ("https://learn.microsoft.com/qmr", "Configure quick machine recovery - Windows Server", None),
        ("https://www.nature.com/articles/s41591-024-03453-1", "Bioaccumulation of microplastics in decedent human brains - Nature Medicine", "Nature"),
        ("https://www.crowdstrike.com/blog/", "Blog | CrowdStrike", None),
        ("https://x.com/somebody/status/1", "Thread on chip export rules - Xavier Lee", None),
        ("https://www.science.org/content/a", "Why grids lose inertia - Science and society explained", None),
        ("https://www.who.int/news/b", "Vaccines reach rural clinics in time - Who benefits?", None),
        ("https://www.bbc.co.uk/news/c", "Heatwave closes schools across the north - BBC", None),
        ("https://www.biorxiv.org/content/d", "Single-cell maps of the ageing retina | bioRxiv", None),
        ("https://www3.nhk.or.jp/news/e", "Major Grid Modernization Announced for Northern Japan - NHK World", None),
    ]

    citations = build_citations(
        [_record(f"e{n}", url, title, site_name=site) for n, (url, title, site) in enumerate(pages)]
    )

    assert [entry.title for entry in citations] == [
        "Falcon Content Update Preliminary Report",
        "Helping our customers through the outage",
        "Configure quick machine recovery - Windows Server",
        "Bioaccumulation of microplastics in decedent human brains",
        "Blog | CrowdStrike",
        "Thread on chip export rules - Xavier Lee",
        "Why grids lose inertia - Science and society explained",
        "Vaccines reach rural clinics in time - Who benefits?",
        "Heatwave closes schools across the north",
        "Single-cell maps of the ageing retina",
        "Major Grid Modernization Announced for Northern Japan",
    ]


def test_the_address_beats_a_one_word_section_title() -> None:
    citations = build_citations(
        [
            _record("e1", "https://www.eci.com/blog/crowdstrike-incident-what-happened-and-what-now", "Solutions"),
            _record("e2", "https://en.wikipedia.org/wiki/Microplastics", "Microplastics"),
            _record("e3", "https://www3.nhk.or.jp/news/tokyo-subway-accident-update", "東京地下鉄事故について"),
        ]
    )

    assert [entry.title for entry in citations] == [
        "Crowdstrike incident what happened and what now",
        "Microplastics",
        "東京地下鉄事故について",
    ]


def test_an_untitled_document_is_named_after_its_file() -> None:
    url = "https://gov.example/Documents/2025/Informe-no-confidencial-Comite-28A.pdf"

    citations = build_citations([_record("e1", url, "gov.example")])

    assert citations[0].title == "Informe no confidencial Comite 28A"


def test_untitled_documents_sharing_a_file_name_stay_apart() -> None:
    # The scraper titles a page that has no title with its address.
    first = "https://www.acme-energy.com/investors/2022/annual-report.pdf"
    second = "https://www.acme-energy.com/investors/2023/annual-report.pdf"

    citations = build_citations([_record("e1", first, first), _record("e2", second, second)])

    assert [(entry.url, entry.title) for entry in citations] == [
        (first, "Annual report"),
        (second, "Annual report"),
    ]


def test_lede_length_titles_are_capped() -> None:
    lede = "Grid operators estimate inertia across interconnected regions in real time " * 6
    unspaced = "研究" * 100

    long, cjk = build_citations(
        [
            _record("e1", "https://example.com/a", lede),
            _record("e2", "https://example.com/b", unspaced),
        ]
    )

    assert len(long.title) <= 160 and long.title.endswith("...")
    kept = long.title.removesuffix("...").split()
    assert lede.split()[: len(kept)] == kept
    assert cjk.title == unspaced[:157] + "..."


def test_the_publisher_is_the_site_name_or_else_the_host() -> None:
    citations = build_citations(
        [
            _record("e1", "https://news.example/articles/1", "A Named Publisher Article", site_name="Example News"),
            _record("e2", "https://www.bare.example/page", "A Page Without Site Metadata"),
        ]
    )

    assert [entry.publisher for entry in citations] == ["Example News", "bare.example"]


def test_documentation_heading_anchors_leave_titles() -> None:
    citations = build_citations(
        [
            _record("e1", "https://docs.vllm.ai/quantized-kv", "Quantized KV Cache¶"),
            _record("e2", "https://nvidia.github.io/attention", "Multi-Head, Multi-Query, and Group-Query Attention#"),
            _record("e3", "https://learn.example/csharp", "Getting started with C#"),
            _record("e4", "https://nvidia.github.io/blog", "Speed up inference with quantization in TRT-LLM#"),
        ]
    )

    assert [entry.title for entry in citations] == [
        "Quantized KV Cache",
        "Multi-Head, Multi-Query, and Group-Query Attention",
        "Getting started with C#",
        "Speed up inference with quantization in TRT-LLM",
    ]

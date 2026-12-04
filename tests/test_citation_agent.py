from __future__ import annotations

import asyncio

from shandu.agents.citation_agent import CitationAgent
from shandu.contracts import EvidenceRecord

PAPER_TITLE = "The Illusion of Diminishing Returns: Measuring Long Horizon Execution"


def _record(
    evidence_id: str,
    url: str,
    title: str,
    credibility: float | None = None,
    site_name: str | None = None,
) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=evidence_id,
        task_id="t",
        query="q",
        requested_url=url,
        title=title,
        site_name=site_name,
        snippet="s",
        extracted_text="x",
        confidence=0.7,
        credibility_score=credibility,
    )


def test_ledger_groups_shared_url_and_unions_evidence_ids() -> None:
    agent = CitationAgent()
    evidence = [
        _record("e1", "https://example.com/a", "Title A"),
        _record("e2", "https://example.com/a", "Title A Second Record"),
        _record("e3", "https://another.net/b", "Title B"),
    ]

    citations = asyncio.run(agent.build_citations("query", evidence))

    assert len(citations) == 2
    assert citations[0].citation_id == 1
    assert citations[1].citation_id == 2
    assert set(citations[0].evidence_ids) == {"e1", "e2"}


def test_ledger_contains_only_evidence_urls() -> None:
    agent = CitationAgent()
    evidence = [_record("e1", "https://good.example/a", "A Solid Article Title")]

    citations = asyncio.run(agent.build_citations("q", evidence))

    assert {entry.url for entry in citations} == {"https://good.example/a"}
    assert "https://invented.example/" not in {entry.url for entry in citations}
    known_ids = {item.evidence_id for item in evidence}
    for entry in citations:
        assert set(entry.evidence_ids) <= known_ids


def test_ledger_merges_same_work_variants_and_unions_ids() -> None:
    agent = CitationAgent()
    evidence = [
        _record("e1", "https://arxiv.org/abs/2509.09677", PAPER_TITLE),
        _record("e2", "https://arxiv.org/html/2509.09677", PAPER_TITLE),
        _record("e3", "https://mirror.example/paper", PAPER_TITLE),
    ]

    citations = asyncio.run(agent.build_citations("q", evidence))

    assert [entry.citation_id for entry in citations] == [1]
    assert citations[0].url == "https://arxiv.org/abs/2509.09677"
    assert set(citations[0].evidence_ids) == {"e1", "e2", "e3"}


def test_ledger_short_titles_do_not_merge() -> None:
    agent = CitationAgent()
    evidence = [
        _record("e1", "https://sec.example/filings/a", "10-K"),
        _record("e2", "https://sec.example/filings/b", "10-K"),
    ]

    citations = asyncio.run(agent.build_citations("q", evidence))

    assert len(citations) == 2


def test_low_credibility_evidence_left_out_of_ledger() -> None:
    agent = CitationAgent()
    evidence = [
        _record("e1", "https://journal.example/a", "Strong Journal Article Title", 0.8),
        _record("e2", "https://blog.example/b", "Weak Blog Post Title Here", 0.2),
        _record("e3", "https://docs.example/c", "Unassessed Documentation Page", None),
    ]

    citations = asyncio.run(agent.build_citations("q", evidence))

    assert {entry.url for entry in citations} == {
        "https://journal.example/a",
        "https://docs.example/c",
    }


def test_all_weak_corpus_keeps_full_ledger() -> None:
    agent = CitationAgent()
    evidence = [
        _record("e1", "https://blog.example/a", "First Weak Blog Post Title", 0.2),
        _record("e2", "https://feed.example/b", "Second Weak Feed Page Title", 0.1),
    ]

    citations = asyncio.run(agent.build_citations("q", evidence))

    assert len(citations) == 2


def test_ledger_sanitizes_titles() -> None:
    agent = CitationAgent()
    evidence = [
        _record("e1", "https://example.com/a", "Line One\nLine   Two Extended Title"),
        _record("e2", "https://example.com/b", "https://example.com/b"),
    ]

    citations = asyncio.run(agent.build_citations("q", evidence))

    by_url = {entry.url: entry for entry in citations}
    assert by_url["https://example.com/a"].title == "Line One Line Two Extended Title"
    assert by_url["https://example.com/b"].title == "example.com"


def test_ledger_strips_markup_and_merges_variants_that_differ_only_by_it() -> None:
    agent = CitationAgent()
    evidence = [
        _record("e1", "https://journal.example/doi/full/1", "Efficacy of <fc>GLP</fc>\u2010 1 agonists in trials"),
        _record("e2", "https://journal.example/doi/pdf/1", "Efficacy of GLP-1 agonists in trials"),
    ]

    citations = asyncio.run(agent.build_citations("q", evidence))

    assert [entry.title for entry in citations] == ["Efficacy of GLP\u2010 1 agonists in trials"]
    assert set(citations[0].evidence_ids) == {"e1", "e2"}


def test_ledger_merges_copies_of_one_paper() -> None:
    evidence = [
        _record(
            "e1",
            "https://www.nature.com/articles/s41591-024-03453-1",
            "Bioaccumulation of microplastics in decedent human brains - Nature Medicine",
            site_name="Nature",
        ),
        _record("e2", "https://www.nature.com/articles/s41591-024-03453-1.pdf", "Bioaccumulation of microplastics"),
        _record("e3", "https://www.science.org/doi/full/10.1126/science.adk1234", "Grid inertia in practice"),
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

    citations = asyncio.run(CitationAgent().build_citations("q", evidence))

    assert [entry.evidence_ids for entry in citations] == [
        ["e1", "e2"],
        ["e3", "e4", "e7"],
        ["e5", "e6", "e8"],
        ["e9"],
        ["e10"],
        ["e11"],
        ["e12"],
    ]


def test_ledger_keeps_works_apart_whose_identifiers_differ() -> None:
    title = "Coordinated grid inertia estimation across interconnected regions"
    evidence = [
        _record("e1", "https://doi.org/10.1126/science.adk1111", title),
        _record("e2", "https://doi.org/10.1126/science.adk2222", title),
        _record("e3", "https://arxiv.org/abs/2401.01234v2", title),
        _record("e4", "https://arxiv.org/abs/2402.04321", title),
        _record("e5", "https://www.science.org/doi/full/10.1126/science.adk1111", title),
    ]

    citations = asyncio.run(CitationAgent().build_citations("q", evidence))

    assert [entry.evidence_ids for entry in citations] == [["e1", "e3", "e5"], ["e2"], ["e4"]]


def test_ledger_merges_every_copy_of_a_biorxiv_preprint() -> None:
    title = "Neutralizing antibody responses to SARS-CoV-2 in convalescent patients"
    landing = "https://www.medrxiv.org/content/10.1101/2020.03.30.20047365"
    evidence = [
        _record("e1", "https://doi.org/10.1101/2020.03.30.20047365", title),
        _record("e2", landing + "v2", title),
        _record("e3", landing + "v2.full", title),
        _record("e4", landing + "v2.full.pdf", title),
        _record("e5", landing + "v1.abstract", title),
        _record("e6", "https://www.biorxiv.org/content/10.1101/2021.01.15.426911v1", title),
    ]

    citations = asyncio.run(CitationAgent().build_citations("q", evidence))

    assert [entry.evidence_ids for entry in citations] == [["e1", "e2", "e3", "e4", "e5"], ["e6"]]


def test_ledger_drops_a_title_suffix_that_names_the_publisher() -> None:
    agent = CitationAgent()
    evidence = [
        _record("e1", "https://www.crowdstrike.com/blog/report/", "Falcon Content Update Preliminary Report | CrowdStrike"),
        _record(
            "e2",
            "https://blogs.microsoft.com/blog/help/",
            "Helping our customers through the outage - The Official Microsoft Blog",
            site_name="The Official Microsoft Blog",
        ),
        _record("e3", "https://learn.microsoft.com/qmr", "Configure quick machine recovery - Windows Server"),
        _record(
            "e4",
            "https://www.nature.com/articles/s41591-024-03453-1",
            "Bioaccumulation of microplastics in decedent human brains - Nature Medicine",
            site_name="Nature",
        ),
        _record("e5", "https://www.crowdstrike.com/blog/", "Blog | CrowdStrike"),
        _record("e6", "https://x.com/somebody/status/1", "Thread on chip export rules - Xavier Lee"),
        _record("e7", "https://www.science.org/content/a", "Why grids lose inertia - Science and society explained"),
        _record("e8", "https://www.who.int/news/b", "Vaccines reach rural clinics in time - Who benefits?"),
        _record("e9", "https://www.bbc.co.uk/news/c", "Heatwave closes schools across the north - BBC"),
        _record("e10", "https://www.biorxiv.org/content/d", "Single-cell maps of the ageing retina | bioRxiv"),
    ]

    citations = asyncio.run(agent.build_citations("q", evidence))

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
    ]


def test_ledger_prefers_the_address_over_a_one_word_section_title() -> None:
    evidence = [
        _record("e1", "https://www.eci.com/blog/crowdstrike-incident-what-happened-and-what-now", "Solutions"),
        _record("e2", "https://en.wikipedia.org/wiki/Microplastics", "Microplastics"),
        _record("e3", "https://www3.nhk.or.jp/news/tokyo-subway-accident-update", "東京地下鉄事故について"),
    ]

    citations = asyncio.run(CitationAgent().build_citations("q", evidence))

    assert [entry.title for entry in citations] == [
        "Crowdstrike incident what happened and what now",
        "Microplastics",
        "東京地下鉄事故について",
    ]


def test_ledger_names_an_untitled_document_after_its_file() -> None:
    agent = CitationAgent()
    url = "https://gov.example/Documents/2025/Informe-no-confidencial-Comite-28A.pdf"

    citations = asyncio.run(agent.build_citations("q", [_record("e1", url, "gov.example")]))

    assert citations[0].title == "Informe no confidencial Comite 28A"


def test_ledger_keeps_apart_untitled_documents_that_share_a_file_name() -> None:
    # The scraper titles a page that has no title with its address.
    first = "https://www.acme-energy.com/investors/2022/annual-report.pdf"
    second = "https://www.acme-energy.com/investors/2023/annual-report.pdf"
    evidence = [_record("e1", first, first), _record("e2", second, second)]

    citations = asyncio.run(CitationAgent().build_citations("q", evidence))

    assert [entry.url for entry in citations] == [first, second]
    assert [entry.title for entry in citations] == ["Annual report", "Annual report"]


def test_ledger_caps_lede_length_titles() -> None:
    agent = CitationAgent()
    lede = "Grid operators estimate inertia across interconnected regions in real time " * 6
    evidence = [_record("e1", "https://example.com/a", lede)]

    citations = asyncio.run(agent.build_citations("q", evidence))

    title = citations[0].title
    assert len(title) <= 160
    assert title.endswith("...")
    kept = title.removesuffix("...").split()
    assert lede.split()[: len(kept)] == kept


def test_ledger_prefers_site_name_for_publisher() -> None:
    agent = CitationAgent()
    evidence = [
        _record(
            "e1",
            "https://news.example/articles/1",
            "A Named Publisher Article Title",
            site_name="Example News",
        ),
        _record("e2", "https://www.bare.example/page", "A Page Without Site Metadata"),
    ]

    citations = asyncio.run(agent.build_citations("q", evidence))

    by_url = {entry.url: entry for entry in citations}
    assert by_url["https://news.example/articles/1"].publisher == "Example News"
    assert by_url["https://www.bare.example/page"].publisher == "bare.example"


def test_empty_evidence_yields_empty_ledger() -> None:
    agent = CitationAgent()

    assert asyncio.run(agent.build_citations("q", [])) == []


def test_ledger_leaves_out_pages_the_extractor_judged_off_topic() -> None:
    agent = CitationAgent()
    useful = _record("e1", "https://example.org/study", "Field study of heat pumps", 0.8)
    off_topic = _record("e2", "https://utility.example/rates", "Electric Supply Rates", 0.6)
    off_topic.confidence = 0.2

    citations = asyncio.run(agent.build_citations("query", [useful, off_topic]))

    assert [entry.url for entry in citations] == ["https://example.org/study"]


def test_ledger_drops_a_documentation_heading_anchor_from_titles() -> None:
    evidence = [
        _record("e1", "https://docs.vllm.ai/quantized-kv", "Quantized KV Cache¶"),
        _record("e2", "https://nvidia.github.io/attention", "Multi-Head, Multi-Query, and Group-Query Attention#"),
        _record("e3", "https://learn.example/csharp", "Getting started with C#"),
        _record("e4", "https://nvidia.github.io/blog", "Speed up inference with quantization in TRT-LLM#"),
    ]

    citations = asyncio.run(CitationAgent().build_citations("q", evidence))

    assert [entry.title for entry in citations] == [
        "Quantized KV Cache",
        "Multi-Head, Multi-Query, and Group-Query Attention",
        "Getting started with C#",
        "Speed up inference with quantization in TRT-LLM",
    ]


def test_citation_agent_math_title_cjk_title_and_arxiv_doi_merge() -> None:
    agent = CitationAgent()
    assert (
        agent._sanitize_title("Achieving <1% Error with Latency >10ms in Models", "fb")
        == "Achieving <1% Error with Latency >10ms in Models"
    )
    cjk = "研究" * 100
    sanitized = agent._sanitize_title(cjk, "fb")
    assert sanitized != "..." and len(sanitized) <= 160

    ev1 = EvidenceRecord(
        evidence_id="e1",
        task_id="t1",
        query="q",
        requested_url="https://doi.org/10.48550/arXiv.2406.02069v2",
        final_url="https://arxiv.org/abs/2406.02069v2",
        title="PyramidKV Paper Title Long Enough",
        snippet="s",
        extracted_text="body",
        confidence=0.9,
        credibility_score=0.9,
    )
    ev2 = EvidenceRecord(
        evidence_id="e2",
        task_id="t1",
        query="q",
        requested_url="https://arxiv.org/abs/2406.02069v2",
        title="PyramidKV Paper Title Long Enough",
        snippet="s",
        extracted_text="body",
        confidence=0.9,
        credibility_score=0.9,
    )
    citations = asyncio.run(agent.build_citations("q", [ev1, ev2]))
    assert len(citations) == 1
    assert citations[0].publisher == "arxiv.org"


def test_citation_agent_jp_second_level_suffix_and_arxiv_host_boundary() -> None:
    agent = CitationAgent()
    nhk = _record(
        "e1",
        "https://www3.nhk.or.jp/news/html/20260101/k1001.html",
        "Major Grid Modernization Announced for Northern Japan - NHK World",
    )
    real_arxiv = _record(
        "e2",
        "https://arxiv.org/abs/2501.01234",
        "Original Paper Title",
    )
    lookalike = _record(
        "e3",
        "https://notarxiv.org/abs/2501.01234",
        "Unrelated Page on Lookalike Domain",
    )

    citations = asyncio.run(agent.build_citations("q", [nhk, real_arxiv, lookalike]))

    assert citations[0].title == "Major Grid Modernization Announced for Northern Japan"
    assert len(citations) == 3


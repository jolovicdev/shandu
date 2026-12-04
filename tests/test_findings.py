from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from click.testing import CliRunner

from shandu.agents.search_subagent import SearchSubagent, _ExtractionPayload
from shandu.cli import ShanduEngine, cli
from shandu.contracts import (
    Claim,
    EvidenceRecord,
    ResearchBrief,
    ResearchRequest,
    ResearchRunResult,
    SubagentTask,
)
from shandu.services.findings import build_findings, coverage_matrix, verified_claims
from shandu.services.scrape import ScrapedPage
from shandu.services.search import SearchHit

_PAGE = "KIVI quantizes the key cache per channel.\n\nIt cuts peak memory by  2.6x on Llama-2-7B."


def _record(evidence_id: str, domain: str, credibility: float, *claims: Claim) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=evidence_id,
        task_id="t",
        query="q",
        requested_url=f"https://{domain}/{evidence_id}",
        domain=domain,
        title="T",
        snippet="s",
        extracted_text="x",
        credibility_score=credibility,
        claims=list(claims),
    )


def test_verified_claims_keep_verbatim_quotes_only() -> None:
    claims = [
        Claim(statement="Memory drops 2.6x", quote="it cuts peak memory by 2.6x", sub_question=2),
        Claim(statement="Paraphrased", quote="It reduces memory 2.6 times", sub_question=1),
        Claim(statement="Out of range", quote="quantizes the key cache per channel", sub_question=7),
    ]

    kept = verified_claims(claims, _PAGE, sub_question_count=3)

    assert [(claim.statement, claim.sub_question) for claim in kept] == [
        ("Memory drops 2.6x", 2),
        ("Out of range", None),
    ]


def test_verified_claims_reject_quotes_too_short_to_prove_anything() -> None:
    claims = [
        Claim(statement="Drug X cut events by 20%", quote="the"),
        Claim(statement="Memory drops", quote="peak memory by 2.6x"),
    ]

    kept = verified_claims(claims, "the drug cut peak memory by 2.6x on the model", 1)

    assert [claim.statement for claim in kept] == ["Memory drops"]


def test_build_findings_merges_restated_claims_across_pages() -> None:
    same = "KIVI cuts peak memory by 2.6x on Llama-2-7B"
    findings = build_findings(
        [
            _record("e1", "arxiv.org", 0.9, Claim(statement=same, quote="q1", sub_question=1)),
            _record(
                "e2",
                "blog.example.com",
                0.4,
                Claim(statement="KIVI cuts peak memory by 2.6x on Llama-2-7B.", quote="q2", sub_question=2),
                Claim(statement="KIVI needs no fine-tuning", quote="q3"),
            ),
        ]
    )

    assert len(findings) == 2
    merged = findings[0]
    assert merged.evidence_ids == ["e1", "e2"]
    assert merged.quotes == ["q1", "q2"]
    assert merged.domains == ["arxiv.org", "blog.example.com"]
    assert merged.sub_questions == [1, 2]
    assert merged.confidence == 0.9


def test_coverage_matrix_rates_independent_credible_support() -> None:
    brief = ResearchBrief(scope="s", sub_questions=["q1", "q2", "q3", "q4"])
    evidence = [
        _record("e1", "a.org", 0.9, Claim(statement="alpha one", quote="x", sub_question=1)),
        _record("e2", "b.org", 0.8, Claim(statement="alpha two", quote="x", sub_question=1)),
        _record("e3", "a.org", 0.9, Claim(statement="beta one", quote="x", sub_question=2)),
        _record("e4", "a.org", 0.9, Claim(statement="beta two", quote="x", sub_question=2)),
        _record("e5", "c.org", 0.3, Claim(statement="gamma", quote="x", sub_question=3)),
    ]

    matrix = coverage_matrix(brief, evidence)

    assert [(item.strength, item.credible_sources) for item in matrix] == [
        ("strong", 2),
        ("moderate", 1),
        ("weak", 0),
        ("none", 0),
    ]


class _ClaimDesk:
    async def arun(self, worker, job):
        del worker, job
        return SimpleNamespace(
            status="completed",
            data=_ExtractionPayload(
                snippet="s",
                extracted_text="t",
                confidence=0.5,
                source_class="unknown",
                authorship="anonymous",
                is_promotional=False,
                self_published=False,
                summarizes_inaccessible_source=False,
                claims=[
                    Claim(statement="per-channel keys", quote="quantizes the key cache per channel", sub_question=1),
                    Claim(statement="invented", quote="it doubles throughput", sub_question=1),
                ],
            ),
            metrics={},
        )


class _OneHit:
    async def search(self, query, max_results):
        return [SearchHit(query=query, url="https://arxiv.org/abs/1", title="KIVI", snippet="s")]


class _OnePage:
    async def scrape_many(self, urls):
        return [
            ScrapedPage(requested_url=url, url=url, title="KIVI", text=_PAGE, domain="arxiv.org")
            for url in urls
        ], 0


def test_extraction_stores_only_claims_found_in_the_page() -> None:
    runtime = SimpleNamespace(settings=SimpleNamespace(model="m"), desk=_ClaimDesk())
    subagent = SearchSubagent(runtime, _OneHit(), _OnePage())

    evidence = asyncio.run(
        subagent.execute_task(
            "run:r",
            SubagentTask(task_id="t", focus="f", search_queries=["kivi"]),
            ResearchRequest(query="q"),
            brief=ResearchBrief(scope="s", sub_questions=["how does KIVI quantize?"]),
        )
    )

    assert [claim.statement for claim in evidence[0].claims] == ["per-channel keys"]


def test_depth_preset_sets_budgets_and_flags_override_it(monkeypatch) -> None:
    seen: dict[str, ResearchRequest] = {}

    async def run(request, progress_callback=None):
        seen["request"] = request
        return ResearchRunResult(run_id="r", request=request, report_markdown="Body")

    engine = SimpleNamespace(run=run, close=lambda: None, report_path=lambda run_id: Path("missing"))
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(
        cli, ["run", "q", "--depth", "max", "--max-iterations", "2"]
    )

    assert result.exit_code == 0, result.output
    request = seen["request"]
    assert request.depth == "max"
    assert (request.max_iterations, request.parallelism, request.max_pages_per_task) == (2, 6, 8)
    assert request.max_searches_per_task == 10


def test_standard_depth_matches_the_default_budgets(monkeypatch) -> None:
    seen: list[ResearchRequest] = []

    async def run(request, progress_callback=None):
        seen.append(request)
        return ResearchRunResult(run_id="r", request=request, report_markdown="Body")

    engine = SimpleNamespace(run=run, close=lambda: None, report_path=lambda run_id: Path("missing"))
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    for args in (["run", "q"], ["run", "q", "--depth", "standard"]):
        result = CliRunner(mix_stderr=False).invoke(cli, args)
        assert result.exit_code == 0, result.output

    fields = {
        "depth",
        "max_iterations",
        "parallelism",
        "max_pages_per_task",
        "max_results_per_query",
        "max_searches_per_task",
    }
    default, standard = (request.model_dump(include=fields) for request in seen)
    assert default == standard


def test_findings_unicode_merge_and_www_domain_dedup() -> None:
    from shandu.contracts import Claim, EvidenceRecord, ResearchBrief
    from shandu.services.findings import build_findings, coverage_matrix

    brief = ResearchBrief(scope="s", sub_questions=["q1"])
    ev1 = EvidenceRecord(
        evidence_id="e1",
        task_id="t1",
        query="q",
        requested_url="https://www.nature.com/a",
        domain="www.nature.com",
        title="A",
        snippet="s",
        extracted_text="t",
        credibility_score=0.9,
        claims=[Claim(statement="Температура выросла на 2 градуса", quote="q", sub_question=1)],
    )
    ev2 = EvidenceRecord(
        evidence_id="e2",
        task_id="t1",
        query="q",
        requested_url="https://nature.com/b",
        domain="nature.com",
        title="B",
        snippet="s",
        extracted_text="t",
        credibility_score=0.9,
        claims=[Claim(statement="Температура выросла на 2 градуса", quote="q2", sub_question=1)],
    )
    assert len(build_findings([ev1, ev2])) == 1
    matrix = coverage_matrix(brief, [ev1, ev2])
    assert matrix[0].credible_sources == 1
    assert matrix[0].strength == "moderate"


def test_build_findings_does_not_merge_conflicting_numbers_or_negations() -> None:
    findings = build_findings(
        [
            _record(
                "e1",
                "a.org",
                0.9,
                Claim(statement="Drug X reduced mortality by 15% in 2024", quote="q1"),
                Claim(statement="Model A improves latency on long prompts", quote="q2"),
            ),
            _record(
                "e2",
                "b.org",
                0.9,
                Claim(statement="Drug X reduced mortality by 35% in 2024", quote="q3"),
                Claim(statement="Model A does not improve latency on long prompts", quote="q4"),
            ),
        ]
    )

    assert len(findings) == 4


def test_a_negation_with_a_typographic_apostrophe_keeps_claims_apart() -> None:
    # Model output and quoted web text often write "doesn\u2019t" (U+2019).
    stated = "The new reporting rule {} apply to small firms with fewer than fifty staff in every EU member state"
    findings = build_findings(
        [
            _record("e1", "a.org", 0.9, Claim(statement=stated.format("does"), quote="q1")),
            _record("e2", "b.org", 0.9, Claim(statement=stated.format("doesn\u2019t"), quote="q2")),
        ]
    )

    assert [finding.evidence_ids for finding in findings] == [["e1"], ["e2"]]


def test_coverage_counts_one_organizations_subdomains_as_one_site() -> None:
    # ARCH.md: strong takes credible pages from two or more independent sites.
    def support(*hosts: str) -> tuple[str, int]:
        brief = ResearchBrief(scope="s", sub_questions=["q1"])
        evidence = [
            _record(f"e{n}", host, 0.9, Claim(statement=f"claim {n}", quote="x", sub_question=1))
            for n, host in enumerate(hosts)
        ]
        item = coverage_matrix(brief, evidence)[0]
        return item.strength, item.credible_sources

    assert support("pubmed.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov") == ("moderate", 1)
    assert support("en.wikipedia.org", "en.m.wikipedia.org") == ("moderate", 1)
    assert support("bbc.co.uk", "news.bbc.co.uk") == ("moderate", 1)
    assert support("bbc.co.uk.", "news.bbc.co.uk.") == ("moderate", 1)
    assert support("docs.example.com.", "example.com") == ("moderate", 1)
    assert support("www.nature.com", "nature.com") == ("moderate", 1)
    # Different sites, including two on one hosting platform, stay apart.
    assert support("bbc.co.uk", "theguardian.co.uk") == ("strong", 2)
    assert support("alice.github.io", "bob.github.io") == ("strong", 2)
    assert support("nature.com", "science.org") == ("strong", 2)


def test_verified_claims_measure_quotes_without_spaces_in_characters() -> None:
    # Chinese, Japanese, and Thai put no spaces between words, so a whole
    # sentence would count as one word and every quote would be rejected.
    page = "研究人员发现，该模型在长文本任务上的延迟降低了百分之三十。\n短句。"
    claims = [
        Claim(statement="Latency fell 30%", quote="该模型在长文本任务上的延迟降低了百分之三十", sub_question=1),
        Claim(statement="Too short", quote="短句", sub_question=1),
        Claim(statement="Not in the page", quote="该模型的吞吐量提高了一倍以上", sub_question=1),
    ]

    kept = verified_claims(claims, page, sub_question_count=1)

    assert [claim.statement for claim in kept] == ["Latency fell 30%"]

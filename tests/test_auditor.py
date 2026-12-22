from __future__ import annotations

import asyncio

import pytest
from fakes import FakeScraper, FakeSearch, ScriptedRuntime, audit_with, hit
from pydantic_ai.exceptions import ModelQuotaExceededError
from research_fakes import assignment

from shandu.agents.auditor import CitationAuditor
from shandu.agents.lead import LeadAgent
from shandu.agents.pipeline import PipelineResearcher
from shandu.contracts import Claim, CitationEntry, EvidenceRecord, ResearchRequest
from shandu.orchestrator import Orchestrator
from shandu.runtime.models import ProviderRejectedError
from shandu.services.run_store import RunStore

_REFERENCES = "\n\n## References\n\n- **[1] a.org**\n- **[2] b.org**"
_REPORT = (
    "# Title\n\n"
    "KIVI stores keys per channel [1][2]. It cuts memory 2.6x on Llama-2-7B [1].\n\n"
    "| Method | Saving |\n"
    "| --- | --- |\n"
    "| KIVI. Asymmetric | 2.6x [2] |" + _REFERENCES
)


def _citation(number: int) -> CitationEntry:
    return CitationEntry(
        citation_id=number,
        evidence_ids=[f"e{number}"],
        url=f"https://{'ab'[number - 1]}.org",
        title="T",
        publisher="p",
        accessed_at="2026-09-29",
    )


def _record(number: int, text: str = "text", *quotes: str, **fields) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=f"e{number}",
        task_id="t",
        query="q",
        requested_url=f"https://{number}.org",
        title="T",
        snippet="s",
        extracted_text=text,
        claims=[Claim(statement="c", quote=quote) for quote in quotes],
        **fields,
    )


def audit(tmp_path, markdown, auditor="supported", evidence=None):
    """The audited markdown, its verdicts, the runtime that judged it, and the run log."""
    script = (
        (lambda payload: audit_with(auditor, payload)) if isinstance(auditor, str) else auditor
    )
    runtime = ScriptedRuntime(auditor=script)
    log = assignment(tmp_path).log
    text, verdicts = asyncio.run(
        CitationAuditor(runtime).audit(
            markdown,
            [_citation(1), _citation(2)],
            evidence or [_record(1), _record(2)],
            log,
        )
    )
    return text, verdicts, runtime, log


def cited(tmp_path, body: str) -> list[tuple[str, list[int]]]:
    runtime = audit(tmp_path, body)[2]
    return [
        (unit["text"], unit["citation_ids"])
        for payload in runtime.payloads("auditor")
        for unit in payload["units"]
    ]


def test_sentences_are_judged_one_by_one_and_table_rows_whole(tmp_path) -> None:
    assert cited(tmp_path, _REPORT) == [
        ("KIVI stores keys per channel [1][2].", [1, 2]),
        ("It cuts memory 2.6x on Llama-2-7B [1].", [1]),
        ("| KIVI. Asymmetric | 2.6x [2] |", [2]),
    ]


@pytest.mark.parametrize(
    ("body", "sentences"),
    [
        (
            "Revenue grew 12% in 2024. [1] Margins fell to 8% [2].",
            ["Revenue grew 12% in 2024. [1]", "Margins fell to 8% [2]."],
        ),
        (
            "**Latency fell 40% [1].** Memory also fell 20% [2].",
            ["**Latency fell 40% [1].**", "Memory also fell 20% [2]."],
        ),
        ("See Dr. Smith [1] for details.", ["See Dr. Smith [1] for details."]),
        ("See foo. `!= 0` is false [1].", ["See foo. `!= 0` is false [1]."]),
    ],
)
def test_sentence_boundaries(tmp_path, body, sentences) -> None:
    assert [text for text, _ in cited(tmp_path, body)] == sentences


def test_brackets_in_code_and_links_are_not_markers(tmp_path) -> None:
    body = (
        "```python\nx = values[1]\n```\n"
        "1. Configure it:\n\n    ```\n    sizes = [2]\n    ```\n\n"
        "> ```\n> x = values[1]\n> ```\n\n"
        "Use `items[2]` and [the guide](https://example.org/a[1]) for details [2]."
    )

    assert cited(tmp_path, body) == [
        ("Use `items[2]` and [the guide](https://example.org/a[1]) for details [2].", [2])
    ]


def test_only_unsupported_markers_are_removed(tmp_path) -> None:
    def judge(payload):
        reply = audit_with("unsupported", payload)
        reply["units"][0]["markers"][0]["verdict"] = "partial"
        del reply["units"][1]
        return reply

    text, verdicts, _, _ = audit(tmp_path, _REPORT, judge)

    assert "KIVI stores keys per channel [1]. It cuts memory 2.6x on Llama-2-7B [1]." in text
    assert "| KIVI. Asymmetric | 2.6x (unverified) |" in text
    assert text.endswith(_REFERENCES)
    assert [(item.url, item.verdict) for item in verdicts] == [
        ("https://a.org", "partial"),
        ("https://b.org", "unsupported"),
        ("https://a.org", "unchecked"),
        ("https://b.org", "unsupported"),
    ]
    assert verdicts[0].sentence == "KIVI stores keys per channel."


@pytest.mark.parametrize(
    ("body", "stripped"),
    [
        ("[1] Opening claim [2].", "Opening claim [2]."),
        ("- [1] item [2].", "- item [2]."),
        ("Sizes fell [1][2].", "Sizes fell [2]."),
        ("Sizes fell [2][1].", "Sizes fell [2]."),
        ("Call `data[1]` as shown [1][2].", "Call `data[1]` as shown [2]."),
    ],
)
def test_removing_a_marker_leaves_clean_spacing(tmp_path, body, stripped) -> None:
    def judge(payload):
        reply = audit_with("unsupported", payload)
        for marker in reply["units"][0]["markers"]:
            marker["verdict"] = "unsupported" if marker["citation_id"] == 1 else "supported"
        return reply

    assert audit(tmp_path, body, judge)[0] == stripped


@pytest.mark.parametrize(
    ("body", "noted"),
    [
        ("Sizes fell [1].", "Sizes fell (unverified)."),
        ("Sizes fell [1][2].", "Sizes fell (unverified)."),
        ("Sizes fell [1] by half [2].", "Sizes fell by half (unverified)."),
        ("Sizes fell.[1]", "Sizes fell. (unverified)"),
        ("- [1] item.", "- (unverified) item."),
        ("Call `data[1]` as shown [1].", "Call `data[1]` as shown (unverified)."),
    ],
)
def test_a_claim_no_source_supports_is_noted_as_unverified(tmp_path, body, noted) -> None:
    text, verdicts, _, _ = audit(tmp_path, body, lambda payload: audit_with("unsupported", payload))

    assert text == noted
    assert not any("unverified" in item.sentence for item in verdicts)


def test_the_auditor_sees_each_source_with_its_quotes_and_dates(tmp_path) -> None:
    long_text = "KIVI result sentence. " * 400
    evidence = [
        _record(1, long_text, "keys are quantized per channel", published_at="2025-01-01"),
        _record(2, "A blog about caching."),
    ]

    runtime = audit(tmp_path, _REPORT, evidence=evidence)[2]

    first, second = runtime.payloads("auditor")[0]["sources"]
    assert first["text"] == f'{long_text}\n"keys are quantized per channel"'
    assert (first["url"], first["published_at"]) == ("https://a.org", ["2025-01-01"])
    assert second["text"] == "A blog about caching."


def test_a_failed_batch_leaves_its_markers_unchecked(tmp_path) -> None:
    text, verdicts, _, log = audit(tmp_path, _REPORT, lambda payload: "no verdicts")

    assert text == _REPORT
    assert {item.verdict for item in verdicts} == {"unchecked"}
    assert log.fallback_reasons[0].startswith("citation_audit:")


def test_a_batch_judges_only_its_own_sentences(tmp_path) -> None:
    def judge(payload):
        if len(payload["units"]) > 1:
            return audit_with("supported", payload)
        # The second batch answers for a sentence of the first.
        return audit_with("unsupported", {"units": [{"unit_id": 1, "citation_ids": [1]}]})

    body = "\n\n".join(f"Claim {number} [1]." for number in range(13))

    text, verdicts, runtime, _ = audit(tmp_path, body, judge)

    assert len(runtime.payloads("auditor")) == 2
    assert text == body
    assert [item.verdict for item in verdicts] == ["supported"] * 12 + ["unchecked"]


def test_an_account_out_of_credit_stops_the_audit(tmp_path) -> None:
    with pytest.raises(ProviderRejectedError):
        audit(tmp_path, _REPORT, ModelQuotaExceededError("test:model", "no balance"))


def run(tmp_path, report: str, judge, *, audit: bool = True):
    runtime = ScriptedRuntime(reporter=report, auditor=judge)
    web = FakeSearch([hit("https://a.org/x"), hit("https://b.org/y")])
    orchestrator = Orchestrator(
        lead=LeadAgent(runtime),
        researchers={"pipeline": PipelineResearcher(runtime, web, FakeSearch(), FakeScraper())},
        auditor=CitationAuditor(runtime),
        store=RunStore(tmp_path / "runs"),
        runtime=runtime,
    )
    request = ResearchRequest(query="q", max_iterations=1, audit=audit)
    return asyncio.run(orchestrator.run(request)), runtime, RunStore(tmp_path / "runs")


def unsupported(payload):
    return audit_with("unsupported", payload)


def test_a_run_drops_the_references_the_audit_stripped_and_counts_verdicts(tmp_path) -> None:
    def judge(payload):
        reply = audit_with("supported", payload)
        reply["units"][1]["markers"][0]["verdict"] = "unsupported"
        return reply

    result, _, store = run(tmp_path, "# T\n\nA claim [1]. Another [2].", judge)

    assert [entry.url for entry in result.citations] == ["https://a.org/x"]
    assert "[2]" not in result.report_markdown
    assert result.run_stats["citation_audit"] == {
        "supported": 1,
        "partial": 0,
        "unsupported": 1,
        "unchecked": 0,
    }
    stored = store.load_result(result.run_id)
    assert stored.citation_audit == result.citation_audit
    assert [item.verdict for item in stored.citation_audit] == ["supported", "unsupported"]


def test_a_run_with_the_audit_off_checks_nothing(tmp_path) -> None:
    result, runtime, _ = run(
        tmp_path, "# T\n\nA claim [1]. Another [2].", unsupported, audit=False
    )

    assert runtime.payloads("auditor") == []
    assert len(result.citations) == 2
    assert "citation_audit" not in result.run_stats


def test_a_report_stripped_of_every_marker_lists_no_references(tmp_path) -> None:
    result, _, _ = run(tmp_path, "# T\n\nA claim [1]. Another [2]. Use `arr[1]` here.", unsupported)

    assert result.citations == []
    assert result.run_stats["citation_count"] == 0
    assert "## References" not in result.report_markdown
    assert "`arr[1]`" in result.report_markdown


def test_a_run_records_why_a_batch_went_unchecked(tmp_path) -> None:
    result, _, store = run(tmp_path, "# T\n\nA claim [1].", lambda payload: "no verdicts")

    assert result.run_stats["fallback_reasons"][0].startswith("citation_audit:")
    errors = [event for event in store.events(result.run_id) if event["stage"] == "error"]
    assert [event["payload"]["method"] for event in errors] == ["citation_audit"]

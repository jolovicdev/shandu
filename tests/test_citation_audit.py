from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from shandu.agents.auditor import (
    AuditOutcome,
    CitationAuditor,
    _AuditPayload,
    _cited_units,
    _MarkerVerdict,
    _UnitVerdict,
)
from shandu.contracts import (
    Claim,
    CitationEntry,
    CitationVerdict,
    EvidenceRecord,
    FinalReportDraft,
    IterationPlan,
    IterationSynthesis,
    ResearchBrief,
    ResearchRequest,
    SubagentTask,
)
from shandu.orchestration.lead_orchestrator import LeadOrchestrator
from shandu.runtime.calls import ProviderRejectedError
from shandu.services.report import ReportService
from shandu.services.run_store import RunStore

_REPORT = (
    "# Title\n\n"
    "## Memory\n\n"
    "KIVI stores keys per channel [1][2]. It cuts memory 2.6x on Llama-2-7B [1].\n\n"
    "| Method | Saving |\n"
    "| --- | --- |\n"
    "| KIVI. Asymmetric | 2.6x [2] |\n\n"
    "## References\n\n"
    "- **[1] arxiv.org** - \"KIVI\". [Source](https://arxiv.org/abs/1) (accessed 2026-09-29)\n"
    "- **[2] blog.example.com** - \"Blog\". [Source](https://blog.example.com/a) (accessed 2026-09-29)"
)
_CITATIONS = [
    CitationEntry(citation_id=1, evidence_ids=["e1"], url="https://arxiv.org/abs/1", title="KIVI", publisher="arxiv.org", accessed_at="2026-09-29"),
    CitationEntry(citation_id=2, evidence_ids=["e2"], url="https://blog.example.com/a", title="Blog", publisher="blog.example.com", accessed_at="2026-09-29"),
]


def _record(evidence_id: str, text: str, *quotes: str) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=evidence_id,
        task_id="t",
        query="q",
        requested_url=f"https://{evidence_id}.org",
        title=evidence_id,
        snippet="s",
        extracted_text=text,
        claims=[Claim(statement="c", quote=quote) for quote in quotes],
    )


_EVIDENCE = [
    _record("e1", "KIVI quantizes keys per channel.", "keys are quantized per channel"),
    _record("e2", "A blog about caching."),
]


def test_cited_units_split_sentences_and_keep_table_rows_whole() -> None:
    units = _cited_units(_REPORT.split("\n## References\n")[0])

    assert [(unit.text, unit.citation_ids) for unit in units] == [
        ("KIVI stores keys per channel [1][2].", (1, 2)),
        ("It cuts memory 2.6x on Llama-2-7B [1].", (1,)),
        ("| KIVI. Asymmetric | 2.6x [2] |", (2,)),
    ]


class _AuditDesk:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.payloads: list[dict] = []

    async def arun(self, worker, job):
        self.payloads.append(json.loads(job.input.split("Input JSON:\n", 1)[1]))
        if self.fail:
            return SimpleNamespace(status="failed", errors=["boom"], data=None, metrics={})
        return SimpleNamespace(
            status="completed",
            data=_AuditPayload(
                units=[
                    _UnitVerdict(
                        unit_id=1,
                        markers=[
                            _MarkerVerdict(citation_id=1, verdict="supported"),
                            _MarkerVerdict(citation_id=2, verdict="unsupported"),
                        ],
                    ),
                    _UnitVerdict(unit_id=3, markers=[_MarkerVerdict(citation_id=2, verdict="unsupported")]),
                ]
            ),
            metrics={"usage": {"total_tokens": 7}, "cost_usd": 0.001},
        )


def _auditor(desk) -> CitationAuditor:
    return CitationAuditor(SimpleNamespace(settings=SimpleNamespace(model="m"), desk=desk))


def test_audit_strips_only_unsupported_markers_where_they_appear() -> None:
    desk = _AuditDesk()

    outcome = asyncio.run(_auditor(desk).audit(_REPORT, _CITATIONS, _EVIDENCE))

    assert "KIVI stores keys per channel [1]. It cuts memory 2.6x on Llama-2-7B [1]." in outcome.markdown
    assert "| KIVI. Asymmetric | 2.6x |" in outcome.markdown
    assert outcome.markdown.endswith(_REPORT.split("\n## References\n")[1])
    assert [(item.url, item.verdict) for item in outcome.verdicts] == [
        ("https://arxiv.org/abs/1", "supported"),
        ("https://blog.example.com/a", "unsupported"),
        ("https://arxiv.org/abs/1", "unchecked"),
        ("https://blog.example.com/a", "unsupported"),
    ]
    sources = {source["citation_id"]: source["text"] for source in desk.payloads[0]["sources"]}
    assert sources == {
        1: 'KIVI quantizes keys per channel.\n"keys are quantized per channel"',
        2: "A blog about caching.",
    }
    assert (outcome.calls, outcome.llm_usage["cost_usd"]) == (1, 0.001)


def test_auditor_sees_long_evidence_whole() -> None:
    desk = _AuditDesk()
    long_text = "KIVI result sentence. " * 400

    asyncio.run(
        _auditor(desk).audit(_REPORT, _CITATIONS, [_record("e1", long_text), _EVIDENCE[1]])
    )

    source = next(item for item in desk.payloads[0]["sources"] if item["citation_id"] == 1)
    assert source["text"] == long_text


def test_failed_audit_batch_leaves_markers_unchecked() -> None:
    outcome = asyncio.run(_auditor(_AuditDesk(fail=True)).audit(_REPORT, _CITATIONS, _EVIDENCE))

    assert outcome.markdown == _REPORT
    assert {item.verdict for item in outcome.verdicts} == {"unchecked"}
    assert outcome.failures == ("boom",)


class _Lead:
    fallback_count = 0

    async def create_brief(self, request):
        return ResearchBrief(scope="s", sub_questions=["q"])

    async def create_iteration_plan(self, request, iteration, prior_summaries, memory_context, brief=None):
        return IterationPlan(
            iteration_index=iteration,
            subagent_tasks=[SubagentTask(task_id="t", focus="f")],
            continue_loop=False,
        )

    async def synthesize_iteration(self, request, iteration, iteration_evidence, prior_summaries, brief=None, task_memos=None):
        return IterationSynthesis(summary="s")

    async def build_final_report(self, request, iteration_summaries, evidence_payload, citations_payload, brief=None):
        return FinalReportDraft(title="T", executive_summary="E", markdown="# T\n\nA claim [1]. Another [2].")


class _Subagent:
    async def execute_task(self, run_scope, task, request, progress_callback=None, extracted_urls=None, brief=None):
        return list(_EVIDENCE)


class _Citations:
    async def build_citations(self, query, evidence):
        return list(_CITATIONS)


class _StripSecond:
    def __init__(self) -> None:
        self.calls = 0

    async def audit(self, markdown, citations, evidence):
        self.calls += 1
        return AuditOutcome(
            markdown=markdown.replace(" [2]", ""),
            verdicts=[
                CitationVerdict(sentence="A claim", url=citations[0].url, verdict="supported"),
                CitationVerdict(sentence="Another", url=citations[1].url, verdict="unsupported"),
            ],
            llm_usage=None,
            calls=1,
        )


def _run(tmp_path, audit: bool):
    auditor = _StripSecond()
    orchestrator = LeadOrchestrator(
        lead_agent=_Lead(),
        search_subagent=_Subagent(),
        citation_agent=_Citations(),
        run_store=RunStore(tmp_path / "runs"),
        report_service=ReportService(),
        auditor=auditor,
    )
    result = asyncio.run(
        orchestrator.run(ResearchRequest(query="q", max_iterations=1, parallelism=1, audit=audit))
    )
    return result, auditor


def test_orchestrator_rerenders_after_audit_and_counts_verdicts(tmp_path) -> None:
    result, auditor = _run(tmp_path, audit=True)

    assert auditor.calls == 1
    assert [entry.url for entry in result.citations] == ["https://arxiv.org/abs/1"]
    assert "[2]" not in result.report_markdown
    assert result.run_stats["citation_audit"] == {
        "supported": 1,
        "partial": 0,
        "unsupported": 1,
        "unchecked": 0,
    }
    assert [item.verdict for item in result.citation_audit] == ["supported", "unsupported"]
    stored = RunStore(tmp_path / "runs").load_result(result.run_id)
    assert stored.citation_audit == result.citation_audit


class _FailedBatch:
    async def audit(self, markdown, citations, evidence):
        return AuditOutcome(
            markdown=markdown,
            verdicts=[CitationVerdict(sentence="A claim", url=citations[0].url, verdict="unchecked")],
            llm_usage=None,
            calls=1,
            failures=("boom",),
        )


def test_orchestrator_records_why_an_audit_batch_went_unchecked(tmp_path) -> None:
    store = RunStore(tmp_path / "runs")
    orchestrator = LeadOrchestrator(
        lead_agent=_Lead(),
        search_subagent=_Subagent(),
        citation_agent=_Citations(),
        run_store=store,
        report_service=ReportService(),
        auditor=_FailedBatch(),
    )

    result = asyncio.run(
        orchestrator.run(ResearchRequest(query="q", max_iterations=1, parallelism=1))
    )

    assert result.run_stats["fallback_reasons"] == ["citation_audit: boom"]
    errors = [event for event in store.events(result.run_id) if event["stage"] == "error"]
    assert [event["payload"] for event in errors] == [
        {"method": "citation_audit", "reason": "boom"}
    ]


def test_audit_off_leaves_report_unchecked(tmp_path) -> None:
    result, auditor = _run(tmp_path, audit=False)

    assert auditor.calls == 0
    assert len(result.citations) == 2
    assert "citation_audit" not in result.run_stats


def test_cited_units_ignore_code_and_links_and_keep_trailing_markers() -> None:
    body = (
        "Revenue grew 12% in 2024. [1] Margins fell to 8% [2].\n"
        "Costs rose sharply. [3]\n"
        "```python\n"
        "x = values[1]\n"
        "```\n"
        "Use `items[2]` and see [the guide](https://example.org/a[3]) for details [4]."
    )

    units = _cited_units(body)

    assert [(unit.text, unit.citation_ids) for unit in units] == [
        ("Revenue grew 12% in 2024. [1]", (1,)),
        ("Margins fell to 8% [2].", (2,)),
        ("Costs rose sharply. [3]", (3,)),
        ("Use `items[2]` and see [the guide](https://example.org/a[3]) for details [4].", (4,)),
    ]


def test_cited_units_skip_fences_in_lists_and_quotes() -> None:
    body = (
        "Caching halves latency [1].\n\n"
        "1. Configure the cache:\n\n"
        "    ```python\n"
        "    sizes = [2]\n"
        "    ```\n\n"
        "> ```\n"
        "> x = values[3]\n"
        "> ```\n\n"
        "Memory fell too [4]."
    )

    units = _cited_units(body)

    assert [unit.citation_ids for unit in units] == [(1,), (4,)]


def test_audit_never_edits_code_that_looks_like_a_marker() -> None:
    report = "Intro claim [2].\n\nUse `data[2]` as shown [2].\n\n## References\n\n- [2] x"

    class _Unsupported:
        async def arun(self, worker, job):
            payload = json.loads(job.input.split("Input JSON:\n", 1)[1])
            return SimpleNamespace(
                status="completed",
                data=_AuditPayload(
                    units=[
                        _UnitVerdict(
                            unit_id=unit["unit_id"],
                            markers=[_MarkerVerdict(citation_id=2, verdict="unsupported")],
                        )
                        for unit in payload["units"]
                    ]
                ),
                metrics={},
            )

    outcome = asyncio.run(_auditor(_Unsupported()).audit(report, _CITATIONS, _EVIDENCE))

    assert outcome.markdown.startswith("Intro claim.\n\nUse `data[2]` as shown.")


class _StripAll(_StripSecond):
    async def audit(self, markdown, citations, evidence):
        outcome = await super().audit(markdown, citations, evidence)
        return AuditOutcome(
            markdown=outcome.markdown.replace(" [1]", ""),
            verdicts=[
                verdict.model_copy(update={"verdict": "unsupported"})
                for verdict in outcome.verdicts
            ],
            llm_usage=None,
            calls=1,
        )


def test_audit_that_removes_every_marker_leaves_no_references(tmp_path) -> None:
    orchestrator = LeadOrchestrator(
        lead_agent=_Lead(),
        search_subagent=_Subagent(),
        citation_agent=_Citations(),
        run_store=RunStore(tmp_path),
        report_service=ReportService(),
        auditor=_StripAll(),
    )

    result = asyncio.run(
        orchestrator.run(ResearchRequest(query="q", max_iterations=1, parallelism=1))
    )

    assert result.citations == []
    assert "## References" not in result.report_markdown


class _CodeLead(_Lead):
    async def build_final_report(self, request, iteration_summaries, evidence_payload, citations_payload, brief=None):
        return FinalReportDraft(
            title="T",
            executive_summary="E",
            markdown="# T\n\nA claim [1]. Another [2]. Use `arr[1]` here.",
        )


def test_audit_that_removes_every_marker_ignores_digits_in_code(tmp_path) -> None:
    orchestrator = LeadOrchestrator(
        lead_agent=_CodeLead(),
        search_subagent=_Subagent(),
        citation_agent=_Citations(),
        run_store=RunStore(tmp_path),
        report_service=ReportService(),
        auditor=_StripAll(),
    )

    result = asyncio.run(
        orchestrator.run(ResearchRequest(query="q", max_iterations=1, parallelism=1))
    )

    assert result.citations == []
    assert result.run_stats["citation_count"] == 0
    assert "## References" not in result.report_markdown
    assert "`arr[1]`" in result.report_markdown


class _RejectedAuditDesk:
    async def arun(self, worker, job):
        del worker, job
        return SimpleNamespace(
            status="failed",
            errors=["litellm.APIError: DeepseekException - Insufficient Balance"],
            data=None,
            metrics={},
        )


def test_audit_stops_when_the_account_is_out_of_credit() -> None:
    with pytest.raises(ProviderRejectedError):
        asyncio.run(_auditor(_RejectedAuditDesk()).audit(_REPORT, _CITATIONS, _EVIDENCE))


def test_auditor_rpartition_bold_sentences_and_spacing() -> None:
    import json
    from types import SimpleNamespace

    from shandu.agents.auditor import CitationAuditor, _AuditPayload, _cited_units, _MarkerVerdict, _UnitVerdict
    from shandu.contracts import CitationEntry, EvidenceRecord

    units = _cited_units(
        "**Latency fell 40% [1].** Memory also fell 20% [2]. See Dr. Smith [1] for details."
    )
    assert len(units) == 3
    assert units[0].citation_ids == (1,)
    assert units[1].citation_ids == (2,)
    assert "Dr. Smith" in units[2].text

    class FakeAuditDesk:
        def __init__(self) -> None:
            self.payloads: list[dict] = []

        async def arun(self, worker, job):
            del worker
            payload = json.loads(job.input.split("Input JSON:\n", 1)[1])
            self.payloads.append(payload)
            return SimpleNamespace(
                status="completed",
                data=_AuditPayload(
                    units=[
                        _UnitVerdict(
                            unit_id=u["unit_id"],
                            markers=[
                                _MarkerVerdict(
                                    citation_id=cid,
                                    verdict="unsupported" if cid == 1 else "supported",
                                )
                                for cid in u["citation_ids"]
                            ],
                        )
                        for u in payload["units"]
                    ]
                ),
                metrics={},
            )

    md = (
        "# R\n\n## References\n\nProse intro.\n\n## Findings\n\n"
        "Revenue grew 15% [1][2].\n- [1] item.\n\n## References\n\n- **[1]**\n- **[2]**"
    )
    cits = [
        CitationEntry(citation_id=1, evidence_ids=["e1"], url="https://a.org", title="A", publisher="a.org", accessed_at="2026-11-27"),
        CitationEntry(citation_id=2, evidence_ids=["e2"], url="https://b.org", title="B", publisher="b.org", accessed_at="2026-11-27"),
    ]
    evs = [
        EvidenceRecord(evidence_id="e1", task_id="t1", query="q", requested_url="https://a.org", title="A", snippet="s", extracted_text="text", published_at="2025-01-01"),
        EvidenceRecord(evidence_id="e2", task_id="t1", query="q", requested_url="https://b.org", title="B", snippet="s", extracted_text="text", published_at="2025-02-01"),
    ]
    desk = FakeAuditDesk()
    outcome = asyncio.run(
        CitationAuditor(SimpleNamespace(settings=SimpleNamespace(model="m"), desk=desk)).audit(
            md, cits, evs
        )
    )
    assert "Revenue grew 15% [2]." in outcome.markdown
    assert "- item." in outcome.markdown
    assert desk.payloads[0]["sources"][0]["published_at"] == ["2025-01-01"]


def test_audit_preserves_inline_code_brackets_in_verdict_and_masking() -> None:
    from shandu.agents.auditor import CitationAuditor, _AuditPayload, _cited_units, _MarkerVerdict, _UnitVerdict
    from shandu.contracts import CitationEntry, EvidenceRecord

    line = "Call `fn[0](` safely (see docs) for details [1]."
    units = _cited_units(line)
    assert len(units) == 1
    assert units[0].citation_ids == (1,)

    async def arun(worker, job):
        del worker
        payload = json.loads(job.input.split("Input JSON:\n", 1)[1])
        return SimpleNamespace(
            status="completed",
            data=_AuditPayload(
                units=[
                    _UnitVerdict(
                        unit_id=u["unit_id"],
                        markers=[_MarkerVerdict(citation_id=1, verdict="supported")],
                    )
                    for u in payload["units"]
                ]
            ),
            metrics={},
        )

    desk = SimpleNamespace(arun=arun)
    runtime = SimpleNamespace(settings=SimpleNamespace(model="m"), desk=desk)
    cits = [
        CitationEntry(
            citation_id=1,
            evidence_ids=["e1"],
            url="https://a.org",
            title="A",
            publisher="a.org",
            accessed_at="2026-11-27",
        )
    ]
    evs = [
        EvidenceRecord(
            evidence_id="e1",
            task_id="t1",
            query="q",
            requested_url="https://a.org",
            title="A",
            snippet="s",
            extracted_text="text",
        )
    ]
    outcome = asyncio.run(CitationAuditor(runtime).audit(line, cits, evs))
    assert outcome.verdicts[0].sentence == "Call `fn[0](` safely (see docs) for details ."


def test_auditor_code_span_punctuation_leading_marker_and_timeout(monkeypatch) -> None:
    # A code span starting with punctuation after a period stays in the same sentence.
    units = _cited_units("See foo. `!= 0` is false [1].")
    assert [(u.text, u.citation_ids) for u in units] == [
        ("See foo. `!= 0` is false [1].", (1,))
    ]

    # Stripping an unsupported marker at the start of a line leaves no leading space.
    class StripFirstDesk:
        async def arun(self, worker, job):
            del worker, job
            return SimpleNamespace(
                status="completed",
                data=_AuditPayload(
                    units=[
                        _UnitVerdict(
                            unit_id=1,
                            markers=[_MarkerVerdict(citation_id=1, verdict="unsupported")],
                        )
                    ]
                ),
                metrics={},
            )

    outcome = asyncio.run(
        _auditor(StripFirstDesk()).audit("[1] Opening claim.\n\n## References\n- **[1]**", _CITATIONS[:1], _EVIDENCE[:1])
    )
    assert outcome.markdown.splitlines()[0] == "Opening claim."

    # A timed-out batch records a clean message without a dangling colon.
    monkeypatch.setattr("shandu.runtime.calls.STRUCTURED_CALL_SECONDS", 0.01)

    class HangDesk:
        async def arun(self, worker, job):
            del worker, job
            await asyncio.sleep(3600)

    timed_out = asyncio.run(_auditor(HangDesk()).audit(_REPORT, _CITATIONS, _EVIDENCE))
    assert timed_out.failures == ("citation audit batch timed out",)


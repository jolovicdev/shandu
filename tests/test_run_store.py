from __future__ import annotations

import json
from decimal import Decimal

import pytest
from pydantic_ai import RunUsage

from shandu.contracts import Claim, EvidenceRecord, ResearchRequest, RunEvent
from shandu.services.findings import build_findings
from shandu.services.run_store import UNPRICED, RunNotFoundError, RunStore


def test_load_result_carries_the_findings_of_the_stored_evidence(tmp_path) -> None:
    store = RunStore(tmp_path)
    store.create("a", ResearchRequest(query="q"), None)
    record = EvidenceRecord(
        evidence_id="e1",
        task_id="t",
        query="q",
        requested_url="https://example.com/a",
        title="T",
        snippet="s",
        extracted_text="The outage began at 04:09 UTC on July 19.",
        claims=[
            Claim(
                statement="The outage began at 04:09 UTC.",
                quote="The outage began at 04:09 UTC on July 19.",
            )
        ],
    )
    store.append_evidence("a", 0, [record])

    result = store.load_result("a")

    assert [finding.statement for finding in result.findings] == ["The outage began at 04:09 UTC."]
    assert result.findings == build_findings([record])


def test_spend_and_fallbacks_survive_a_reload(tmp_path) -> None:
    store = RunStore(tmp_path)
    store.create("a", ResearchRequest(query="q"), None)
    usage = RunUsage(requests=3, input_tokens=300, cost=Decimal("0.000123"))

    store.save_spend("a", usage, ["plan: timed out"])

    stored = store.load("a")
    assert stored.usage == usage
    assert stored.fallback_reasons == ["plan: timed out"]


def test_the_spend_of_a_shandu_4_run_still_counts(tmp_path) -> None:
    store = RunStore(tmp_path)
    store.create("a", ResearchRequest(query="q"), None)
    totals = {"llm_calls": 5, "prompt_tokens": 100, "completion_tokens": 20, "cost_usd": 0.25}
    (tmp_path / "a" / "status.json").write_text(json.dumps({"llm_totals": totals}))

    usage = store.load("a").usage

    assert (usage.requests, usage.total_tokens, usage.cost) == (5, 120, Decimal("0.25"))


def test_runs_are_listed_newest_first_with_their_report_and_cost(tmp_path) -> None:
    store = RunStore(tmp_path)
    store.create("a", ResearchRequest(query="first"), None)
    store.create("b", ResearchRequest(query="second"), None)
    store.save_report("b", "# Second", [], {"citation_count": 3, "usd_spent": 0.5})

    newest, oldest = store.list_runs()

    assert (newest.run_id, oldest.run_id) == ("b", "a")
    assert (newest.citation_count, newest.usd_spent) == (3, 0.5)
    assert newest.report_path == tmp_path / "b" / "report.md"
    assert (oldest.report_path, oldest.usd_spent) == (None, None)

    store.delete("b")
    assert [run.run_id for run in store.list_runs()] == ["a"]


@pytest.mark.parametrize(
    "files",
    [
        {},
        {"request.json": "{}"},
        {"request.json": '{"query": "a query of another program"}'},
        {"request.json": '["query", "max_iterations", "parallelism"]'},
    ],
)
def test_a_directory_that_is_no_run_is_neither_listed_nor_deleted(tmp_path, files) -> None:
    other = tmp_path / "other"
    other.mkdir()
    for name, text in files.items():
        (other / name).write_text(text, encoding="utf-8")
    store = RunStore(tmp_path)

    assert store.list_runs() == []
    with pytest.raises(RunNotFoundError):
        store.delete("other")
    assert {path.name for path in other.iterdir()} == set(files)


def test_a_run_with_unpriced_calls_is_listed_with_a_partial_cost(tmp_path) -> None:
    store = RunStore(tmp_path)
    store.create("a", ResearchRequest(query="q"), None)
    store.save_report("a", "# R", [], {"usd_spent": 0.5, "unpriced_model_calls": 2})

    assert store.list_runs()[0].cost_is_partial


@pytest.mark.parametrize(
    ("totals", "unpriced"),
    [
        ({"llm_calls": 5, "cost_events": 3, "cost_usd": 0.25}, 2),
        ({"llm_calls": 5, "cost_usd": 0.25}, 0),
        ({"llm_calls": 5}, 5),
    ],
)
def test_the_totals_of_shandu_4_say_how_many_calls_had_no_price(tmp_path, totals, unpriced) -> None:
    store = RunStore(tmp_path)
    store.create("a", ResearchRequest(query="q"), None)
    store._patch_status("a", llm_totals=totals)

    assert store.load("a").usage.details.get(UNPRICED, 0) == unpriced


@pytest.mark.parametrize("run_id", ["../a", "a/b", ".", ".hidden", "", "a\x00"])
def test_a_run_id_cannot_leave_the_store(tmp_path, run_id) -> None:
    with pytest.raises(RunNotFoundError):
        RunStore(tmp_path).report_path(run_id)


def test_a_line_cut_off_by_a_crash_is_skipped(tmp_path) -> None:
    store = RunStore(tmp_path)
    store.create("a", ResearchRequest(query="q"), None)
    events = store.run_dir("a") / "events.jsonl"
    events.write_bytes(b'{"message":"ok"}\n{"message":"\xe2\x80')

    assert [event["message"] for event in store.events("a")] == ["ok"]
    store.append_event("a", RunEvent(stage="complete", message="done"))
    assert [event["message"] for event in store.events("a")] == ["ok", "done"]


def test_a_damaged_status_file_does_not_hide_the_run(tmp_path) -> None:
    store = RunStore(tmp_path)
    store.create("a", ResearchRequest(query="q"), None)
    (store.run_dir("a") / "status.json").write_text("[]", encoding="utf-8")
    (tmp_path / ".hidden").mkdir()

    assert [(run.run_id, run.status) for run in store.list_runs()] == [("a", "unknown")]
    assert store.load("a").usage.requests == 0

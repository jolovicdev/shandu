from __future__ import annotations

import pytest
from cli_fakes import isolate, only_run_id
from fakes import FakeSearch
from pydantic_ai.exceptions import ModelHTTPError, ModelQuotaExceededError
from ui_fakes import Quoting, research, script_research

from shandu.contracts import RunEvent
from shandu.engine import ShanduEngine
from shandu.runtime import ProviderRejectedError, get_async_runner
from shandu.ui.checklist import Checklist

NO_CREDIT = ModelHTTPError.for_category(
    ModelQuotaExceededError, status_code=402, model_name="m", body={"message": "no balance"}
)
WRITE, CHECK = "Write the report", "Check every citation"


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch) -> None:
    isolate(tmp_path, monkeypatch)


def follow(events: list[RunEvent], checklist: Checklist | None = None):
    """Every status in turn, and the states each line passed through."""
    checklist = checklist or Checklist()
    statuses = [checklist.status]
    lines: dict[str, list[str]] = {}
    for event in events:
        checklist.apply(event)
        if checklist.status != statuses[-1]:
            statuses.append(checklist.status)
        for text, state in checklist.items():
            history = lines.setdefault(text, [])
            if not history or history[-1] != state:
                history.append(state)
    return statuses, lines


def assert_in_order(statuses: list[str], *expected: str) -> None:
    remaining = iter(statuses)
    assert all(status in remaining for status in expected), statuses


def test_a_run_settles_each_line_as_its_evidence_arrives(monkeypatch) -> None:
    script_research(monkeypatch)
    events, _ = research()

    statuses, lines = follow(events)

    assert lines["Two sites"] == ["waiting", "working", "done"]
    assert lines["One organisation"] == ["waiting", "working", "half"]
    assert lines["Weak sites"] == ["waiting", "working", "waiting", "open"]
    assert lines[WRITE] == ["waiting", "working", "done"]
    assert lines[CHECK] == ["waiting", "working", "done"]
    assert lines["Break the question down"] == ["working"]
    assert_in_order(
        statuses,
        "Breaking the question down",
        "Planning what to search",
        "Weighing the evidence",
        "Writing the report",
        "Checking each citation against its source",
        "Finishing",
    )
    assert {"Searching for “two sites”", "Reading alpha.org"} <= set(statuses)


def test_a_failed_task_stops_working_on_its_question(monkeypatch) -> None:
    class Flaky(Quoting):
        async def scrape_many(self, urls):
            if "gamma" in urls[0]:
                raise RuntimeError("scraper bug")
            return await super().scrape_many(urls)

    script_research(monkeypatch, scraper=Flaky())
    events, _ = research()

    _, lines = follow(events)

    assert lines["One organisation"] == ["waiting", "working", "waiting", "open"]


def test_a_run_without_an_audit_has_no_line_for_it(monkeypatch) -> None:
    script_research(monkeypatch)
    events, _ = research(audit=False)

    statuses, lines = follow(events, Checklist(audit=False))

    assert CHECK not in lines
    assert lines[WRITE] == ["waiting", "working", "done"]
    assert "Checking each citation against its source" not in statuses


def test_a_resumed_run_opens_with_the_coverage_it_had(monkeypatch) -> None:
    fake = script_research(monkeypatch, reporter=NO_CREDIT)
    with pytest.raises(ProviderRejectedError):
        research()
    fake.runtime.scripts["reporter"] = "# R\n\nOne [1]."
    events: list[RunEvent] = []
    engine = ShanduEngine.from_config()

    get_async_runner().run(engine.resume(only_run_id(), events.append))

    checklist = Checklist()
    checklist.apply(events[0])
    assert checklist.items()[:3] == [
        ("Two sites", "done"),
        ("One organisation", "half"),
        ("Weak sites", "waiting"),
    ]
    assert_in_order(follow(events)[0], "Planning what to search", "Writing the report", "Finishing")


def test_a_report_rewrite_goes_from_the_settled_questions_to_the_report(monkeypatch) -> None:
    fake = script_research(monkeypatch)
    _, result = research()
    fake.search = FakeSearch()
    events: list[RunEvent] = []
    engine = ShanduEngine.from_config()

    get_async_runner().run(engine.rewrite_report(result.run_id, progress_callback=events.append))

    statuses, lines = follow(events)
    assert lines["Two sites"] == ["done"]
    assert lines["One organisation"] == ["half"]
    assert lines["Weak sites"] == ["waiting", "open"]
    assert_in_order(statuses, "Writing the report", "Checking each citation against its source", "Finishing")


def test_a_task_serving_a_question_that_does_not_exist_is_ignored() -> None:
    checklist = Checklist()
    checklist.apply(RunEvent(stage="plan", message="brief", payload={"sub_questions": ["Only?"]}))

    checklist.apply(
        RunEvent(stage="search", message="started", payload={"task_id": "t", "serves": [1, 9]})
    )

    assert checklist.items()[0] == ("Only?", "working")
    assert len(checklist.items()) == 3

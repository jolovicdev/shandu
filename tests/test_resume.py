from __future__ import annotations

import asyncio

import pytest
from fakes import (
    PLAN,
    SYNTHESIS,
    FakeSearch,
    ScriptedRuntime,
)
from orchestrator_fakes import (
    BAD_KEY,
    NO_CREDIT,
    new_pages,
    only_run,
    orchestrator,
    plan_for_iteration,
    planned,
    run,
    web_for,
)

from shandu.contracts import ResearchRequest
from shandu.orchestrator import NoEvidenceError
from shandu.runtime.models import ProviderRejectedError
from shandu.services.run_store import RunStore


def test_a_run_without_evidence_fails_and_resume_tries_again(tmp_path) -> None:
    with pytest.raises(NoEvidenceError):
        run(tmp_path, ScriptedRuntime(), web=FakeSearch(), parallelism=1)

    store, run_id = only_run(tmp_path)
    assert store.load(run_id).status["status"] == "failed"
    assert "NoEvidenceError" in store.load(run_id).status["error"]

    result = asyncio.run(orchestrator(tmp_path, ScriptedRuntime()).resume(run_id))

    assert result.citations
    assert store.load(run_id).status["status"] == "completed"
    assert "error" not in store.load(run_id).status


def interrupted_run(tmp_path) -> tuple[RunStore, str]:
    """A two-iteration run whose account runs dry in the second synthesis,
    after that iteration has read its page. Every call costs $0.50."""
    runtime = ScriptedRuntime(
        cost="0.5",
        planner=[planned("first"), planned("second")],
        synthesizer=[SYNTHESIS, NO_CREDIT],
    )
    with pytest.raises(ProviderRejectedError):
        run(
            tmp_path,
            runtime,
            web=web_for(first="https://old.org/1", second="https://old.org/2"),
            max_iterations=2,
            depth_policy="fixed",
        )
    return only_run(tmp_path)


def resume(tmp_path, run_id, runtime=None, on_event=None, **services):
    runtime = runtime or ScriptedRuntime()
    return asyncio.run(orchestrator(tmp_path, runtime, **services).resume(run_id, on_event))


def test_resume_continues_after_the_last_completed_iteration(tmp_path) -> None:
    store, run_id = interrupted_run(tmp_path)
    runtime = ScriptedRuntime(cost="0.5", planner=planned("second"))

    result = resume(tmp_path, run_id, runtime, web=web_for(second="https://new.org/2"))

    assert "brief_writer" not in runtime.requests
    assert [payload["iteration"] for payload in runtime.payloads("planner")] == [2]
    urls = ["https://old.org/1", "https://new.org/2"]
    assert [record.requested_url for record in result.evidence] == urls
    assert [record.requested_url for _, record in store.load(run_id).evidence] == urls
    assert [e["url"] for e in runtime.payloads("reporter")[0]["evidence"]] == urls
    assert result.run_stats["iterations"] == 2
    # Six calls before the interruption, five after it; the refused one is free.
    assert result.run_stats["usd_spent"] == 5.5
    assert result.brief.sub_questions == ["What is it?"]
    assert store.load(run_id).status["status"] == "completed"


def test_calls_billed_just_before_a_run_fails_count_on_resume(tmp_path) -> None:
    # Four unusable reports from the writer, then its account runs dry.
    writer = ["no heading"] * 4 + [NO_CREDIT]
    with pytest.raises(ProviderRejectedError):
        run(tmp_path, ScriptedRuntime(cost="0.5", reporter=writer))
    store, run_id = only_run(tmp_path)

    assert store.load(run_id).usage.requests == 8
    assert resume(tmp_path, run_id).run_stats["usd_spent"] == 4.0


def test_calls_without_a_price_stay_counted_on_resume(tmp_path) -> None:
    runtime = ScriptedRuntime(reporter=NO_CREDIT)
    with pytest.raises(ProviderRejectedError):
        run(tmp_path, runtime)
    unpriced = len(runtime.requests) - 1
    _, run_id = only_run(tmp_path)

    stats = resume(tmp_path, run_id, ScriptedRuntime(cost="0.5")).run_stats

    assert (stats["unpriced_model_calls"], stats["usd_spent"]) == (unpriced, 1.0)


def test_resume_of_a_run_that_failed_at_the_report_only_writes_it(tmp_path) -> None:
    with pytest.raises(ProviderRejectedError):
        run(tmp_path, ScriptedRuntime(reporter=NO_CREDIT))
    store, run_id = only_run(tmp_path)
    runtime = ScriptedRuntime()
    events = []

    result = resume(tmp_path, run_id, runtime, events.append)

    assert events[0].message == "Resuming run at report stage"
    assert runtime.requests == ["reporter", "auditor"]
    assert result.citations


def test_a_report_written_on_resume_drops_the_failed_ones_fallbacks(tmp_path) -> None:
    with pytest.raises(ProviderRejectedError):
        run(tmp_path, ScriptedRuntime(reporter="no heading", auditor=NO_CREDIT))
    store, run_id = only_run(tmp_path)

    result = resume(tmp_path, run_id)

    assert store.load(run_id).fallback_reasons == []
    assert result.run_stats["agent_fallbacks"] == 0


def test_resume_does_not_research_past_a_decision_to_stop(tmp_path) -> None:
    async def interrupt(event) -> None:
        if event.message == "Iteration 1 synthesized":
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        run(
            tmp_path,
            ScriptedRuntime(planner={**PLAN, "continue_loop": False}),
            interrupt,
            max_iterations=3,
        )
    _, run_id = only_run(tmp_path)
    runtime = ScriptedRuntime()

    result = resume(tmp_path, run_id, runtime)

    assert runtime.requests == ["reporter", "auditor"]
    assert result.run_stats["iterations"] == 1


def test_resume_of_a_completed_run_returns_it_without_model_calls(tmp_path) -> None:
    finished = run(tmp_path, ScriptedRuntime())
    runtime = ScriptedRuntime()

    resumed = resume(tmp_path, finished.run_id, runtime)

    assert runtime.requests == []
    assert resumed.report_markdown == finished.report_markdown
    assert resumed.run_stats == finished.run_stats


def rewrite(tmp_path, run_id, overrides=None, runtime=None):
    runtime = runtime or ScriptedRuntime()
    return asyncio.run(orchestrator(tmp_path, runtime).rewrite_report(run_id, overrides))


def test_rewrite_uses_everything_read_and_leaves_the_run_resumable(tmp_path) -> None:
    store, run_id = interrupted_run(tmp_path)
    runtime = ScriptedRuntime()

    result = rewrite(tmp_path, run_id, {"detail_level": "concise"}, runtime)

    assert runtime.requests == ["reporter", "auditor"]
    assert runtime.payloads("reporter")[0]["detail_level"] == "concise"
    assert len(result.evidence) == 2
    assert store.report_path(run_id).is_file()
    assert store.load(run_id).status["status"] == "failed"
    assert resume(tmp_path, run_id).run_stats["iterations"] == 2


def test_a_rewrite_still_says_that_research_stopped_at_its_budget(tmp_path) -> None:
    stopped = run(
        tmp_path,
        ScriptedRuntime(cost="0.5", planner=plan_for_iteration),
        web=new_pages(3),
        max_iterations=3,
        depth_policy="fixed",
        max_cost_usd=1.0,
    )

    assert rewrite(tmp_path, stopped.run_id).run_stats["stopped_at_cost_budget"] is True


def test_each_rewrite_adds_its_spend_to_the_runs(tmp_path) -> None:
    finished = run(tmp_path, ScriptedRuntime(cost="0.01"))

    rewrite(tmp_path, finished.run_id, runtime=ScriptedRuntime(cost="0.01"))
    result = rewrite(tmp_path, finished.run_id, runtime=ScriptedRuntime(cost="0.01"))

    assert result.run_stats["agent_model_calls"] == 10
    assert result.run_stats["usd_spent"] == 0.1


def test_a_failed_rewrite_keeps_a_completed_run_completed(tmp_path) -> None:
    finished = run(tmp_path, ScriptedRuntime())

    with pytest.raises(ProviderRejectedError):
        rewrite(tmp_path, finished.run_id, runtime=ScriptedRuntime(reporter=BAD_KEY))

    store, run_id = only_run(tmp_path)
    assert store.load(run_id).status["status"] == "completed"
    assert store.report_path(run_id).read_text(encoding="utf-8") == finished.report_markdown


@pytest.mark.parametrize("overrides", [{"writer": "x"}, {"detail_level": "bogus"}])
def test_rewrite_rejects_overrides_it_cannot_apply(tmp_path, overrides) -> None:
    finished = run(tmp_path, ScriptedRuntime())

    with pytest.raises(ValueError):
        rewrite(tmp_path, finished.run_id, overrides)


def test_rewrite_needs_stored_evidence(tmp_path) -> None:
    RunStore(tmp_path / "runs").create("empty", ResearchRequest(query="q"), None)

    with pytest.raises(NoEvidenceError):
        rewrite(tmp_path, "empty")

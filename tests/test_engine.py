from __future__ import annotations

import asyncio

import pytest
from fakes import FakeScraper, FakeSearch, ScriptedRuntime, hit
from pydantic_ai.exceptions import ModelAuthenticationError, ModelHTTPError

from shandu.config import ROLES
from shandu.contracts import ResearchRequest
from shandu.engine import ShanduEngine
from shandu.runtime.models import ProviderRejectedError
from shandu.services.run_store import RunNotFoundError, RunStore

REQUEST = ResearchRequest(query="q", max_iterations=1)


@pytest.fixture
def services(monkeypatch):
    """The search and scrape services the engine builds, faked."""
    closed = []

    def faked(base, *args):
        class Fake(base):
            async def aclose(self) -> None:
                closed.append(base)

        return lambda: Fake(*args)

    monkeypatch.setattr(
        "shandu.engine.SearchService", faked(FakeSearch, [hit("https://example.com/a")])
    )
    monkeypatch.setattr("shandu.engine.ScholarlySearchService", faked(FakeSearch))
    monkeypatch.setattr("shandu.engine.ScrapeService", faked(FakeScraper))
    return closed


@pytest.fixture
def engine(tmp_path, services) -> ShanduEngine:
    return ShanduEngine(ScriptedRuntime(), RunStore(tmp_path))


def test_the_stream_yields_every_event_of_the_run(engine) -> None:
    async def collect():
        return [event async for event in engine.stream(REQUEST)]

    events = asyncio.run(collect())

    assert events[0].stage == "bootstrap"
    assert events[-1].stage == "complete"
    (run,) = engine.list_runs()
    stored = engine.inspect_run(run.run_id)["events"]
    assert [event.message for event in events] == [event["message"] for event in stored]


class _Fatal(BaseException):
    pass


@pytest.mark.parametrize(
    ("error", "raised"),
    [
        (
            ModelHTTPError.for_category(ModelAuthenticationError, status_code=401, model_name="m"),
            ProviderRejectedError,
        ),
        (_Fatal(), _Fatal),
    ],
    ids=["rejection", "base exception"],
)
def test_the_stream_raises_what_ended_the_run(tmp_path, services, error, raised) -> None:
    def fail(payload):
        raise error

    engine = ShanduEngine(ScriptedRuntime(planner=fail), RunStore(tmp_path))
    seen = []

    async def collect() -> None:
        async with asyncio.timeout(5):
            async for event in engine.stream(REQUEST):
                seen.append(event.message)

    with pytest.raises(raised):
        asyncio.run(collect())

    assert seen == ["Initializing run", "Research brief ready"]


def test_closing_the_stream_cancels_the_run(engine) -> None:
    async def main() -> None:
        stream = engine.stream(REQUEST)
        await anext(stream)
        await stream.aclose()
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(main())

    (run,) = engine.list_runs()
    assert run.status == "cancelled"


def test_a_stored_run_can_be_inspected_rewritten_and_deleted(engine) -> None:
    result = engine.run_sync(REQUEST)
    run_id = result.run_id

    inspected = engine.inspect_run(run_id)
    assert inspected["status"] == "completed"
    assert inspected["error"] is None
    assert inspected["request"]["query"] == "q"
    assert inspected["settings"]["model"] == "test:model"
    assert inspected["run_stats"] == result.run_stats
    assert engine.load_run(run_id).report_markdown == result.report_markdown
    assert engine.report_path(run_id).is_file()
    assert asyncio.run(engine.resume(run_id)).report_markdown == result.report_markdown
    rewritten = asyncio.run(engine.rewrite_report(run_id, {"audit": False}))
    assert rewritten.citation_audit == []

    engine.delete_run(run_id)
    assert engine.list_runs() == []
    with pytest.raises(RunNotFoundError):
        engine.inspect_run(run_id)


class _WithoutKeyFor(ScriptedRuntime):
    """Cannot build the model of some roles."""

    def __init__(self, *roles: str) -> None:
        super().__init__()
        self.roles = roles

    def model_for(self, role):
        if role in self.roles:
            raise ProviderRejectedError("key", f"no key for the {role}")
        return super().model_for(role)


@pytest.fixture
def engine_without(tmp_path, services):
    return lambda *roles: ShanduEngine(_WithoutKeyFor(*roles), RunStore(tmp_path))


@pytest.mark.parametrize("role", ROLES)
def test_a_role_without_a_key_stops_a_run_before_it_starts(engine_without, role) -> None:
    engine = engine_without(role)

    with pytest.raises(ProviderRejectedError, match=role):
        engine.run_sync(REQUEST)

    assert engine.list_runs() == []


def test_only_the_roles_still_needed_must_have_a_key(engine_without) -> None:
    unaudited = REQUEST.model_copy(update={"audit": False})
    run_id = engine_without("auditor").run_sync(unaudited).run_id

    finished = asyncio.run(engine_without(*ROLES).resume(run_id))
    assert finished.report_markdown

    engine_without()._store.set_status(run_id, "failed")
    writer_only = engine_without(*(role for role in ROLES if role != "writer"))
    assert asyncio.run(writer_only.resume(run_id)).report_markdown == finished.report_markdown
    with pytest.raises(ProviderRejectedError, match="writer"):
        asyncio.run(engine_without("writer").rewrite_report(run_id))


def test_ai_search_and_clarifying_questions_use_the_engines_runtime(tmp_path, services) -> None:
    runtime = ScriptedRuntime(clarifier={"questions": ["Which year?"]})
    engine = ShanduEngine(runtime, RunStore(tmp_path))

    assert engine.ai_search_sync("markets").answer_markdown.startswith("# Answer")
    assert asyncio.run(engine.clarifying_questions("q")) == ["Which year?"]


def test_closing_the_engine_closes_its_services(engine, services) -> None:
    engine.close()

    assert services == [FakeSearch, FakeSearch, FakeScraper]


def test_a_service_that_fails_to_close_leaves_none_of_the_others_open(engine, services) -> None:
    failing = engine._closables[0]

    async def fail() -> None:
        services.append("failed")
        raise OSError("session is gone")

    failing.aclose = fail

    with pytest.raises(OSError, match="session is gone"):
        engine.close()

    assert services == ["failed", FakeSearch, FakeScraper]


def test_the_engine_from_config_takes_a_writer_override(monkeypatch, tmp_path, services) -> None:
    monkeypatch.setattr("shandu.engine.default_run_store", lambda: RunStore(tmp_path))

    engine = ShanduEngine.from_config(writer_model="ollama:pen")

    assert engine._orchestrator._runtime.settings.role_models["writer"] == "ollama:pen"

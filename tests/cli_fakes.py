"""The CLI under test: a home of its own, and scripted models behind the real engine."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner, Result
from fakes import FakeScraper, FakeSearch, ScriptedRuntime, hit

from shandu.cli import cli
from shandu.config import Config, config
from shandu.contracts import ResearchRequest
from shandu.runtime.models import ModelRuntime
from shandu.services.run_store import default_run_store


def isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the settings at an empty home, away from the developer's own."""
    for name in list(os.environ):
        if name.startswith("SHANDU_") or name.endswith("_API_KEY"):
            monkeypatch.delenv(name)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "__dict__", vars(Config()))
    return home


def script_engine(
    monkeypatch: pytest.MonkeyPatch, *, scraper: FakeScraper | None = None, **scripts
) -> SimpleNamespace:
    fake = SimpleNamespace(
        runtime=ScriptedRuntime(**scripts),
        search=FakeSearch([hit("https://a.example.org/page")]),
        scraper=scraper or FakeScraper(),
        writer_models=[],
    )

    def from_config(cls, writer_model=None):
        fake.writer_models.append(writer_model)
        return fake.runtime

    monkeypatch.setattr(ModelRuntime, "from_config", classmethod(from_config))
    monkeypatch.setattr("shandu.engine.SearchService", lambda: fake.search)
    monkeypatch.setattr("shandu.engine.ScholarlySearchService", FakeSearch)
    monkeypatch.setattr("shandu.engine.ScrapeService", lambda: fake.scraper)
    return fake


def shandu(*args: str, input: str | None = None) -> Result:
    return CliRunner(mix_stderr=False).invoke(cli, list(args), input=input)


def stored_run(run_id: str, status: str = "completed", report: str = "# R") -> None:
    store = default_run_store()
    store.create(run_id, ResearchRequest(query="q"), None)
    store.set_status(run_id, status)
    if report:
        store.save_report(run_id, report, [], {})


def only_run_id() -> str:
    [run] = default_run_store().list_runs()
    return run.run_id


def words(text: str) -> str:
    """Terminal output with its line wrapping undone."""
    return " ".join(text.split())

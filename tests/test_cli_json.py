"""--json-output: the result alone on stdout, for another program to read."""

from __future__ import annotations

import json

import pytest
from cli_fakes import isolate, only_run_id, script_engine, shandu
from click.testing import CliRunner

from shandu.cli import cli


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    return isolate(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    return script_engine(monkeypatch)


def test_run_json_output_keeps_the_events_on_stderr() -> None:
    result = shandu("run", "q", "--json-output")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["run_id"] == only_run_id()
    assert "The claim holds" in payload["report_markdown"]
    assert "Research brief ready" in result.stderr


def test_run_without_json_output_prints_the_events_on_stdout() -> None:
    result = shandu("run", "q")

    assert result.exit_code == 0, result.output
    assert "Research brief ready" in result.stdout


@pytest.mark.parametrize("command", ["resume", "report", "aisearch"])
def test_every_json_command_prints_json_alone(command) -> None:
    shandu("run", "q")
    target = "q" if command == "aisearch" else only_run_id()[:8]

    result = shandu(command, target, "--json-output")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert "[1]" in payload["answer_markdown" if command == "aisearch" else "report_markdown"]


def test_json_output_to_a_file_saves_the_full_result(tmp_path) -> None:
    result = shandu("run", "q", "--json-output", "--output", "result.json")

    assert result.exit_code == 0, result.output
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["run_id"] == only_run_id()


def test_json_output_keeps_every_character_on_a_legacy_encoding(fake) -> None:
    fake.runtime.scripts["reporter"] = "# Report\n\nA window of ≥12 h [1]."

    result = CliRunner(mix_stderr=False, charset="ascii").invoke(cli, ["run", "q", "--json-output"])

    assert result.exit_code == 0, result.output
    assert "≥12 h" in json.loads(result.stdout)["report_markdown"]


def test_json_output_has_no_ansi_under_force_color(monkeypatch) -> None:
    monkeypatch.setenv("FORCE_COLOR", "1")

    result = shandu("run", "q", "--json-output")

    assert result.exit_code == 0, result.output
    assert "\x1b[" not in result.stdout
    json.loads(result.stdout)

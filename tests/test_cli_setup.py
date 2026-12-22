"""configure, info, and what the CLI says about a missing key."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from cli_fakes import isolate, shandu, words

from shandu.config import Config, config
from shandu.runtime.models import api_key

REPO_ROOT = Path(__file__).resolve().parent.parent
# Model, key, temperature, max tokens, iterations, subagents.
ACCEPT_ALL = "\n" * 6


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    return isolate(tmp_path, monkeypatch)


def _save_file(home: Path, **api: object) -> None:
    (home / ".shandu").mkdir(parents=True, exist_ok=True)
    (home / ".shandu" / "config.json").write_text(json.dumps({"api": api}), encoding="utf-8")
    config.__init__()


def _file(home: Path) -> dict:
    return json.loads((home / ".shandu" / "config.json").read_text(encoding="utf-8"))


def test_configure_saves_every_answer(home) -> None:
    result = shandu("configure", input="openai:gpt-5\nsk-new\n0.5\n1000\n3\n4\n")

    assert result.exit_code == 0, result.output
    assert _file(home) == {
        "api": {"model": "openai:gpt-5", "api_key": "sk-new", "temperature": 0.5, "max_tokens": 1000},
        "orchestration": {"max_iterations": 3, "parallelism": 4},
    }
    assert "sk-new" not in result.output
    assert "No API key" not in result.stdout


def test_configure_keeps_the_saved_key_for_the_same_provider(home) -> None:
    _save_file(home, api_key="sk-deepseek")

    result = shandu("configure", input="deepseek:deepseek-pro\n\n\n\n\n\n")

    assert result.exit_code == 0, result.output
    assert _file(home)["api"] == {"model": "deepseek:deepseek-pro", "api_key": "sk-deepseek"}


def test_configure_clears_the_saved_key_when_the_provider_changes(home) -> None:
    _save_file(home, api_key="sk-deepseek")

    result = shandu("configure", input="openai:gpt-5\n" + "\n" * 5)

    assert result.exit_code == 0, result.output
    assert "api_key" not in _file(home)["api"]
    assert "No API key in OPENAI_API_KEY" in words(result.stdout)


def test_configure_under_an_overriding_model_drops_the_other_providers_key(
    home, monkeypatch
) -> None:
    _save_file(home, api_key="sk-deepseek")
    monkeypatch.setenv("SHANDU_MODEL", "openai:gpt-5")
    config.__init__()

    result = shandu("configure", input=ACCEPT_ALL)

    assert result.exit_code == 0, result.output
    monkeypatch.delenv("SHANDU_MODEL")
    config.__init__()
    assert api_key("openai:gpt-5") is None


def test_configure_never_hands_an_exported_key_to_another_provider(home, monkeypatch) -> None:
    _save_file(home, api_key="sk-deepseek")
    monkeypatch.setenv("SHANDU_MODEL", "openai:gpt-5")
    monkeypatch.setenv("SHANDU_API_KEY", "sk-openai")
    config.__init__()

    result = shandu("configure", input="deepseek:deepseek-pro\n" + "\n" * 5)

    assert result.exit_code == 0, result.output
    assert api_key("deepseek:deepseek-pro") == "sk-deepseek"


@pytest.mark.parametrize("typo", ["gpt-4o", "opnai:gpt-5", "   "])
def test_configure_asks_again_for_a_model_without_a_known_provider(home, typo) -> None:
    result = shandu("configure", input=f"{typo}\nopenai:gpt-5\n" + "\n" * 5)

    assert result.exit_code == 0, result.output
    assert "provider:model" in result.output
    assert _file(home)["api"]["model"] == "openai:gpt-5"


def test_configure_accepts_a_model_written_the_litellm_way(home) -> None:
    result = shandu("configure", input="gemini/gemini-3-pro\n" + "\n" * 5)

    assert result.exit_code == 0, result.output
    assert Config().provider == "google"


def test_configure_asks_no_key_for_a_provider_that_manages_its_own() -> None:
    result = shandu("configure", input="ollama:llama3\n" + "\n" * 4)

    assert result.exit_code == 0, result.output
    assert "API key" not in result.output


def test_configure_offers_the_nearest_allowed_value_for_an_oversized_one(home) -> None:
    (home / ".shandu").mkdir(parents=True)
    (home / ".shandu" / "config.json").write_text(
        json.dumps({"api": {"temperature": 9}, "orchestration": {"max_iterations": 99, "parallelism": 99}}),
        encoding="utf-8",
    )
    config.__init__()

    result = shandu("configure", input=ACCEPT_ALL)

    assert result.exit_code == 0, result.output
    assert _file(home)["api"]["temperature"] == 2.0
    assert _file(home)["orchestration"] == {"max_iterations": 8, "parallelism": 8}


def test_info_shows_the_models_key_status_and_storage(home, monkeypatch) -> None:
    monkeypatch.setenv("SHANDU_MODEL_EXTRACTOR", "openrouter:qwen/qwen3")
    config.__init__()

    missing = words(shandu("info").stdout)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    found = words(shandu("info").stdout)

    assert "deepseek:deepseek-flash" in missing
    assert "model (extractor) openrouter:qwen/qwen3" in missing
    assert "not set (DEEPSEEK_API_KEY)" in missing
    assert "not set" not in found and "sk-test" not in found
    assert str((home / ".shandu" / "storage").resolve()) in found.replace(" ", "")


def test_info_reports_provider_managed_credentials(monkeypatch) -> None:
    monkeypatch.setenv("SHANDU_MODEL", "ollama:llama3")
    config.__init__()

    result = shandu("info")

    assert result.exit_code == 0, result.output
    assert "managed by the provider" in words(result.stdout)


@pytest.mark.parametrize(
    "key,warned", [("", True), ("your_provider_api_key_here", True), ("sk-test", False)]
)
def test_the_home_screen_says_when_the_key_is_missing(monkeypatch, key, warned) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", key)

    result = shandu()

    assert result.exit_code == 0, result.output
    assert ("No API key in DEEPSEEK_API_KEY" in words(result.stdout)) is warned


def test_a_run_without_a_key_exits_naming_the_variable() -> None:
    result = shandu("run", "q")

    assert result.exit_code == 1
    assert "DEEPSEEK_API_KEY is not set" in result.stderr


def test_cli_loads_dotenv_from_the_working_directory(tmp_path) -> None:
    (tmp_path / ".env").write_text("SHANDU_MODEL=openai:probe-model\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}

    completed = subprocess.run(
        [sys.executable, "-m", "shandu.cli", "info"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )

    assert completed.returncode == 0, completed.stderr
    assert "openai:probe-model" in completed.stdout

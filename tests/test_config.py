"""Settings: defaults, then ~/.shandu/config.json, then the environment."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from shandu.config import DEFAULT_CONFIG, Config, config, split_model
from shandu.runtime.models import api_key

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch) -> Path:
    for name in list(os.environ):
        if name.startswith("SHANDU_") or name.endswith("_API_KEY"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    # api_key reads the shared settings.
    monkeypatch.setattr(config, "__dict__", vars(Config()))
    return tmp_path


def _write(home: Path, payload: object) -> Path:
    path = home / ".shandu" / "config.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    return path


def _load() -> Config:
    config.__init__()
    return config


def test_the_file_overrides_defaults_and_the_environment_overrides_the_file(
    home, monkeypatch
) -> None:
    _write(home, {"api": {"temperature": 0.9, "max_tokens": 1000}})
    monkeypatch.setenv("SHANDU_MAX_TOKENS", "2000")

    loaded = _load()

    assert loaded.get("api", "model") == DEFAULT_CONFIG["api"]["model"]
    assert loaded.get("api", "temperature") == 0.9
    assert loaded.get("api", "max_tokens") == 2000


def test_save_writes_only_what_the_user_set(home, monkeypatch) -> None:
    path = _write(home, {"api": {"model": DEFAULT_CONFIG["api"]["model"], "temperature": 0.9}})
    monkeypatch.setenv("SHANDU_API_KEY", "env-key")
    monkeypatch.setenv("SHANDU_MODEL", "openai:gpt-5")
    monkeypatch.setenv("SHANDU_MODEL_WRITER", "openai:gpt-5-pro")
    loaded = _load()
    loaded.set("orchestration", "parallelism", 5)

    loaded.save()

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "api": {"temperature": 0.9},
        "orchestration": {"parallelism": 5},
    }


_WHOLE_CONFIG = {
    "api": {"model": "deepseek/deepseek-chat", "temperature": 0.9, "max_tokens": 8192},
    "runtime": {
        "storage_dir": ".blackgeorge",
        "structured_output_retries": 3,
        "max_iterations": 12,
        "max_tool_calls": 24,
    },
    "orchestration": {"max_results_per_query": 10, "max_pages_per_task": 3, "detail_level": "high"},
}


def test_a_whole_config_of_an_old_release_keeps_only_what_the_user_chose(home) -> None:
    path = _write(home, _WHOLE_CONFIG)

    loaded = _load()

    for section, key in (
        ("api", "model"),
        ("api", "max_tokens"),
        ("runtime", "storage_dir"),
        ("orchestration", "max_pages_per_task"),
        ("orchestration", "detail_level"),
    ):
        assert loaded.get(section, key) == DEFAULT_CONFIG[section][key]
    loaded.save()
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "api": {"temperature": 0.9},
        "orchestration": {"max_results_per_query": 10},
    }


def test_a_chosen_value_equal_to_an_old_default_is_kept(home) -> None:
    _write(home, _WHOLE_CONFIG)
    loaded = _load()
    loaded.set("api", "max_tokens", 8192)
    loaded.save()

    assert _load().get("api", "max_tokens") == 8192


def test_the_retired_default_model_loads_as_the_current_one(home) -> None:
    _write(home, {"api": {"model": "deepseek/deepseek-v4-flash"}})

    assert _load().get("api", "model") == DEFAULT_CONFIG["api"]["model"]


def test_the_saved_file_is_readable_by_its_owner_alone(home) -> None:
    loaded = _load()
    loaded.set("api", "api_key", "secret")
    loaded.save()
    assert stat.S_IMODE(loaded.path.stat().st_mode) == 0o600

    loaded.path.chmod(0o644)
    loaded.save()

    assert stat.S_IMODE(loaded.path.stat().st_mode) == 0o600


@pytest.mark.parametrize("text", ["{", "[]", '"x"', '{"api": 5}'])
def test_a_malformed_file_is_warned_about_and_ignored(home, caplog, text) -> None:
    _write(home, text)

    loaded = _load()

    assert loaded.get("api", "model") == DEFAULT_CONFIG["api"]["model"]
    assert "Ignoring malformed config" in caplog.text


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("api", "temperature", "hot"),
        ("api", "temperature", -1),
        ("api", "max_tokens", 0),
        ("api", "model", 5),
        ("api", "models", ["openai:gpt-5"]),
        ("api", "models", {"writer": 5}),
        ("runtime", "storage_dir", None),
        ("orchestration", "max_iterations", "many"),
        ("orchestration", "detail_level", "huge"),
        ("orchestration", "depth_policy", "sometimes"),
        ("scraper", "timeout", "soon"),
        ("scraper", "max_concurrent_per_domain", 0),
        ("scraper", "domain_base_delay", -1),
        ("scraper", "max_attempts", "many"),
    ],
)
def test_an_unusable_value_in_the_file_is_warned_about_and_ignored(
    home, caplog, section, key, value
) -> None:
    _write(home, {section: {key: value}})

    loaded = _load()

    assert loaded.get(section, key) == DEFAULT_CONFIG[section][key]
    assert f"{section}.{key}" in caplog.text


def test_a_warning_about_an_unusable_key_does_not_print_it(home, caplog) -> None:
    _write(home, {"api": {"api_key": ["sk-secret"]}})

    _load()

    assert "api.api_key" in caplog.text
    assert "sk-secret" not in caplog.text


@pytest.mark.parametrize(
    "variable,value",
    [
        ("SHANDU_TEMPERATURE", "hot"),
        ("SHANDU_TEMPERATURE", "nan"),
        ("SHANDU_MAX_TOKENS", "-5"),
        ("SHANDU_MAX_TOKENS", "lots"),
    ],
)
def test_an_invalid_environment_value_is_warned_about_and_ignored(
    monkeypatch, caplog, variable, value
) -> None:
    monkeypatch.setenv(variable, value)

    loaded = _load()

    key = variable.removeprefix("SHANDU_").lower()
    assert loaded.get("api", key) == DEFAULT_CONFIG["api"][key]
    assert variable in caplog.text


def test_a_role_model_from_the_environment_joins_the_saved_ones(home, monkeypatch) -> None:
    _write(home, {"api": {"models": {"writer": "openai:a", "planner": "openai:b"}}})
    monkeypatch.setenv("SHANDU_MODEL_WRITER", "openai:c")

    assert _load().get("api", "models") == {"writer": "openai:c", "planner": "openai:b"}


def test_the_saved_key_is_used_for_the_default_models_provider_only(home, monkeypatch) -> None:
    _write(home, {"api": {"api_key": "sk-deepseek"}})
    _load()

    assert api_key("deepseek:deepseek-pro") == "sk-deepseek"
    assert api_key("openai:gpt-5") is None
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-shell")
    assert api_key("deepseek:deepseek-pro") == "sk-shell"


def test_an_overriding_model_of_another_provider_never_gets_the_saved_key(
    home, monkeypatch
) -> None:
    path = _write(home, {"api": {"api_key": "sk-deepseek"}})
    monkeypatch.setenv("SHANDU_MODEL", "openai:gpt-5")

    loaded = _load()

    assert api_key("openai:gpt-5") is None
    loaded.save()
    assert json.loads(path.read_text(encoding="utf-8"))["api"]["api_key"] == "sk-deepseek"


def test_shandu_api_key_belongs_to_the_overriding_model(home, monkeypatch) -> None:
    _write(home, {"api": {"api_key": "sk-deepseek"}})
    monkeypatch.setenv("SHANDU_MODEL", "openai:gpt-5")
    monkeypatch.setenv("SHANDU_API_KEY", "sk-openai")
    _load()

    assert api_key("openai:gpt-5") == "sk-openai"


@pytest.mark.parametrize("placeholder", ["your_provider_api_key_here", "changeme", "xxx"])
def test_a_placeholder_is_not_a_key(home, monkeypatch, placeholder) -> None:
    _write(home, {"api": {"api_key": placeholder}})
    monkeypatch.setenv("DEEPSEEK_API_KEY", placeholder)
    _load()

    assert api_key("deepseek:deepseek-flash") is None


@pytest.mark.parametrize(
    "written,expected",
    [
        ("deepseek:deepseek-flash", ("deepseek", "deepseek-flash")),
        ("deepseek/deepseek-flash", ("deepseek", "deepseek-flash")),
        ("openrouter/meta-llama/llama-3:free", ("openrouter", "meta-llama/llama-3:free")),
        ("openrouter:minimax/minimax-m2", ("openrouter", "minimax/minimax-m2")),
        ("gemini/gemini-3-pro", ("google", "gemini-3-pro")),
        ("gpt-4o", ("", "gpt-4o")),
    ],
)
def test_models_are_read_as_provider_and_name(written, expected) -> None:
    assert split_model(written) == expected


@pytest.mark.parametrize("value", [".shandu-here", "~/elsewhere"])
def test_the_storage_dir_is_absolute(home, monkeypatch, value) -> None:
    monkeypatch.chdir(home)
    monkeypatch.setenv("SHANDU_STORAGE_DIR", value)

    assert _load().storage_dir == (home / value.removeprefix("~/")).resolve()


def test_copying_env_example_changes_no_setting() -> None:
    lines = (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()

    active = [line for line in lines if line.strip() and not line.startswith("#")]

    assert [line for line in active if line.partition("=")[2].strip()] == []
    assert "# SHANDU_MODEL=deepseek:deepseek-flash" in lines

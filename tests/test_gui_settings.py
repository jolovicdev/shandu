from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr
import pytest

from shandu.config import Config, config
from shandu.runtime.models import api_key
from shandu.ui.gradio import actions, layout, settings

_FORM = {
    "model": "deepseek:deepseek-flash",
    "api_key_value": "",
    "temperature": 0.2,
    "max_tokens": 32768,
    "max_iterations": 2,
    "parallelism": 3,
    "detail_level": "auto",
    "depth_policy": "adaptive",
    "max_results_per_query": 8,
    "max_pages_per_task": 6,
}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch) -> Path:
    for name in list(os.environ):
        if name.startswith("SHANDU_") or name.endswith("_API_KEY"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(config, "__dict__", vars(Config()))
    return tmp_path


def _save(**changes: object) -> str:
    return settings.save_configuration(**{**_FORM, **changes})


def test_saved_settings_load_again() -> None:
    _save(
        model=" openai:gpt-5 ",
        api_key_value="sk-openai",
        temperature=0.7,
        max_iterations=4,
        detail_level="high",
        depth_policy="fixed",
    )
    config.__init__()

    defaults = settings.load_defaults()

    assert (defaults.model, defaults.temperature, defaults.max_iterations) == ("openai:gpt-5", 0.7, 4)
    assert (defaults.detail_level, defaults.depth_policy) == ("high", "fixed")
    assert api_key("openai:gpt-5") == "sk-openai"


@pytest.mark.parametrize(
    "field,typed,saved",
    [
        ("temperature", 9, 2),
        ("temperature", "hot", 0.2),
        ("temperature", None, 0.2),
        ("max_tokens", 0, 1),
        ("max_tokens", float("inf"), 32768),
        ("max_tokens", 99999999999999999999, 1_000_000),
        ("max_iterations", 99, 8),
        ("parallelism", 0, 1),
        ("max_results_per_query", 99, 20),
        ("max_pages_per_task", 99, 10),
        ("detail_level", "huge", "auto"),
        ("depth_policy", None, "adaptive"),
    ],
)
def test_a_typed_value_is_held_within_its_bounds(field, typed, saved) -> None:
    _save(**{field: typed})

    assert getattr(settings.load_defaults(), field) == saved


def test_a_field_left_blank_keeps_the_number_in_use() -> None:
    _save(max_tokens=20000, parallelism=5)

    _save(max_tokens=None, parallelism="many")

    defaults = settings.load_defaults()
    assert (defaults.max_tokens, defaults.parallelism) == (20000, 5)


def test_a_hand_edited_file_loads_within_bounds(home) -> None:
    (home / ".shandu").mkdir()
    (home / ".shandu" / "config.json").write_text(
        json.dumps({"api": {"temperature": 9}, "orchestration": {"parallelism": 99}}),
        encoding="utf-8",
    )
    config.__init__()

    defaults = settings.load_defaults()

    assert (defaults.temperature, defaults.parallelism) == (2, 8)


def test_a_blank_key_keeps_the_saved_one_for_the_same_provider() -> None:
    _save(api_key_value="sk-deepseek")

    _save(model="deepseek:deepseek-pro")

    assert api_key("deepseek:deepseek-pro") == "sk-deepseek"


def test_a_new_provider_without_a_key_drops_the_previous_one() -> None:
    _save(api_key_value="sk-deepseek")

    _save(model="openai:gpt-5")

    assert api_key("openai:gpt-5") is None
    assert "sk-deepseek" not in config.path.read_text(encoding="utf-8")


def test_saving_under_an_overriding_model_drops_the_other_providers_key(monkeypatch) -> None:
    _save(api_key_value="sk-deepseek")
    monkeypatch.setenv("SHANDU_MODEL", "openai:gpt-5")
    config.__init__()

    _save(model="openai:gpt-5")

    monkeypatch.delenv("SHANDU_MODEL")
    config.__init__()
    assert api_key("openai:gpt-5") is None


def test_an_environment_key_stays_with_the_provider_it_was_exported_for(monkeypatch) -> None:
    _save(api_key_value="sk-deepseek")
    monkeypatch.setenv("SHANDU_MODEL", "openai:gpt-5")
    monkeypatch.setenv("SHANDU_API_KEY", "sk-openai")
    config.__init__()

    _save(model="deepseek:deepseek-pro")
    assert api_key("deepseek:deepseek-pro") == "sk-deepseek"

    _save(model="anthropic:claude")
    assert api_key("anthropic:claude") is None

    _save(model="openai:gpt-5-mini")
    assert api_key("openai:gpt-5-mini") == "sk-openai"
    assert "sk-openai" not in config.path.read_text(encoding="utf-8")


def test_a_typed_key_replaces_the_environments_until_shandu_restarts(monkeypatch) -> None:
    monkeypatch.setenv("SHANDU_API_KEY", "sk-exported")
    config.__init__()

    _save(api_key_value="sk-typed")
    _save()

    assert api_key("deepseek:deepseek-flash") == "sk-typed"


@pytest.mark.parametrize("typo", ["gpt-4o", "opnai:gpt-5", "  "])
def test_a_model_without_a_known_provider_is_not_saved(typo) -> None:
    _save(api_key_value="sk-deepseek")

    message = _save(model=typo, parallelism=5)

    assert message.startswith("Not saved.") and "provider:model" in message
    config.__init__()
    assert settings.load_defaults().model == "deepseek:deepseek-flash"
    assert settings.load_defaults().parallelism == 3


def test_save_says_whether_the_key_is_in_place(monkeypatch) -> None:
    missing = _save()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "your_provider_api_key_here")
    placeholder = _save()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    found = _save()
    managed = _save(model="ollama:llama3")

    assert missing.endswith("no API key yet. Paste one above or set DEEPSEEK_API_KEY.")
    assert placeholder == missing
    assert found.endswith("its API key is set.")
    assert managed.endswith("its provider manages the key.")


def test_reloading_the_settings_clears_a_key_typed_for_another_model() -> None:
    demo = layout.build_gui()
    labels = [
        [getattr(output, "label", None) for output in handler.outputs]
        for handler in demo.fns.values()
        if getattr(handler.fn, "__name__", "") == "load_settings"
    ]
    model, key, *_ = actions.load_settings()

    assert len(labels) == 2 and all(names[:2] == ["Model", "API key"] for names in labels)
    assert (model, key) == ("deepseek:deepseek-flash", "")


def test_the_save_button_clears_the_typed_key_and_shows_what_was_saved() -> None:
    message, model, key_field, _, max_tokens, *_, masthead = actions.save_action(
        "openai:gpt-5", "sk-secret", 0.2, 0, 2, 3, "auto", "adaptive", 8, 6
    )
    refused, *unchanged = actions.save_action(
        "gpt-5", "sk-secret", 0.2, 0, 2, 3, "auto", "adaptive", 8, 6
    )

    assert message.startswith("Saved.")
    assert "openai:gpt-5" in masthead
    assert (key_field, model, max_tokens) == ("", "openai:gpt-5", 1)
    assert "sk-secret" not in message + masthead
    assert refused.startswith("Not saved.") and unchanged == [gr.skip()] * 11

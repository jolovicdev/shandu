from __future__ import annotations

from shandu.ui.gradio import settings


def _isolate_config(monkeypatch) -> dict[tuple[str, str], object]:
    store: dict[tuple[str, str], object] = {}
    monkeypatch.setattr(
        settings.config, "get", lambda section, key, default=None: store.get((section, key), default)
    )
    monkeypatch.setattr(
        settings.config, "set", lambda section, key, value: store.__setitem__((section, key), value)
    )
    monkeypatch.setattr(settings.config, "save", lambda: None)
    monkeypatch.setattr(settings.config, "apply_provider_api_key", lambda: None)
    return store


_ARGS = {
    "model": "deepseek/deepseek-v4-flash",
    "api_key_env": "DEEPSEEK_API_KEY",
    "api_key_value": "",
    "temperature": 0.2,
    "max_tokens": 32768,
    "max_iterations": 2,
    "parallelism": 3,
    "detail_level": "high",
    "depth_policy": "adaptive",
    "max_results_per_query": 8,
    "max_pages_per_task": 6,
}


def test_save_configuration_resets_runtime_only_when_runtime_values_change(
    monkeypatch,
) -> None:
    _isolate_config(monkeypatch)
    resets: list[int] = []
    monkeypatch.setattr(settings, "reset_bootstrap", lambda: resets.append(1))

    settings.save_configuration(**_ARGS)
    assert len(resets) == 1

    settings.save_configuration(**_ARGS)
    assert len(resets) == 1

    settings.save_configuration(**{**_ARGS, "temperature": 0.7})
    assert len(resets) == 2


def test_save_configuration_ignores_orchestration_only_changes(monkeypatch) -> None:
    _isolate_config(monkeypatch)
    resets: list[int] = []
    monkeypatch.setattr(settings, "reset_bootstrap", lambda: resets.append(1))

    settings.save_configuration(**_ARGS)
    settings.save_configuration(**{**_ARGS, "parallelism": 6, "max_iterations": 4})

    assert len(resets) == 1


def test_save_configuration_resets_on_new_api_key(monkeypatch) -> None:
    _isolate_config(monkeypatch)
    resets: list[int] = []
    monkeypatch.setattr(settings, "reset_bootstrap", lambda: resets.append(1))

    settings.save_configuration(**_ARGS)
    settings.save_configuration(**{**_ARGS, "api_key_value": "sk-new"})

    assert len(resets) == 2


def test_a_new_model_drops_the_previous_models_usual_key_variable(monkeypatch) -> None:
    store = _isolate_config(monkeypatch)
    monkeypatch.setattr(settings, "reset_bootstrap", lambda: None)
    settings.save_configuration(**_ARGS)
    assert store[("api", "api_key_env")] == "DEEPSEEK_API_KEY"

    settings.save_configuration(**{**_ARGS, "model": "openrouter/minimax/minimax-m2.5"})

    assert store[("api", "api_key_env")] == ""


def test_save_says_whether_the_key_is_in_place(monkeypatch) -> None:
    _isolate_config(monkeypatch)
    monkeypatch.setattr(settings, "reset_bootstrap", lambda: None)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    missing = settings.save_configuration(**_ARGS)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "your_provider_api_key_here")
    placeholder = settings.save_configuration(**_ARGS)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    found = settings.save_configuration(**_ARGS)

    assert missing.endswith("no API key yet. Paste one above or set DEEPSEEK_API_KEY.")
    assert placeholder.endswith("no API key yet. Paste one above or set DEEPSEEK_API_KEY.")
    assert found.endswith("the API key is in DEEPSEEK_API_KEY.")


def test_gradio_save_action_clears_key_and_syncs_env(monkeypatch) -> None:
    from types import SimpleNamespace

    from shandu.ui.gradio import layout as gradio_layout

    monkeypatch.setattr(gradio_layout, "save_configuration", lambda **kwargs: "Saved.")
    defaults = SimpleNamespace(model="openai/gpt-4o", api_key_env="", max_tokens=32768)
    monkeypatch.setattr(gradio_layout, "load_defaults", lambda: defaults)
    msg, masthead, env_update, key_value, synced_model, synced_tokens = gradio_layout._save_action(
        "openai/gpt-4o", "DEEPSEEK_API_KEY", "sk-secret", 0.2, 0, 2, 3, "auto", "adaptive", 8, 6
    )
    assert msg == "Saved."
    assert "openai/gpt-4o" in masthead
    assert env_update["value"] == ""
    assert env_update["placeholder"] == "OPENAI_API_KEY"
    assert key_value == ""
    assert synced_model == "openai/gpt-4o"
    assert synced_tokens == 32768


def test_switching_provider_without_new_key_clears_previous_saved_key(monkeypatch) -> None:
    store = _isolate_config(monkeypatch)
    monkeypatch.setattr(settings, "reset_bootstrap", lambda: None)
    settings.save_configuration(**{**_ARGS, "api_key_value": "sk-deepseek-secret"})
    assert store[("api", "api_key")] == "sk-deepseek-secret"

    settings.save_configuration(
        **{**_ARGS, "model": "openai/gpt-5", "api_key_env": "", "api_key_value": ""}
    )
    assert store[("api", "api_key")] == ""
    assert settings._clamped_int(float("inf"), 10, 1, 20) == 10

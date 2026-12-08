from __future__ import annotations

import copy
import json
import logging
import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Literal, get_args

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))

logger = logging.getLogger(__name__)


_PROVIDER_MANAGED_KEY_PROVIDERS = frozenset(
    {"bedrock", "vertex_ai", "sagemaker", "ollama"}
)
_PLACEHOLDER_API_KEYS = frozenset({"xxx", "changeme", "placeholder", "example"})
_PLACEHOLDER_API_KEY_MARKERS = ("your_", "your-", "changeme", "placeholder")


def _is_placeholder_api_key(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in _PLACEHOLDER_API_KEYS:
        return True
    return any(marker in lowered for marker in _PLACEHOLDER_API_KEY_MARKERS)


def _provider_for_bare_model(model: str) -> str:
    if not model:
        return ""
    try:
        from litellm import get_llm_provider

        return str(get_llm_provider(model)[1] or "")
    except Exception:
        return ""


def infer_api_key_env_name(model: str) -> str:
    text = (model or "").strip()
    if "/" in text:
        provider = text.split("/", 1)[0].strip()
    else:
        provider = _provider_for_bare_model(text)
    if provider.lower() in _PROVIDER_MANAGED_KEY_PROVIDERS:
        return ""
    if not provider:
        return "OPENAI_API_KEY"
    normalized = "".join(char if char.isalnum() else "_" for char in provider.upper())
    normalized = "_".join(part for part in normalized.split("_") if part)
    if not normalized:
        return "OPENAI_API_KEY"
    return f"{normalized}_API_KEY"


def api_key_env_to_keep(api_key_env: str, previous_model: str, model: str) -> str:
    # A variable that only named the previous model's usual key would carry
    # that key over to a new model's provider.
    if model != previous_model and api_key_env == infer_api_key_env_name(previous_model):
        return ""
    return api_key_env


DEFAULT_MODEL = "deepseek/deepseek-flash"
DEFAULT_STORAGE_DIR = "~/.shandu/storage"
# Research roles that can each run on their own model.
Role = Literal["planner", "researcher", "extractor", "synthesizer", "writer", "auditor"]
ROLES: tuple[Role, ...] = get_args(Role)
# Releases before 3.2 saved the whole config, so their config.json holds that
# release's defaults beside the user's choices. In a file of that shape these
# values load as unset. The last column marks values that load as unset in any
# file.
_LEGACY_DEFAULTS: tuple[tuple[str, str, Any, bool], ...] = (
    ("api", "model", "deepseek/deepseek-chat", False),
    ("api", "model", "deepseek/deepseek-v4-flash", True),
    ("api", "max_tokens", 8192, False),
    ("api", "max_tokens", 16384, False),
    ("runtime", "storage_dir", ".blackgeorge", False),
    ("orchestration", "max_results_per_query", 5, False),
    ("orchestration", "max_pages_per_task", 3, False),
    ("orchestration", "detail_level", "high", False),
)
# Every release that saved the whole config wrote these runtime keys. Neither
# `shandu configure` nor the GUI writes that section.
_WHOLE_CONFIG_RUNTIME_KEYS = frozenset(
    {"storage_dir", "structured_output_retries", "max_iterations", "max_tool_calls"}
)


def _is_legacy_default(section: str, key: str, value: Any, whole_config: bool) -> bool:
    return any(
        (legacy_section, legacy_key, legacy_value) == (section, key, value)
        and (whole_config or in_any_file)
        for legacy_section, legacy_key, legacy_value, in_any_file in _LEGACY_DEFAULTS
    )


DEFAULT_CONFIG: dict[str, dict[str, Any]] = {
    "api": {
        "model": DEFAULT_MODEL,
        "temperature": 0.2,
        # Reasoning tokens count against this cap, so it must hold a long
        # report plus the reasoning that precedes it.
        "max_tokens": 32768,
        "api_key_env": "",
        "api_key": "",
        # Optional per-role models: planner, researcher, extractor,
        # synthesizer, writer, auditor. A role without one uses "model".
        "models": {},
    },
    "runtime": {
        "storage_dir": DEFAULT_STORAGE_DIR,
        "structured_output_retries": 3,
        "max_iterations": 12,
        "max_tool_calls": 24,
        "num_retries": 2,
        "max_context_messages": 30,
    },
    "orchestration": {
        "max_iterations": 2,
        "parallelism": 3,
        "max_results_per_query": 8,
        "max_pages_per_task": 6,
        "detail_level": "auto",
        "depth_policy": "adaptive",
    },
    "search": {
        # "ddgs", or a search API: tavily, brave, exa, searxng.
        "backend": "ddgs",
        "region": "wt-wt",
        "safesearch": "moderate",
    },
    "scraper": {
        "timeout": 20,
        "max_concurrent": 5,
        "proxy": None,
    },
}


class Config:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._config: dict[str, dict[str, Any]] = copy.deepcopy(DEFAULT_CONFIG)
        self._overlay: dict[str, dict[str, Any]] = {}
        self._exported_api_keys: dict[str, str] = {}
        self._path = Path(os.path.expanduser("~/.shandu/config.json"))
        self._load_file()
        self._load_env()
        self._normalize_storage_dir()
        self.apply_provider_api_key()

    def _normalize_storage_dir(self) -> None:
        raw = str(self._config["runtime"].get("storage_dir") or DEFAULT_STORAGE_DIR)
        self._config["runtime"]["storage_dir"] = str(
            Path(raw).expanduser().resolve()
        )

    def _load_file(self) -> None:
        if not self._path.exists():
            return
        try:
            with self._path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, dict):
                logger.warning(
                    "Ignoring malformed config at %s; using defaults", self._path
                )
                return
            runtime = payload.get("runtime")
            whole_config = (
                isinstance(runtime, dict) and _WHOLE_CONFIG_RUNTIME_KEYS <= runtime.keys()
            )
            for section, values in payload.items():
                if not isinstance(values, dict):
                    continue
                defaults = DEFAULT_CONFIG.get(section, {})
                for key, value in values.items():
                    if key in defaults and defaults[key] == value:
                        continue
                    if _is_legacy_default(section, key, value, whole_config):
                        continue
                    self._overlay.setdefault(section, {})[key] = value
                    self._config.setdefault(section, {})[key] = value
        except Exception:
            logger.warning(
                "Ignoring malformed config at %s; using defaults", self._path, exc_info=True
            )
            return

    def _load_env(self) -> None:
        previous_model = str(self._config["api"].get("model") or "")
        previous_env = self.get_api_key_env_name()
        model = (os.getenv("SHANDU_MODEL") or os.getenv("OPENAI_MODEL_NAME") or "").strip()
        if model:
            self._config["api"]["model"] = model
            if not (os.getenv("SHANDU_API_KEY_ENV") or "").strip():
                saved_env = str(self._config["api"].get("api_key_env") or "").strip()
                self._config["api"]["api_key_env"] = api_key_env_to_keep(
                    saved_env, previous_model, model
                )

        for role in ROLES:
            role_model = (os.getenv(f"SHANDU_MODEL_{role.upper()}") or "").strip()
            if role_model:
                existing = self._config["api"].get("models")
                models = dict(existing) if isinstance(existing, dict) else {}
                models[role] = role_model
                self._config["api"]["models"] = models

        raw_temp = (os.getenv("SHANDU_TEMPERATURE") or "").strip()
        if raw_temp:
            try:
                parsed_temp = float(raw_temp)
                if math.isfinite(parsed_temp) and parsed_temp >= 0.0:
                    self._config["api"]["temperature"] = parsed_temp
            except ValueError:
                pass

        raw_tokens = (os.getenv("SHANDU_MAX_TOKENS") or "").strip()
        if raw_tokens:
            try:
                parsed_tokens = int(raw_tokens)
                if parsed_tokens > 0:
                    self._config["api"]["max_tokens"] = parsed_tokens
            except ValueError:
                pass

        api_key_env = (os.getenv("SHANDU_API_KEY_ENV") or "").strip()
        if api_key_env:
            self._config["api"]["api_key_env"] = api_key_env

        api_key = (os.getenv("SHANDU_API_KEY") or "").strip()
        if api_key:
            self._config["api"]["api_key"] = api_key
        elif self.get_api_key_env_name() != previous_env:
            # A saved key belongs to the configured provider; do not carry it
            # over when the environment selects a different provider.
            self._config["api"]["api_key"] = ""

        storage_dir = (os.getenv("SHANDU_STORAGE_DIR") or "").strip()
        if storage_dir:
            self._config["runtime"]["storage_dir"] = storage_dir

        search_backend = (os.getenv("SHANDU_SEARCH_BACKEND") or "").strip()
        if search_backend:
            self._config["search"]["backend"] = search_backend

        proxy = (os.getenv("SHANDU_PROXY") or "").strip()
        if proxy:
            self._config["scraper"]["proxy"] = proxy

    def get_api_key_env_name(self, model: str | None = None) -> str:
        with self._lock:
            configured = str(self.get("api", "api_key_env", "")).strip()
            configured_model = str(self.get("api", "model", "")).strip()
        selected_model = model.strip() if model is not None else configured_model
        if configured:
            kept = api_key_env_to_keep(configured, configured_model, selected_model)
            if kept:
                return kept
        return infer_api_key_env_name(selected_model)

    def apply_provider_api_key(self, model: str | None = None) -> None:
        with self._lock:
            default_env = self.get_api_key_env_name()
            env_name = self.get_api_key_env_name(model)
            configured_key = str(self.get("api", "api_key", "")).strip()
            has_usable_key = bool(configured_key and not _is_placeholder_api_key(configured_key))
            if model is None or env_name == default_env:
                for exported_env, exported_val in list(self._exported_api_keys.items()):
                    if exported_env != env_name or not has_usable_key:
                        if os.environ.get(exported_env) == exported_val:
                            os.environ.pop(exported_env, None)
                        del self._exported_api_keys[exported_env]
            if not env_name:
                return
            if model is not None and env_name != default_env:
                return
            if not configured_key:
                return
            if _is_placeholder_api_key(configured_key):
                logger.warning(
                    "Ignoring placeholder value for %s; set a real API key", env_name
                )
                return
            existing = os.getenv(env_name)
            if existing and self._exported_api_keys.get(env_name) != existing:
                return
            os.environ[env_name] = configured_key
            self._exported_api_keys[env_name] = configured_key

    def has_api_key(self, model: str | None = None) -> bool:
        with self._lock:
            env_name = self.get_api_key_env_name(model)
            if not env_name:
                return True
            env_value = (os.getenv(env_name) or "").strip()
            if env_value and not _is_placeholder_api_key(env_value):
                return True
            if model is None or env_name == self.get_api_key_env_name():
                configured_key = str(self.get("api", "api_key", "")).strip()
                if configured_key and not _is_placeholder_api_key(configured_key):
                    return True
            return False

    def get(self, section: str, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._config.get(section, {}).get(key, default)

    def set(self, section: str, key: str, value: Any) -> None:
        with self._lock:
            self._overlay.setdefault(section, {})[key] = value
            self._config.setdefault(section, {})[key] = value
            if section == "runtime" and key == "storage_dir":
                self._normalize_storage_dir()

    def save(self) -> None:
        with self._lock:
            payload: dict[str, dict[str, Any]] = {}
            for section, values in self._overlay.items():
                defaults = DEFAULT_CONFIG.get(section, {})
                kept = {
                    key: value
                    for key, value in values.items()
                    if key not in defaults or defaults[key] != value
                }
                if kept:
                    payload[section] = kept
            serialized = json.dumps(payload, indent=2)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                dir=self._path.parent, prefix=f".{self._path.name}.", suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    if hasattr(os, "fchmod"):
                        os.fchmod(handle.fileno(), 0o600)
                    else:
                        os.chmod(tmp_name, 0o600)
                    handle.write(serialized)
                os.replace(tmp_name, self._path)
                os.chmod(self._path, 0o600)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise


config = Config()

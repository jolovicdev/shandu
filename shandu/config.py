from __future__ import annotations

import copy
import json
import logging
import math
import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, get_args

from dotenv import find_dotenv, load_dotenv
from pydantic_ai.providers import infer_provider_class

from .contracts import DepthPolicy, ReportLength

load_dotenv(find_dotenv(usecwd=True))

logger = logging.getLogger(__name__)

# Research roles that can each run on their own model.
Role = Literal["planner", "researcher", "extractor", "synthesizer", "writer", "auditor"]
ROLES: tuple[Role, ...] = get_args(Role)

DEFAULT_CONFIG: dict[str, dict[str, Any]] = {
    "api": {
        "model": "deepseek:deepseek-flash",
        "temperature": 0.2,
        # Reasoning tokens count against this cap, so it must hold a long
        # report plus the reasoning that precedes it.
        "max_tokens": 32768,
        # The key for the default model's provider.
        "api_key": "",
        # Models for single roles; a role without one uses "model".
        "models": {},
    },
    "runtime": {
        "storage_dir": "~/.shandu/storage",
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
        "max_concurrent_per_domain": 2,
        # Seconds between two requests to one site.
        "domain_base_delay": 0.5,
        "max_attempts": 3,
        "proxy": None,
    },
}

# Releases before 3.2 saved their whole config, so a file of theirs holds that
# release's defaults beside the user's choices. In it, these load as unset.
_OLD_DEFAULTS: dict[tuple[str, str], tuple[Any, ...]] = {
    ("api", "model"): ("deepseek/deepseek-chat",),
    ("api", "max_tokens"): (8192, 16384),
    ("runtime", "storage_dir"): (".blackgeorge",),
    ("orchestration", "max_results_per_query"): (5,),
    ("orchestration", "max_pages_per_task"): (3,),
    ("orchestration", "detail_level"): ("high",),
}
# Each of those releases wrote these runtime settings, which no longer exist.
_OLD_RUNTIME_KEYS = frozenset({"structured_output_retries", "max_iterations", "max_tool_calls"})
# The default of an earlier release, which `shandu configure` saved.
_RETIRED_MODEL = "deepseek/deepseek-v4-flash"

# LiteLLM's names for providers that Pydantic AI names differently.
_PROVIDER_ALIASES = {
    "gemini": "google",
    "ollama_chat": "ollama",
    "vertex_ai": "google-cloud",
    "together_ai": "together",
    "fireworks_ai": "fireworks",
    "moonshot": "moonshotai",
}


def split_model(model: str) -> tuple[str, str]:
    """The provider and the model name in "provider:name".

    LiteLLM's "provider/name" is read too, since configs saved by Shandu 4 use it.
    """
    provider, separator, name = model.strip().partition(":")
    if "/" in provider and not provider.startswith("gateway/"):
        provider, separator, name = model.strip().partition("/")
    if not separator:
        return "", provider
    return _PROVIDER_ALIASES.get(provider, provider), name


def provider_names(provider: str) -> list[str]:
    """The provider's name, then the ones LiteLLM has for it."""
    return [provider, *(old for old, new in _PROVIDER_ALIASES.items() if new == provider)]


def has_known_provider(model: str) -> bool:
    try:
        infer_provider_class(split_model(model)[0])
    except ValueError:
        return False
    except ImportError:
        # The provider exists; running it says which package to install.
        pass
    return True


def _non_negative(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise ValueError("not a number from zero up")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise ValueError("not a positive number")
    return value


_CHOICES = {"detail_level": get_args(ReportLength), "depth_policy": get_args(DepthPolicy)}


def _file_value(section: str, key: str, value: Any) -> Any:
    """A value from the config file as its setting takes it, or ValueError."""
    default = DEFAULT_CONFIG.get(section, {}).get(key)
    if isinstance(default, int):
        return _positive_int(str(value))
    if isinstance(default, float):
        return _non_negative(str(value))
    if default is not None and not isinstance(value, type(default)):
        raise ValueError("wrong type")
    if key in _CHOICES and value not in _CHOICES[key]:
        raise ValueError("not one of the choices")
    if isinstance(value, dict) and not all(isinstance(item, str) for item in value.values()):
        raise ValueError("not model names")
    return value


_ENV_SETTINGS: tuple[tuple[str, str, str, Callable[[str], Any]], ...] = (
    ("SHANDU_MODEL", "api", "model", str),
    ("SHANDU_API_KEY", "api", "api_key", str),
    ("SHANDU_TEMPERATURE", "api", "temperature", _non_negative),
    ("SHANDU_MAX_TOKENS", "api", "max_tokens", _positive_int),
    ("SHANDU_STORAGE_DIR", "runtime", "storage_dir", str),
    ("SHANDU_SEARCH_BACKEND", "search", "backend", str),
    ("SHANDU_PROXY", "scraper", "proxy", str),
)


class Config:
    """Defaults, overlaid by ~/.shandu/config.json, overlaid by the environment.

    ``save`` writes only what the file held or ``set`` changed, so neither a
    default nor an environment variable gets frozen into the file.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._config = copy.deepcopy(DEFAULT_CONFIG)
        self._saved: dict[str, dict[str, Any]] = {}
        self.path = Path("~/.shandu/config.json").expanduser()
        # The provider SHANDU_API_KEY belongs to, and the key.
        self._env_key = ("", "")
        self._load_file()
        self._load_env()

    def _load_file(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            sections = {name: dict(values) for name, values in payload.items()}
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            logger.warning("Ignoring malformed config at %s: %s", self.path, exc)
            return
        whole_config = _OLD_RUNTIME_KEYS <= sections.get("runtime", {}).keys()
        for section, values in sections.items():
            for key, value in values.items():
                if (section, key, value) == ("api", "model", _RETIRED_MODEL):
                    continue
                if whole_config and (
                    value in _OLD_DEFAULTS.get((section, key), ())
                    or (section == "runtime" and key in _OLD_RUNTIME_KEYS)
                ):
                    continue
                try:
                    self.set(section, key, _file_value(section, key, value))
                except ValueError:
                    # The value stays out of the message: it may be a key.
                    logger.warning("Ignoring unusable %s.%s in %s", section, key, self.path)

    def _load_env(self) -> None:
        for variable, section, key, parse in _ENV_SETTINGS:
            text = os.getenv(variable, "").strip()
            if not text:
                continue
            try:
                self._config[section][key] = parse(text)
            except ValueError:
                logger.warning("Ignoring %s=%r", variable, text)
        # A saved key belongs to the saved model's provider.
        if env_key := os.getenv("SHANDU_API_KEY", "").strip():
            self._env_key = (self.provider, env_key)
        elif self.provider != self._saved_provider:
            self._config["api"]["api_key"] = ""
        role_models = {
            role: model
            for role in ROLES
            if (model := os.getenv(f"SHANDU_MODEL_{role.upper()}", "").strip())
        }
        self._config["api"]["models"] = {**self.get("api", "models"), **role_models}

    @property
    def provider(self) -> str:
        """The default model's provider."""
        return split_model(self.get("api", "model"))[0]

    @property
    def _saved_provider(self) -> str:
        """The provider the saved key belongs to, whatever overrides the model."""
        saved = self._saved.get("api", {}).get("model", DEFAULT_CONFIG["api"]["model"])
        return split_model(saved)[0]

    @property
    def storage_dir(self) -> Path:
        return Path(self.get("runtime", "storage_dir")).expanduser().resolve()

    def get(self, section: str, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._config.get(section, {}).get(key, default)

    def set(self, section: str, key: str, value: Any) -> None:
        with self._lock:
            self._saved.setdefault(section, {})[key] = value
            self._config.setdefault(section, {})[key] = value

    def set_model(self, model: str, api_key: str = "") -> None:
        """Change the default model and its key: the one given, or else the one
        already held for the model's provider. No provider gets another's key."""
        with self._lock:
            provider = split_model(model)[0]
            same = provider == self._saved_provider
            kept = self._saved.get("api", {}).get("api_key", "") if same else ""
            self.set("api", "model", model)
            self.set("api", "api_key", api_key or kept)
            if provider == self._env_key[0]:
                if api_key:
                    self._env_key = ("", "")
                else:
                    self._config["api"]["api_key"] = self._env_key[1]

    def save(self) -> None:
        with self._lock:
            payload: dict[str, dict[str, Any]] = {}
            for section, values in self._saved.items():
                defaults = DEFAULT_CONFIG.get(section, {})
                kept = {
                    key: value
                    for key, value in values.items()
                    if key not in defaults or defaults[key] != value
                }
                if kept:
                    payload[section] = kept
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # mkstemp makes the file readable by its owner alone, which the
            # API key in it needs; a rename keeps that mode.
            fd, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.name}.")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2)
                os.replace(temporary, self.path)
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise


config = Config()

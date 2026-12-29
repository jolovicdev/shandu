from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit

import pydantic_ai
from pydantic_ai import Agent, ModelResponse, RunUsage, UsageLimits, capture_run_messages
from pydantic_ai.exceptions import (
    AgentRunError,
    ModelAuthenticationError,
    ModelHTTPError,
    ModelNotFoundError,
    ModelQuotaExceededError,
    ModelRequestRejectedError,
    UserError,
)
from pydantic_ai.models import Model, infer_model
from pydantic_ai.providers import Provider, infer_provider, infer_provider_class

from ..config import ROLES, Role, config, provider_names, split_model
from ..services.run_store import UNPRICED
from .gather import close_all

# Shandu draws its own terminal output.
pydantic_ai.BANNER_ENABLED = False

DepsT = TypeVar("DepsT")
OutputT = TypeVar("OutputT")

# A provider that accepts a request and then stalls would hold the run for the
# HTTP client's ten-minute timeout on every retry, so each kind of call has a
# deadline after which its caller falls back.
CALL_SECONDS = 420
WRITER_SECONDS = 900
RESEARCHER_SECONDS = 1200

_TRANSPORT_RETRIES = 4
_OUTPUT_RETRIES = 3
_OLLAMA_URL = "http://localhost:11434"
# The OpenAI provider's APIs, which share its key and address.
_OPENAI_APIS = ("openai", "openai-chat", "openai-responses")
# The providers whose address can be changed, with the path that an address may
# end in and the provider's own client adds itself.
_CLIENT_PATHS = {
    **dict.fromkeys(_OPENAI_APIS, ""),
    "deepseek": "",
    "openrouter": "",
    "together": "",
    "fireworks": "",
    "moonshotai": "",
    "cerebras": "",
    "ollama": r"/v1",
    "anthropic": r"/v1(?:/messages)?",
    "groq": r"/openai/v1",
    "mistral": r"/v1",
}
_PLACEHOLDER_KEY = re.compile(r"your[_-]|changeme|placeholder|^(?:xxx|example)$", re.IGNORECASE)

RejectionKind = Literal["no_key", "key", "model", "credit", "address"]
_REJECTION_SUMMARIES: dict[RejectionKind, str] = {
    "no_key": "No API key yet",
    "key": "The model provider rejected the API key",
    "model": "The model provider does not know this model",
    "credit": "The model provider account is out of credit",
    "address": "The model provider's address cannot be changed",
}
# Some providers answer an unknown model or a bad key with a plain 400.
_UNKNOWN_MODEL = re.compile(
    r"not a valid model|invalid model|supported api model names|model\b[^.]{0,80}\bnot (?:exist|found)",
    re.IGNORECASE,
)
_BAD_KEY = re.compile(r"api[ _-]?key", re.IGNORECASE)


class ModelCallError(RuntimeError):
    """A model call failed; the caller can fall back and go on."""


class ProviderRejectedError(RuntimeError):
    """A model call failed in a way no retry fixes: a rejected API key, an
    unknown model, or an account out of credit. Every later call would fail
    the same way, so the run stops instead of finishing on fallbacks."""

    def __init__(self, kind: RejectionKind, detail: str) -> None:
        super().__init__(f"{_REJECTION_SUMMARIES[kind]}: {detail}")
        self.kind: RejectionKind = kind


def key_variables(model: str) -> tuple[str, ...]:
    """The environment variables the model's provider reads its key from; none
    when the provider needs no key or manages credentials itself."""
    provider = split_model(model)[0]
    # The class of a gateway model is its upstream's, whose key it does not use.
    if provider.startswith("gateway/"):
        return ()
    try:
        return infer_provider_class(provider).credential_env_vars
    except (ImportError, ValueError):
        return ()


def api_key(model: str) -> str | None:
    """The key for a model's provider: its environment variable first, then the
    saved key, which belongs to the default model's provider alone."""
    keys = [os.getenv(variable, "") for variable in key_variables(model)]
    if keys and split_model(model)[0] == split_model(config.get("api", "model"))[0]:
        keys.append(str(config.get("api", "api_key") or ""))
    return next((key for key in keys if key.strip() and not _PLACEHOLDER_KEY.search(key)), None)


def missing_key_variable(model: str) -> str | None:
    """The variable to set when the model's provider needs a key and has none."""
    variables = key_variables(model)
    return variables[0] if variables and api_key(model) is None else None


def base_url(provider: str) -> str | None:
    """The address set for a provider in PROVIDER_BASE_URL, or in the
    PROVIDER_API_BASE that Shandu 4 read; None for the provider's own.

    An address that cannot be used is refused: a prompt meant for a private
    server must not go to the public one.
    """
    names = provider_names("openai" if provider in _OPENAI_APIS else provider)
    prefixes = [re.sub(r"\W", "_", name).upper() for name in names]
    if provider not in _CLIENT_PATHS:
        for prefix in prefixes:
            if os.getenv(f"{prefix}_API_BASE", "").strip():
                raise ProviderRejectedError(
                    "address", f"unset {prefix}_API_BASE to use {provider}'s own"
                )
        return None
    variables = [f"{prefix}_{end}" for end in ("BASE_URL", "API_BASE") for prefix in prefixes]
    url = next((url for name in variables if (url := os.getenv(name, "").strip())), "")
    if provider == "ollama":
        url = url or _OLLAMA_URL
    if not url:
        return None
    url = re.sub(f"(?:{_CLIENT_PATHS[provider]})?$", "", url.rstrip("/"))
    # Ollama's client is OpenAI's, and expects the path that Ollama serves it on.
    return f"{url}/v1" if provider == "ollama" else url


def build_model(model: str) -> Model:
    provider_name, name = split_model(model)

    def provider(provider_name: str) -> Provider[Any]:
        options = {"api_key": api_key(model), "base_url": url}
        given = {option: value for option, value in options.items() if value}
        if not given:
            return infer_provider(provider_name)
        provider_class: Any = infer_provider_class(provider_name)
        return provider_class(**given)

    if variable := missing_key_variable(model):
        raise ProviderRejectedError("no_key", f"{variable} is not set")
    if not provider_name:
        raise ProviderRejectedError("model", f"write {name!r} as provider:model")
    url = base_url(provider_name)
    # OpenAI-compatible servers have the Chat Completions API; few have the
    # Responses API that "openai" stands for.
    if provider_name == "openai" and url and urlsplit(url).hostname != "api.openai.com":
        provider_name = "openai-chat"
    try:
        return infer_model(f"{provider_name}:{name}", provider)
    except (ImportError, UserError, ValueError) as exc:
        raise ProviderRejectedError("model", str(exc)) from exc
    except Exception as exc:
        # Cloud SDKs raise errors of their own when they find no credentials.
        raise ProviderRejectedError("no_key", str(exc)) from exc


def _provider_message(exc: ModelHTTPError) -> str:
    body: Any = exc.body
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    message = body.get("message") if isinstance(body, dict) else body
    return " ".join(str(message or exc).split())[:300]


def _rejection_kind(exc: Exception, message: str) -> RejectionKind | None:
    match exc:
        case ModelQuotaExceededError():
            return "credit"
        case ModelAuthenticationError():
            return "key"
        case ModelNotFoundError():
            return "model"
        case ModelRequestRejectedError() if _UNKNOWN_MODEL.search(message):
            return "model"
        case ModelRequestRejectedError() if _BAD_KEY.search(message):
            return "key"
    return None


@dataclass(frozen=True, slots=True)
class RuntimeSettings:
    model: str
    temperature: float
    max_tokens: int
    # Models for single roles; a role without one uses ``model``.
    role_models: dict[Role, str] = field(default_factory=dict)


class ModelRuntime:
    """Runs agents on the models configured for their roles."""

    def __init__(self, settings: RuntimeSettings) -> None:
        self.settings = settings
        self._models: dict[str, Model] = {}

    @classmethod
    def from_config(cls, writer_model: str | None = None) -> ModelRuntime:
        configured = config.get("api", "models") or {}
        role_models: dict[Role, str] = {
            role: configured[role].strip()
            for role in ROLES
            if isinstance(configured.get(role), str) and configured[role].strip()
        }
        if writer_model:
            role_models["writer"] = writer_model
        return cls(
            RuntimeSettings(
                model=str(config.get("api", "model")),
                temperature=float(config.get("api", "temperature")),
                max_tokens=int(config.get("api", "max_tokens")),
                role_models=role_models,
            )
        )

    def model_for(self, role: Role) -> Model:
        name = self.settings.role_models.get(role, self.settings.model)
        if name not in self._models:
            self._models[name] = build_model(name)
        return self._models[name]

    def check(self, roles: Iterable[Role]) -> None:
        """Raise ProviderRejectedError for a role whose model cannot be called,
        before the run spends anything on the others."""
        for role in roles:
            self.model_for(role)

    async def call(
        self,
        agent: Agent[DepsT, OutputT],
        prompt: str,
        *,
        role: Role,
        usage: RunUsage,
        deps: DepsT = None,  # type: ignore[assignment]
        seconds: float = CALL_SECONDS,
        request_limit: int | None = None,
    ) -> OutputT:
        """Run an agent and return its output, adding what it spent to ``usage``.

        Raises ProviderRejectedError when every later call would fail too, and
        ModelCallError for any other failure of the call.
        """
        # Runs share ``usage`` across parallel calls, and a request limit
        # counts everything in the object it is checked against.
        spent = RunUsage()
        try:
            with capture_run_messages() as messages:
                async with asyncio.timeout(seconds):
                    result = await agent.run(
                        prompt,
                        deps=deps,
                        model=self.model_for(role),
                        model_settings={
                            "temperature": self.settings.temperature,
                            "max_tokens": self.settings.max_tokens,
                            "max_retries": _TRANSPORT_RETRIES,
                        },
                        usage=spent,
                        usage_limits=UsageLimits(request_limit=request_limit),
                        retries={"output": _OUTPUT_RETRIES},
                    )
        except TimeoutError as exc:
            raise ModelCallError(f"timed out after {seconds:g} seconds") from exc
        except (AgentRunError, UserError) as exc:
            message = _provider_message(exc) if isinstance(exc, ModelHTTPError) else str(exc)
            if kind := _rejection_kind(exc, message):
                raise ProviderRejectedError(kind, message) from exc
            raise ModelCallError(message[:300]) from exc
        finally:
            # The sum of the costs does not show that a response came without one.
            unpriced = sum(
                isinstance(reply, ModelResponse) and reply.usage.cost is None for reply in messages
            )
            if unpriced:
                spent.details[UNPRICED] = unpriced
            usage.incr(spent)
        return result.output

    async def aclose(self) -> None:
        async def close(model: Model) -> None:
            # Leaving a model closes the HTTP client its provider opened.
            async with model:
                pass

        await close_all(partial(close, model) for model in self._models.values())

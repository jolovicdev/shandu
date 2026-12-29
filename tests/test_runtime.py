from __future__ import annotations

import asyncio
import os

import pytest
from aiohttp import web
from fakes import BRIEF, ScriptedRuntime
from pydantic_ai import Agent, RunUsage
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelHTTPError,
    ModelNotFoundError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelServerError,
    ModelTimeoutError,
)

from shandu.config import Config, config, split_model
from shandu.runtime.models import (
    ModelCallError,
    ModelRuntime,
    ProviderRejectedError,
    RuntimeSettings,
    api_key,
    build_model,
    key_variables,
    missing_key_variable,
)
from shandu.services.run_store import UNPRICED

_text = Agent(name="text")


def call(runtime, agent=_text, usage=None, **options):
    return asyncio.run(
        runtime.call(
            agent,
            "prompt",
            role="planner",
            usage=RunUsage() if usage is None else usage,
            **options,
        )
    )


def refused(category, status: int, message: str) -> ModelHTTPError:
    return ModelHTTPError.for_category(
        category, status_code=status, model_name="m", body={"error": {"message": message}}
    )


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (refused(ModelAuthenticationError, 401, "Incorrect API key provided"), "key"),
        (refused(ModelQuotaExceededError, 402, "Insufficient Balance"), "credit"),
        (refused(ModelNotFoundError, 404, "The model `gpt-9` does not exist"), "model"),
        (refused(ModelRequestRejectedError, 400, "foo/bar is not a valid model ID"), "model"),
        (refused(ModelRequestRejectedError, 400, "Model Not Exist"), "model"),
        (
            refused(ModelRequestRejectedError, 400, "The supported API model names are a, b"),
            "model",
        ),
        (refused(ModelRequestRejectedError, 400, "API key not valid."), "key"),
    ],
)
def test_a_refusal_no_retry_fixes_stops_the_caller(error, kind) -> None:
    with pytest.raises(ProviderRejectedError) as rejected:
        call(ScriptedRuntime(text=error))

    assert rejected.value.kind == kind
    assert str(rejected.value).endswith(f": {error.body['error']['message']}")


@pytest.mark.parametrize(
    "error",
    [
        refused(ModelRateLimitError, 429, "Rate limit reached for api key"),
        refused(ModelServerError, 500, "Authentication service unavailable"),
        refused(ModelRequestRejectedError, 400, "This model's context length is exceeded"),
        ModelHTTPError(503, "m", "overloaded"),
        ModelAPIError("m", "Connection error."),
        ModelTimeoutError("m", "Request timed out."),
    ],
    ids=lambda error: f"{type(error).__name__}: {error.message[-30:]}",
)
def test_any_other_failure_is_one_the_caller_can_fall_back_from(error) -> None:
    with pytest.raises(ModelCallError):
        call(ScriptedRuntime(text=error))


def test_a_call_past_its_deadline_is_a_failed_call() -> None:
    class Stalled(ScriptedRuntime):
        async def _respond(self, messages, info):
            await asyncio.sleep(60)

    with pytest.raises(ModelCallError, match="timed out after 0.01 seconds"):
        call(Stalled(), seconds=0.01)


def test_a_failed_call_still_counts_what_it_spent() -> None:
    agent = Agent(name="text", output_type=int)
    usage = RunUsage()

    with pytest.raises(ModelCallError):
        call(ScriptedRuntime(cost="0.01", text="not a number"), agent, usage)

    assert usage.requests == 4
    assert usage.total_tokens == 440
    assert float(usage.cost) == 0.04


class _SometimesPriced(ScriptedRuntime):
    """Every reply costs a cent but the first, which reports no price."""

    async def _respond(self, messages, info):
        response = await super()._respond(messages, info)
        if len(self.requests) == 1:
            response.usage.cost = None
        return response


@pytest.mark.parametrize(
    ("replies", "requests"), [(["not a number", {"response": 3}], 2), ("not a number", 4)]
)
def test_a_reply_without_a_price_is_counted_beside_priced_ones(replies, requests) -> None:
    agent = Agent(name="text", output_type=int)
    usage = RunUsage()

    try:
        call(_SometimesPriced(cost="0.01", text=replies), agent, usage)
    except ModelCallError:
        assert requests == 4

    assert usage.requests == requests
    assert float(usage.cost) == pytest.approx(0.01 * (requests - 1))
    assert usage.details[UNPRICED] == 1


def test_the_request_limit_counts_one_call_not_the_shared_usage() -> None:
    usage = RunUsage(requests=50)
    agent = Agent(name="text", output_type=int)

    assert call(ScriptedRuntime(text={"response": 3}), agent, usage, request_limit=1) == 3
    with pytest.raises(ModelCallError, match="request_limit"):
        call(ScriptedRuntime(text="not a number"), agent, usage, request_limit=1)
    assert usage.requests == 52


def test_calls_carry_the_generation_settings_and_transport_retries() -> None:
    seen = []

    class Recording(ScriptedRuntime):
        async def _respond(self, messages, info):
            seen.append(info.model_settings)
            return await super()._respond(messages, info)

    call(Recording(brief_writer=BRIEF, text="ok"))

    assert seen == [{"temperature": 0.2, "max_tokens": 1000, "max_retries": 4}]


@pytest.mark.parametrize(
    ("written", "read"),
    [
        ("openai:gpt-x", ("openai", "gpt-x")),
        ("openai/gpt-x", ("openai", "gpt-x")),
        ("openrouter:deepseek/chat:free", ("openrouter", "deepseek/chat:free")),
        ("openrouter/deepseek/chat:free", ("openrouter", "deepseek/chat:free")),
        ("ollama/llama3:8b", ("ollama", "llama3:8b")),
        ("gemini/flash", ("google", "flash")),
        ("ollama_chat/llama3", ("ollama", "llama3")),
        ("together_ai/meta/llama", ("together", "meta/llama")),
        ("gateway/openai:gpt-x", ("gateway/openai", "gpt-x")),
        ("gpt-x", ("", "gpt-x")),
    ],
)
def test_model_names_are_read_in_both_spellings(written, read) -> None:
    assert split_model(written) == read


@pytest.fixture
def keys(monkeypatch):
    """Sets the default model and saved key, with no provider key or address exported."""
    for variable in list(os.environ):
        if variable.endswith(("_BASE_URL", "_API_BASE")):
            monkeypatch.delenv(variable)
    for variable in (
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENROUTER_API_KEY",
        "OLLAMA_API_KEY",
        "PYDANTIC_AI_GATEWAY_API_KEY",
    ):
        monkeypatch.delenv(variable, raising=False)

    def configure(model="openai:gpt-x", saved="", **exported):
        monkeypatch.setitem(config._config["api"], "model", model)
        monkeypatch.setitem(config._config["api"], "api_key", saved)
        for variable, value in exported.items():
            monkeypatch.setenv(variable, value)

    return configure


def test_an_exported_key_wins_over_the_saved_one(keys) -> None:
    keys(saved="saved-key", OPENAI_API_KEY="exported-key")

    assert api_key("openai:gpt-y") == "exported-key"


def test_the_saved_key_serves_only_the_default_models_provider(keys) -> None:
    keys(saved="saved-key")

    assert api_key("openai/gpt-y") == "saved-key"
    assert api_key("deepseek:chat") is None


def test_a_placeholder_is_not_a_key(keys) -> None:
    keys(OPENAI_API_KEY="your_openai_key_here")

    assert missing_key_variable("openai:gpt-x") == "OPENAI_API_KEY"


@pytest.mark.parametrize(
    ("model", "kind", "message"),
    [
        ("openai:gpt-x", "no_key", "OPENAI_API_KEY is not set"),
        ("nobody:model", "model", "nobody"),
        ("gpt-x", "model", "provider:model"),
    ],
)
def test_a_model_that_cannot_be_built_is_a_rejection(keys, model, kind, message) -> None:
    keys()

    with pytest.raises(ProviderRejectedError, match=message) as rejected:
        build_model(model)

    assert rejected.value.kind == kind


def test_ollama_needs_no_key_and_defaults_to_the_local_server(keys) -> None:
    keys()

    assert build_model("ollama:llama3").base_url.startswith("http://localhost:11434/v1")


@pytest.mark.parametrize(
    ("model", "variable", "address", "used"),
    [
        ("openai/local", "OPENAI_API_BASE", "http://box:1/v1", "http://box:1/v1"),
        ("openai:local", "OPENAI_BASE_URL", "http://box:1/v1/", "http://box:1/v1"),
        ("openai-responses:m", "OPENAI_BASE_URL", "http://box:1/v1", "http://box:1/v1"),
        ("ollama/m", "OLLAMA_API_BASE", "http://box:1", "http://box:1/v1"),
        ("ollama:m", "OLLAMA_BASE_URL", "http://box:1/v1", "http://box:1/v1"),
        ("deepseek/m", "DEEPSEEK_API_BASE", "http://box:1/beta", "http://box:1/beta"),
        ("openrouter/a/m", "OPENROUTER_API_BASE", "http://box:1/api/v1", "http://box:1/api/v1"),
        ("moonshot/m", "MOONSHOT_API_BASE", "http://box:1/v1", "http://box:1/v1"),
        # These clients add the path themselves.
        ("anthropic/m", "ANTHROPIC_API_BASE", "http://box:1/v1/messages", "http://box:1"),
        ("anthropic:m", "ANTHROPIC_BASE_URL", "http://box:1", "http://box:1"),
        ("groq/m", "GROQ_API_BASE", "http://box:1/openai/v1", "http://box:1"),
        ("mistral/m", "MISTRAL_API_BASE", "http://box:1/v1", "http://box:1"),
    ],
)
def test_a_providers_address_can_be_set_in_both_spellings(
    keys, monkeypatch, model, variable, address, used
) -> None:
    keys(**{variable: address})
    for key in key_variables(model):
        monkeypatch.setenv(key, "sk-test")

    assert build_model(model).base_url.rstrip("/") == used


def test_an_address_that_cannot_be_used_is_refused_not_ignored(keys) -> None:
    keys(GEMINI_API_KEY="sk-test", GEMINI_API_BASE="http://box:1")

    with pytest.raises(ProviderRejectedError, match="GEMINI_API_BASE") as rejected:
        build_model("gemini/m")

    assert rejected.value.kind == "address"


@pytest.mark.parametrize(
    ("model", "address", "path"),
    [
        ("openai:m", "", "/v1/chat/completions"),
        ("openai-responses:m", "", "/v1/responses"),
        # OpenAI itself keeps the API that Pydantic AI picks for it.
        ("openai:m", "https://api.openai.com/v1", None),
    ],
)
def test_an_openai_compatible_server_is_called_over_chat_completions(
    keys, model, address, path
) -> None:
    asked = []

    async def handler(request: web.Request) -> web.Response:
        asked.append((request.path, request.headers["Authorization"]))
        return web.json_response({"error": {"message": "busy"}}, status=400)

    async def main() -> str:
        server = web.AppRunner(web.Application())
        server.app.router.add_route("*", "/{path:.*}", handler)
        await server.setup()
        site = web.TCPSite(server, "127.0.0.1", 0)
        await site.start()
        port = server.addresses[0][1]
        keys(OPENAI_API_KEY="sk-test", OPENAI_BASE_URL=address or f"http://127.0.0.1:{port}/v1")
        runtime = ModelRuntime(RuntimeSettings(model=model, temperature=0.2, max_tokens=10))
        try:
            if path:
                with pytest.raises(ModelCallError, match="busy"):
                    await runtime.call(_text, "hi", role="writer", usage=RunUsage())
            return type(runtime.model_for("writer")).__name__
        finally:
            await runtime.aclose()
            await server.cleanup()

    kind = asyncio.run(main())

    assert asked == ([(path, "Bearer sk-test")] if path else [])
    assert kind == ("OpenAIChatModel" if path == "/v1/chat/completions" else "OpenAIResponsesModel")


def test_a_gateway_model_uses_the_gateways_key(keys) -> None:
    keys(PYDANTIC_AI_GATEWAY_API_KEY="pylf_v1_us_0123456789")

    assert missing_key_variable("gateway/openai:gpt-x") is None
    assert "gateway" in build_model("gateway/openai:gpt-x").base_url


def test_each_role_gets_its_configured_model_and_the_writer_can_be_overridden(
    monkeypatch,
) -> None:
    monkeypatch.setitem(config._config["api"], "model", "ollama:base")
    monkeypatch.setitem(
        config._config["api"],
        "models",
        {"extractor": " ollama:cheap ", "writer": "ollama:pen", "auditor": " ", "planner": None,
         "unknown": "ollama:x"},
    )

    runtime = ModelRuntime.from_config(writer_model="ollama:override")

    assert runtime.settings.role_models == {
        "extractor": "ollama:cheap",
        "writer": "ollama:override",
    }
    assert runtime.model_for("planner").model_name == "base"
    assert runtime.model_for("extractor").model_name == "cheap"
    assert runtime.model_for("writer").model_name == "override"
    assert runtime.model_for("auditor") is runtime.model_for("planner")
    asyncio.run(runtime.aclose())


def test_a_role_model_can_be_set_from_the_environment(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SHANDU_MODEL_WRITER", "anthropic/claude")

    assert Config().get("api", "models") == {"writer": "anthropic/claude"}


def test_the_runtime_takes_its_settings_from_the_config(monkeypatch) -> None:
    for key, value in {"model": "a:b", "temperature": 0.5, "max_tokens": 77, "models": {}}.items():
        monkeypatch.setitem(config._config["api"], key, value)

    assert ModelRuntime.from_config().settings == RuntimeSettings("a:b", 0.5, 77)


def test_a_model_that_fails_to_close_leaves_none_of_the_others_open() -> None:
    closed = []

    class Closing:
        def __init__(self, name: str) -> None:
            self.name = name

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args) -> None:
            closed.append(self.name)
            if self.name != "last":
                raise OSError(self.name)

    runtime = ModelRuntime(RuntimeSettings(model="m", temperature=0.2, max_tokens=10))
    runtime._models = {name: Closing(name) for name in ("first", "second", "last")}

    with pytest.raises(OSError, match="first"):
        asyncio.run(runtime.aclose())

    assert closed == ["first", "second", "last"]

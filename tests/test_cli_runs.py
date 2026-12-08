from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from shandu.cli import ShanduEngine, cli
from shandu.config import config
from shandu.contracts import ResearchRequest, ResearchRunResult, RunEvent
from shandu.runtime.calls import ProviderRejectedError
from shandu.services.run_store import RunNotFoundError, RunSummary


@pytest.fixture(autouse=True)
def _isolated_storage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous = config.get("runtime", "storage_dir")
    config.set("runtime", "storage_dir", str(tmp_path / "storage"))
    try:
        yield
    finally:
        config.set("runtime", "storage_dir", previous)


def test_report_rewrites_with_writer_model_and_detail_level(monkeypatch, tmp_path) -> None:
    seen: dict[str, object] = {}

    async def rewrite_report(run_id, overrides=None, progress_callback=None):
        seen["rewrite"] = (run_id, overrides)
        return ResearchRunResult(
            run_id=run_id, request=ResearchRequest(query="q"), report_markdown="Rewritten body"
        )

    engine = SimpleNamespace(
        list_runs=lambda: [],
        load_run=lambda run_id: ResearchRunResult(
            run_id=run_id, request=ResearchRequest(query="q"), report_markdown="# Old"
        ),
        rewrite_report=rewrite_report,
        report_path=lambda run_id: tmp_path / "missing.md",
        close=lambda: None,
    )

    def from_config(cls, writer_model=None):
        seen["writer_model"] = writer_model
        return engine

    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(from_config))

    result = CliRunner(mix_stderr=False).invoke(
        cli,
        [
            "report",
            "r1",
            "--model",
            "openai/gpt-x",
            "--detail-level",
            "concise",
            "--no-audit",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen == {
        "writer_model": "openai/gpt-x",
        "rewrite": ("r1", {"detail_level": "concise", "audit": False}),
    }
    assert "Rewritten body" in result.stdout


def test_list_prints_stored_runs(monkeypatch) -> None:
    runs = [
        RunSummary(
            run_id="473677ec1d73484f919f35932bbdeddd",
            query="How much memory do KV cache compression methods save at 128k context?",
            status="completed",
            created_at="2026-09-29T10:00:00+00:00",
            citation_count=12,
            usd_spent=0.33,
            report_path=None,
        )
    ]
    engine = SimpleNamespace(list_runs=lambda: runs, close=lambda: None)
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(cli, ["list"])

    assert result.exit_code == 0, result.output
    assert "473677ec " in result.stdout
    assert "completed" in result.stdout
    assert "How much memory do KV cache" in result.stdout


def _stored_run(run_id: str, status: str = "completed") -> RunSummary:
    return RunSummary(
        run_id=run_id,
        query="q",
        status=status,
        created_at="2026-09-29T10:00:00+00:00",
        citation_count=1,
        usd_spent=None,
        report_path=None,
    )


def test_show_finds_a_run_by_the_start_of_its_id(monkeypatch) -> None:
    loaded: list[str] = []

    def load_run(run_id):
        loaded.append(run_id)
        return ResearchRunResult(run_id=run_id, request=ResearchRequest(query="q"), report_markdown="# R")

    runs = [_stored_run("473677ec1d73484f919f35932bbdeddd"), _stored_run("9b2c0d1e5f6a4b7c8d9e0f1a2b3c4d5e")]
    engine = SimpleNamespace(list_runs=lambda: runs, load_run=load_run, close=lambda: None)
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(cli, ["show", "473677ec"])

    assert result.exit_code == 0, result.output
    assert loaded == ["473677ec1d73484f919f35932bbdeddd"]


@pytest.mark.parametrize(
    "status,resume_hint",
    [("cancelled", True), ("failed", True), ("running", False), ("completed", False)],
)
def test_show_names_the_status_of_a_run_without_a_report(monkeypatch, status, resume_hint) -> None:
    run_id = "847436363ebb4bc6b549712011aa89cf"
    engine = SimpleNamespace(
        list_runs=lambda: [_stored_run(run_id, status)],
        load_run=lambda run_id: ResearchRunResult(
            run_id=run_id, request=ResearchRequest(query="q"), report_markdown=""
        ),
        close=lambda: None,
    )
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(cli, ["show", "84743636"])

    lines = [line.strip("│ ").split() for line in result.stdout.splitlines()]
    assert result.exit_code == 0, result.output
    assert ["status", status] in lines
    assert "This run has no report yet." in result.stdout
    assert "iterations" not in result.stdout
    assert ("Continue with: shandu resume 84743636" in result.stdout) is resume_hint


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_list_refuses_a_limit_below_one(monkeypatch, limit) -> None:
    engine = SimpleNamespace(list_runs=lambda: [_stored_run("473677ec" + "0" * 24)], close=lambda: None)
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(cli, ["list", "--limit", limit])

    assert result.exit_code == 2
    assert "Invalid value for '--limit'" in result.stderr


def test_a_run_id_prefix_shared_by_two_runs_asks_for_more(monkeypatch) -> None:
    runs = [_stored_run("473677ec1d73484f919f35932bbdeddd"), _stored_run("4736aaaa1d73484f919f35932bbdeddd")]
    engine = SimpleNamespace(list_runs=lambda: runs, close=lambda: None)
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(cli, ["show", "4736"])

    assert result.exit_code != 0
    assert "matches 2 runs" in result.stderr


def _store_engine(monkeypatch, run_ids: list[str]) -> SimpleNamespace:
    loaded: list[str] = []

    def load_run(run_id):
        loaded.append(run_id)
        if run_id not in run_ids:
            raise RunNotFoundError(run_id)
        return ResearchRunResult(
            run_id=run_id, request=ResearchRequest(query="q"), report_markdown="# R"
        )

    engine = SimpleNamespace(
        list_runs=lambda: [_stored_run(run_id) for run_id in run_ids],
        load_run=load_run,
        inspect_run=lambda run_id: {"exists": run_id in run_ids, "run_id": run_id},
        close=lambda: None,
        loaded=loaded,
    )
    monkeypatch.setattr(
        ShanduEngine, "from_config", classmethod(lambda cls, writer_model=None: engine)
    )
    return engine


@pytest.mark.parametrize("command", ["show", "inspect", "resume", "report"])
@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_run_id_is_refused_instead_of_matching_every_run(
    monkeypatch, command, blank
) -> None:
    engine = _store_engine(monkeypatch, ["473677ec1d73484f919f35932bbdeddd"])

    result = CliRunner(mix_stderr=False).invoke(cli, [command, blank])

    assert result.exit_code == 2
    assert "Give a run id" in result.stderr
    assert engine.loaded == []


@pytest.mark.parametrize(
    "run_ids,message",
    [
        (
            ["4023c8fb" + "0" * 24, "4e4d5d31" + "0" * 24, "443b0221" + "0" * 24],
            "Run id 4 matches 3 runs: 4023c8fb, 4e4d5d31, 443b0221. Type more characters.",
        ),
        (
            [f"4{index}a" + "0" * 29 for index in range(7)],
            "Run id 4 matches 7 runs: 40a00000, 41a00000, 42a00000, 43a00000, 44a00000"
            " and 2 more. Type more characters.",
        ),
    ],
)
def test_an_ambiguous_run_id_names_up_to_five_candidates(monkeypatch, run_ids, message) -> None:
    _store_engine(monkeypatch, run_ids)

    result = CliRunner(mix_stderr=False).invoke(cli, ["show", "4"])

    assert result.exit_code == 1
    assert message in result.stderr


@pytest.mark.parametrize("command", ["show", "inspect", "resume", "report"])
def test_an_unknown_run_id_exits_1_and_points_to_list(monkeypatch, command) -> None:
    _store_engine(monkeypatch, ["473677ec1d73484f919f35932bbdeddd"])

    result = CliRunner(mix_stderr=False).invoke(cli, [command, "zzzz"])

    assert result.exit_code == 1
    assert "No run starts with zzzz. See `shandu list`." in result.stderr


def test_legacy_storage_in_cwd_prints_notice(monkeypatch, tmp_path) -> None:
    (tmp_path / ".blackgeorge").mkdir()
    engine = SimpleNamespace(list_runs=lambda: [], close=lambda: None)
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(cli, ["list"])

    assert result.exit_code == 0, result.output
    assert "legacy storage" in result.stderr


def test_run_clarify_sends_answered_questions_with_request(monkeypatch) -> None:
    seen: dict[str, object] = {}

    async def clarifying_questions(query):
        return ["Which region?", "Which year?"]

    async def run(request, progress_callback=None):
        seen["clarifications"] = request.clarifications
        return ResearchRunResult(run_id="r1", request=request, report_markdown="Body")

    engine = SimpleNamespace(
        clarifying_questions=clarifying_questions,
        run=run,
        report_path=lambda run_id: Path("missing.md"),
        close=lambda: None,
    )
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(
        cli, ["run", "q", "--clarify"], input="EU\n\n"
    )

    assert result.exit_code == 0, result.output
    assert seen["clarifications"] == ["Which region? EU"]


def _stub_run_engine(monkeypatch) -> dict[str, object]:
    seen: dict[str, object] = {"engines": 0}

    async def run(request, progress_callback=None):
        seen["request"] = request
        return ResearchRunResult(run_id="r1", request=request, report_markdown="Body")

    engine = SimpleNamespace(
        run=run, report_path=lambda run_id: Path("missing.md"), close=lambda: None
    )

    def from_config(cls):
        seen["engines"] += 1
        return engine

    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(from_config))
    return seen


def test_run_joins_unquoted_words_into_one_question(monkeypatch) -> None:
    seen = _stub_run_engine(monkeypatch)

    result = CliRunner(mix_stderr=False).invoke(cli, ["run", "What", "caused", "the", "outage?"])

    assert result.exit_code == 0, result.output
    assert seen["request"].query == "What caused the outage?"


@pytest.mark.parametrize("args", [["run"], ["run", ""], ["run", "  ", " "]])
def test_run_without_a_question_is_a_usage_error_that_starts_nothing(monkeypatch, args) -> None:
    seen = _stub_run_engine(monkeypatch)

    result = CliRunner(mix_stderr=False).invoke(cli, args)

    assert result.exit_code == 2
    assert 'Give a question to research, like: shandu run "' in result.stderr
    assert seen["engines"] == 0


@pytest.mark.parametrize(
    "flag,value,message",
    [
        ("--max-iterations", "9", "Invalid value for '--max-iterations': 9 is not in the range 1<=x<=8."),
        ("--parallelism", "0", "Invalid value for '--parallelism': 0 is not in the range 1<=x<=8."),
        ("--max-pages-per-task", "11", "Invalid value for '--max-pages-per-task'"),
        ("--max-results-per-query", "21", "Invalid value for '--max-results-per-query'"),
        ("--max-cost", "0", "Invalid value for '--max-cost'"),
        ("--max-cost", "inf", "Invalid value for '--max-cost': give an amount in USD, like 0.50."),
        ("--max-cost", "nan", "Invalid value for '--max-cost': give an amount in USD, like 0.50."),
        ("--since", "31/01/2025", "Invalid value for '--since': Use YYYY-MM-DD, like 2025-01-31."),
    ],
)
def test_run_names_the_flag_when_a_value_is_out_of_range(monkeypatch, flag, value, message) -> None:
    seen = _stub_run_engine(monkeypatch)

    result = CliRunner(mix_stderr=False).invoke(cli, ["run", "q", flag, value])

    assert result.exit_code == 2
    assert message in result.stderr
    assert seen["engines"] == 0


@pytest.mark.parametrize(
    "flags,expected",
    [
        ([], "2 iterations · 3 subagents"),
        (["--max-iterations", "1", "--parallelism", "1"], "1 iteration · 1 subagent"),
    ],
)
def test_run_header_counts_iterations_and_subagents(monkeypatch, flags, expected) -> None:
    _stub_run_engine(monkeypatch)

    result = CliRunner(mix_stderr=False).invoke(cli, ["run", "q", *flags])

    assert expected in " ".join(result.stdout.split())


def test_run_passes_a_valid_cost_cap_and_start_day_to_the_request(monkeypatch) -> None:
    seen = _stub_run_engine(monkeypatch)

    result = CliRunner(mix_stderr=False).invoke(
        cli, ["run", "q", "--max-cost", "0.5", "--since", "2025-01-31", "--max-iterations", "8"]
    )

    assert result.exit_code == 0, result.output
    request = seen["request"]
    assert (request.max_cost_usd, request.since, request.max_iterations) == (0.5, date(2025, 1, 31), 8)


def test_run_sizes_the_report_to_its_evidence_unless_a_level_caps_it(monkeypatch) -> None:
    seen = _stub_run_engine(monkeypatch)
    # No saved setting, whatever the developer's own config holds.
    monkeypatch.setattr(config, "get", lambda section, key, default=None: default)

    plain = CliRunner(mix_stderr=False).invoke(cli, ["run", "q"])
    plain_request = seen["request"]
    capped = CliRunner(mix_stderr=False).invoke(cli, ["run", "q", "--detail-level", "concise"])

    assert plain.exit_code == 0 and capped.exit_code == 0, plain.output + capped.output
    assert plain_request.detail_level == "auto"
    assert "length fits the evidence" in plain.output
    assert seen["request"].detail_level == "concise"


def test_a_rejected_key_exits_1_with_the_fix_and_the_run_to_continue(monkeypatch) -> None:
    async def run(request, progress_callback=None):
        progress_callback(
            RunEvent(stage="bootstrap", message="Starting", metrics={"run_id": "e319d654aa"})
        )
        raise ProviderRejectedError("key", "Authentication Fails, Your api key: ****0000 is invalid")

    engine = SimpleNamespace(run=run, close=lambda: None)
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(cli, ["run", "q"])

    assert result.exit_code == 1
    assert "The model provider rejected the API key: Authentication Fails" in result.stderr
    assert "Set the key with `shandu configure`" in result.stderr
    assert "Continue with: shandu resume e319d654" in result.stderr
    assert "Traceback" not in result.output


def test_a_rejected_key_while_clarifying_exits_1_with_the_fix(monkeypatch) -> None:
    closed: list[bool] = []

    async def clarifying_questions(query):
        raise ProviderRejectedError("key", "Authentication Fails, Your api key: ****0000 is invalid")

    engine = SimpleNamespace(
        clarifying_questions=clarifying_questions, close=lambda: closed.append(True)
    )
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(cli, ["run", "q", "--clarify"])

    assert result.exit_code == 1
    assert "The model provider rejected the API key: Authentication Fails" in result.stderr
    assert "Set the key with `shandu configure`" in result.stderr
    assert closed == [True]


def test_configure_proposes_the_new_models_key_variable_and_keeps_a_custom_one(
    monkeypatch, tmp_path
) -> None:
    with monkeypatch.context() as patched:
        patched.setattr(config, "_path", tmp_path / "config.json")
        patched.setattr(config, "_config", {key: dict(value) for key, value in config._config.items()})
        patched.setattr(config, "_overlay", {})
        patched.setattr(config, "apply_provider_api_key", lambda model=None: None)
        patched.setattr("shandu.cli.reset_bootstrap", lambda: None)
        runner = CliRunner(mix_stderr=False)

        def configure_with(model: str) -> str:
            result = runner.invoke(cli, ["configure"], input=f"{model}\n" + "\n" * 6)
            assert result.exit_code == 0, result.output
            return str(config.get("api", "api_key_env"))

        config.set("api", "model", "deepseek/deepseek-flash")
        config.set("api", "api_key_env", "")
        assert configure_with("deepseek/deepseek-flash") == "DEEPSEEK_API_KEY"
        assert configure_with("openai/gpt-5") == "OPENAI_API_KEY"

        config.set("api", "api_key_env", "MY_KEY")
        assert configure_with("mistral/mistral-large-latest") == "MY_KEY"


def test_aisearch_joins_words_refuses_a_blank_question_and_stops_on_a_rejection(
    monkeypatch,
) -> None:
    asked: list[str] = []

    def ai_search_sync(query, max_results, max_pages, detail_level):
        asked.append(query)
        raise ProviderRejectedError("model", "LLM Provider NOT provided")

    engine = SimpleNamespace(ai_search_sync=ai_search_sync, close=lambda: None)
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))
    runner = CliRunner(mix_stderr=False)

    blank = runner.invoke(cli, ["aisearch", "  "])
    rejected = runner.invoke(cli, ["aisearch", "Which", "browsers", "support", "WebGPU?"])

    assert blank.exit_code == 2 and "Give a question to answer" in blank.stderr
    assert asked == ["Which browsers support WebGPU?"]
    assert rejected.exit_code == 1
    assert "does not know this model" in rejected.stderr
    assert "`shandu configure` or SHANDU_MODEL changes it" in rejected.stderr


def test_a_run_that_fails_says_why_and_how_to_continue(monkeypatch) -> None:
    async def run(request, progress_callback=None):
        progress_callback(RunEvent(stage="bootstrap", message="Initializing run", metrics={"run_id": "abc12345ffff"}))
        raise OSError("[Errno 101] Network\nis unreachable")

    engine = SimpleNamespace(run=run, report_path=lambda run_id: Path("missing.md"), close=lambda: None)
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(cli, ["run", "q"])

    assert result.exit_code == 1
    assert "Run failed: [Errno 101] Network is unreachable" in result.stderr
    assert "Continue with: shandu resume abc12345" in result.stderr
    assert "Traceback" not in result.stderr


def test_a_printed_report_comes_before_the_run_summary(monkeypatch) -> None:
    _stub_run_engine(monkeypatch)

    result = CliRunner(mix_stderr=False).invoke(cli, ["run", "q"])

    assert result.exit_code == 0, result.output
    assert result.stdout.index("Body") < result.stdout.index("RUN SUMMARY")


@pytest.mark.parametrize(
    "args",
    [["run", "q"], ["resume", "r1"], ["report", "r1"], ["run", "q", "--json-output"]],
)
def test_an_output_that_cannot_be_written_names_the_stored_report(
    monkeypatch, tmp_path, args
) -> None:
    stored = tmp_path / "runs" / "r1" / "report.md"
    stored.parent.mkdir(parents=True)
    stored.write_text("Body", encoding="utf-8")

    async def finish(*_args, progress_callback=None, **_kwargs):
        return ResearchRunResult(run_id="r1", request=ResearchRequest(query="q"), report_markdown="Body")

    engine = SimpleNamespace(
        run=finish,
        resume=finish,
        rewrite_report=finish,
        list_runs=lambda: [_stored_run("r1")],
        load_run=lambda run_id: ResearchRunResult(
            run_id=run_id, request=ResearchRequest(query="q"), report_markdown="Body"
        ),
        report_path=lambda run_id: stored,
        close=lambda: None,
    )
    monkeypatch.setattr(
        ShanduEngine, "from_config", classmethod(lambda cls, writer_model=None: engine)
    )
    # A regular file where the output's folder should be.
    blocker = tmp_path / "notes.txt"
    blocker.write_text("x", encoding="utf-8")

    result = CliRunner(mix_stderr=False).invoke(
        cli, [*args, "--output", str(blocker / "report.md")]
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert f"Could not write {blocker / 'report.md'}" in result.stderr
    assert f"The report is saved in {stored}" in result.stderr


def test_aisearch_says_when_its_output_cannot_be_written(monkeypatch, tmp_path) -> None:
    from shandu.contracts import AISearchResult

    engine = SimpleNamespace(
        ai_search_sync=lambda **_kwargs: AISearchResult(query="q", answer_markdown="Answer"),
        close=lambda: None,
    )
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))
    blocker = tmp_path / "notes.txt"
    blocker.write_text("x", encoding="utf-8")

    result = CliRunner(mix_stderr=False).invoke(
        cli, ["aisearch", "q", "--output", str(blocker / "answer.md")]
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert f"Could not write {blocker / 'answer.md'}" in result.stderr


def test_a_rejected_writer_key_names_its_variable_and_the_retry_keeps_the_flags(
    monkeypatch,
) -> None:
    monkeypatch.setitem(config._config["api"], "model", "deepseek/deepseek-flash")
    monkeypatch.setitem(config._config["api"], "api_key_env", "")

    async def rewrite_report(run_id, overrides=None, progress_callback=None):
        progress_callback(
            RunEvent(stage="bootstrap", message="Rewriting", metrics={"run_id": "c6e2ada6ffff"})
        )
        raise ProviderRejectedError("key", "OpenAIException - Incorrect API key provided")

    engine = SimpleNamespace(
        list_runs=lambda: [_stored_run("c6e2ada6ffff")],
        load_run=lambda run_id: ResearchRunResult(
            run_id=run_id, request=ResearchRequest(query="q"), report_markdown="# Old"
        ),
        rewrite_report=rewrite_report,
        close=lambda: None,
    )
    monkeypatch.setattr(
        ShanduEngine, "from_config", classmethod(lambda cls, writer_model=None: engine)
    )

    result = CliRunner(mix_stderr=False).invoke(
        cli, ["report", "c6e2", "--model", "openai/gpt-x", "--detail-level", "concise"]
    )

    assert result.exit_code == 1
    assert "Set the key for openai/gpt-x in OPENAI_API_KEY" in result.stderr
    assert (
        "Continue with: shandu report c6e2ada6 --model openai/gpt-x --detail-level concise"
        in result.stderr
    )


def test_an_unknown_writer_model_is_named_in_the_fix(monkeypatch) -> None:
    # `shandu info` shows the configured model, not the --model just typed.
    async def rewrite_report(run_id, overrides=None, progress_callback=None):
        progress_callback(
            RunEvent(stage="bootstrap", message="Rewriting", metrics={"run_id": "c6e2ada6ffff"})
        )
        raise ProviderRejectedError("model", "LLM Provider NOT provided")

    engine = SimpleNamespace(
        list_runs=lambda: [_stored_run("c6e2ada6ffff")],
        load_run=lambda run_id: ResearchRunResult(
            run_id=run_id, request=ResearchRequest(query="q"), report_markdown="# Old"
        ),
        rewrite_report=rewrite_report,
        close=lambda: None,
    )
    monkeypatch.setattr(
        ShanduEngine, "from_config", classmethod(lambda cls, writer_model=None: engine)
    )

    result = CliRunner(mix_stderr=False).invoke(cli, ["report", "c6e2", "--model", "typo/x"])

    assert result.exit_code == 1
    assert "Check the writer model typo/x given with --model" in result.stderr


def test_resume_counts_iterations_from_where_the_stored_run_stopped(monkeypatch) -> None:
    from rich.console import Console

    from shandu import cli as cli_module
    from shandu.contracts import IterationSynthesis

    snapshots = []
    new_snapshot = cli_module.ui.new_snapshot

    def recording_snapshot(*args, **kwargs):
        snapshots.append(new_snapshot(*args, **kwargs))
        return snapshots[-1]

    monkeypatch.setattr(cli_module.ui, "new_snapshot", recording_snapshot)
    request = ResearchRequest(query="q", max_iterations=3)
    cards: list[str] = []

    async def resume(run_id, progress_callback=None):
        progress_callback(
            RunEvent(stage="bootstrap", message="Resuming run at iteration 2", metrics={"run_id": run_id})
        )
        # The card while the next iteration's plan is written.
        card = Console(record=True, width=100, theme=cli_module.ui.theme)
        card.print(cli_module.ui.progress(snapshots[-1], card))
        cards.append(card.export_text())
        return ResearchRunResult(run_id=run_id, request=request, report_markdown="Body")

    engine = SimpleNamespace(
        list_runs=lambda: [_stored_run("473677ec1d73484f919f35932bbdeddd", status="failed")],
        load_run=lambda run_id: ResearchRunResult(
            run_id=run_id,
            request=request,
            report_markdown="",
            iteration_summaries=[IterationSynthesis(summary="first")],
        ),
        resume=resume,
        report_path=lambda run_id: Path("missing.md"),
        close=lambda: None,
    )
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(cli, ["resume", "473677ec"])

    assert result.exit_code == 0, result.output
    assert "ITERATION 2 OF 3" in cards[0]


def test_configure_ignores_placeholder_key_and_clamps_out_of_range_defaults(monkeypatch) -> None:
    from shandu import cli as cli_module

    monkeypatch.setattr(cli_module.config, "save", lambda: None)
    monkeypatch.setattr(cli_module, "reset_bootstrap", lambda: None)
    monkeypatch.setattr(cli_module.config, "apply_provider_api_key", lambda: None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "your_provider_api_key_here")

    orig_model = config.get("api", "model")
    orig_key = config.get("api", "api_key")
    orig_temp = config.get("api", "temperature")
    orig_tokens = config.get("api", "max_tokens")
    orig_iters = config.get("orchestration", "max_iterations")
    orig_par = config.get("orchestration", "parallelism")
    try:
        config.set("api", "model", "deepseek/deepseek-flash")
        config.set("api", "api_key", "")
        config.set("api", "temperature", 9.0)
        config.set("api", "max_tokens", 0)
        config.set("orchestration", "max_iterations", 99)
        config.set("orchestration", "parallelism", 99)

        # Accept every default with Enter.
        result = CliRunner(mix_stderr=False).invoke(cli, ["configure"], input="\n" * 7)

        assert result.exit_code == 0, result.output
        assert "already available" not in result.stdout
        assert config.get("api", "temperature") == 2.0
        assert config.get("api", "max_tokens") == 1
        assert config.get("orchestration", "max_iterations") == 8
        assert config.get("orchestration", "parallelism") == 8
    finally:
        config.set("api", "model", orig_model)
        config.set("api", "api_key", orig_key)
        config.set("api", "temperature", orig_temp)
        config.set("api", "max_tokens", orig_tokens)
        config.set("orchestration", "max_iterations", orig_iters)
        config.set("orchestration", "parallelism", orig_par)


def test_report_strips_blank_model_and_names_configured_writer_role_key(monkeypatch) -> None:
    seen: dict[str, object] = {}

    async def rewrite_report(run_id, overrides=None, progress_callback=None):
        del run_id, overrides, progress_callback
        raise ProviderRejectedError("key", "Invalid API key")

    engine = SimpleNamespace(
        list_runs=lambda: [_stored_run("c6e2ada6ffff")],
        load_run=lambda run_id: ResearchRunResult(
            run_id=run_id, request=ResearchRequest(query="q"), report_markdown="# Old"
        ),
        rewrite_report=rewrite_report,
        close=lambda: None,
    )

    def from_config(cls, writer_model=None):
        seen["writer_model"] = writer_model
        return engine

    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(from_config))
    orig_model = config.get("api", "model")
    orig_models = config.get("api", "models")
    try:
        config.set("api", "model", "deepseek/deepseek-flash")
        config.set("api", "models", {"writer": "anthropic/claude-sonnet-4"})

        result = CliRunner(mix_stderr=False).invoke(cli, ["report", "c6e2", "--model", "   "])

        assert result.exit_code == 1
        assert seen["writer_model"] is None
        assert "anthropic/claude-sonnet-4" in result.stdout
        assert "ANTHROPIC_API_KEY" in result.stderr
    finally:
        config.set("api", "model", orig_model)
        config.set("api", "models", orig_models)


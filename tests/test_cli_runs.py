"""run, resume, report, show, inspect, list, and aisearch."""

from __future__ import annotations

import asyncio
import signal
import threading
from datetime import date

import click
import pytest
from cli_fakes import isolate, only_run_id, script_engine, shandu, stored_run, words
from fakes import FakeScraper
from pydantic_ai.exceptions import (
    ModelAuthenticationError,
    ModelNotFoundError,
    ModelQuotaExceededError,
)

from shandu.config import config
from shandu.services.run_store import default_run_store

FIRST = "473677ec1d73484f919f35932bbdeddd"
BAD_KEY = ModelAuthenticationError("model", "Authentication Fails")
NO_MODEL = ModelNotFoundError("model", "no such model")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    return isolate(tmp_path, monkeypatch)


def _stored_request():
    return default_run_store().load(only_run_id()).request


def test_run_writes_a_report_and_names_where_it_is_saved(monkeypatch) -> None:
    script_engine(monkeypatch)

    result = shandu("run", "What", "caused", "the", "outage?")

    assert result.exit_code == 0, result.output
    run_id = only_run_id()
    assert _stored_request().query == "What caused the outage?"
    assert "The claim holds" in result.stdout
    assert "Report saved to" in result.stdout
    assert str(default_run_store().report_path(run_id)) in result.stdout
    assert result.stdout.index("The claim holds") < result.stdout.lower().rindex("summary")


@pytest.mark.parametrize("args", [["run"], ["run", ""], ["run", "  ", " "]])
def test_run_without_a_question_is_a_usage_error_that_starts_nothing(monkeypatch, args) -> None:
    fake = script_engine(monkeypatch)

    result = shandu(*args)

    assert result.exit_code == 2
    assert 'Give a question to research, like: shandu run "' in result.stderr
    assert fake.writer_models == []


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
    fake = script_engine(monkeypatch)

    result = shandu("run", "q", flag, value)

    assert result.exit_code == 2
    assert message in result.stderr
    assert fake.writer_models == []


def test_run_flags_reach_the_request(monkeypatch) -> None:
    script_engine(monkeypatch)

    result = shandu(
        "run", "q", "--max-cost", "0.5", "--since", "2025-01-31", "--depth-policy", "fixed",
        "--detail-level", "concise", "--include-domain", "example.org", "--no-audit",
        "--max-iterations", "1",
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    request = _stored_request()
    assert (request.max_cost_usd, request.since) == (0.5, date(2025, 1, 31))
    assert (request.depth_policy, request.detail_level) == ("fixed", "concise")
    assert (request.include_domains, request.audit, request.max_iterations) == (["example.org"], False, 1)
    assert "1 iteration" in result.stdout and "1 iterations" not in result.stdout


@pytest.mark.parametrize(
    "flags,expected",
    [
        ([], (4, 5, 3, 6, "high", "fixed")),
        (["--depth", "quick"], (1, 2, 3, 3, "high", "fixed")),
        (["--depth", "quick", "--parallelism", "7"], (1, 7, 3, 3, "high", "fixed")),
    ],
)
def test_a_flag_beats_a_depth_preset_which_beats_the_saved_setting(
    monkeypatch, flags, expected
) -> None:
    script_engine(monkeypatch)
    saved = {
        "max_iterations": 4,
        "parallelism": 5,
        "max_pages_per_task": 3,
        "detail_level": "high",
        "depth_policy": "fixed",
    }
    for key, value in saved.items():
        config.set("orchestration", key, value)

    result = shandu("run", "q", *flags)

    assert result.exit_code == 0, result.output
    request = _stored_request()
    assert (
        request.max_iterations,
        request.parallelism,
        request.max_pages_per_task,
        request.max_searches_per_task,
        request.detail_level,
        request.depth_policy,
    ) == expected


def test_run_sizes_the_report_to_its_evidence_by_default(monkeypatch) -> None:
    script_engine(monkeypatch)

    result = shandu("run", "q")

    assert _stored_request().detail_level == "auto"
    assert "length fits the evidence" in result.stdout


def test_run_clarify_sends_answered_questions_with_the_request(monkeypatch) -> None:
    script_engine(monkeypatch, clarifier={"questions": ["Which region?", "Which year?"]})

    result = shandu("run", "q", "--clarify", input="EU\n\n")

    assert result.exit_code == 0, result.output
    assert _stored_request().clarifications == ["Which region? EU"]


def test_leaving_the_clarifying_questions_cancels_before_any_run(monkeypatch) -> None:
    script_engine(monkeypatch, clarifier={"questions": ["Which region?"]})

    def ctrl_c(*args, **kwargs):
        raise click.Abort()

    monkeypatch.setattr("click.prompt", ctrl_c)

    result = shandu("run", "q", "--clarify")

    assert result.exit_code == 130
    assert "Run cancelled." in result.stdout
    assert "shandu resume" not in result.stdout
    assert default_run_store().list_runs() == []


def test_a_rejected_key_while_clarifying_exits_1_with_the_fix(monkeypatch) -> None:
    script_engine(monkeypatch, clarifier=BAD_KEY)

    result = shandu("run", "q", "--clarify")

    assert result.exit_code == 1
    assert "The model provider rejected the API key: Authentication Fails" in result.stderr
    assert "Set the key with `shandu configure` or in DEEPSEEK_API_KEY" in result.stderr


@pytest.mark.parametrize(
    "error,fix",
    [
        (BAD_KEY, "Set the key with `shandu configure` or in DEEPSEEK_API_KEY"),
        (NO_MODEL, "`shandu configure` or SHANDU_MODEL changes it"),
        (ModelQuotaExceededError("model", "no credit"), "Add credit with the model provider."),
    ],
)
def test_a_rejection_exits_1_with_the_fix_and_the_run_to_continue(monkeypatch, error, fix) -> None:
    script_engine(monkeypatch, planner=error)

    result = shandu("run", "q")

    assert result.exit_code == 1
    assert fix in result.stderr
    assert f"Continue with: shandu resume {only_run_id()[:8]}" in result.stderr
    assert "Traceback" not in result.output


def test_a_rejected_key_names_the_variable_of_every_providers_role(monkeypatch) -> None:
    config.set("api", "models", {"extractor": "openrouter:qwen/qwen3"})
    script_engine(monkeypatch, extractor=BAD_KEY)

    result = shandu("run", "q")

    assert result.exit_code == 1
    assert "DEEPSEEK_API_KEY and OPENROUTER_API_KEY" in result.stderr


def test_a_run_that_fails_says_why_and_resume_finishes_it(monkeypatch) -> None:
    fake = script_engine(monkeypatch)
    hits, fake.search.hits = fake.search.hits, []

    failed = shandu("run", "q")
    run_id = only_run_id()
    fake.search.hits = hits
    resumed = shandu("resume", run_id[:8])

    assert failed.exit_code == 1
    assert "Run failed: No search result or page could be gathered." in failed.stderr
    assert f"Continue with: shandu resume {run_id[:8]}" in failed.stderr
    assert "Traceback" not in failed.stderr
    assert resumed.exit_code == 0, resumed.output
    assert default_run_store().load(run_id).status["status"] == "completed"
    assert "The claim holds" in resumed.stdout


def test_verbose_keeps_the_traceback_of_a_failed_run(monkeypatch) -> None:
    fake = script_engine(monkeypatch)
    fake.search.hits = []

    result = shandu("run", "q", "--verbose")

    assert result.exit_code == 1
    assert type(result.exception).__name__ == "NoEvidenceError"


def test_verbose_adds_raw_metrics_to_the_events(monkeypatch) -> None:
    script_engine(monkeypatch)

    plain = shandu("run", "q")
    verbose = shandu("run", "q", "--verbose")

    assert "task_total=1" not in plain.stdout
    assert "task_total=1" in words(verbose.stdout)


class _Interrupted(FakeScraper):
    """Ctrl+C arrives while the first page is being read."""

    async def scrape_many(self, urls):
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        await asyncio.sleep(30)


def test_ctrl_c_saves_the_run_and_says_how_to_continue(monkeypatch) -> None:
    script_engine(monkeypatch, scraper=_Interrupted())

    result = shandu("run", "q")

    run_id = only_run_id()
    assert result.exit_code == 130, result.output
    assert f"Run cancelled. Progress is saved as run {run_id[:8]}." in result.stdout
    assert f"Continue with: shandu resume {run_id[:8]}" in result.stdout
    assert default_run_store().load(run_id).status["status"] == "cancelled"


def test_report_rewrites_with_a_writer_model_and_length(monkeypatch) -> None:
    fake = script_engine(monkeypatch)
    shandu("run", "q")
    fake.runtime.scripts["reporter"] = "# Rewritten\n\nShorter [1]."
    fake.runtime.calls.clear()

    result = shandu("report", only_run_id()[:8], "--model", "openai:gpt-x", "--detail-level", "concise", "--no-audit")

    assert result.exit_code == 0, result.output
    assert fake.writer_models[-1] == "openai:gpt-x"
    assert [name for name, _ in fake.runtime.calls] == ["reporter"]
    assert "Shorter" in result.stdout
    assert "concise detail" in result.stdout
    assert "Shorter" in default_run_store().load_result(only_run_id()).report_markdown


def test_a_rejected_writer_key_names_its_variable_and_the_retry_keeps_the_flags(monkeypatch) -> None:
    fake = script_engine(monkeypatch)
    shandu("run", "q")
    fake.runtime.scripts["reporter"] = BAD_KEY
    short = only_run_id()[:8]

    result = shandu("report", short, "--model", "openai:gpt-x", "--detail-level", "concise")

    assert result.exit_code == 1
    assert "DEEPSEEK_API_KEY and OPENAI_API_KEY" in result.stderr
    assert f"Continue with: shandu report {short} --model openai:gpt-x --detail-level concise" in result.stderr


def test_an_unknown_writer_model_is_named_in_the_fix(monkeypatch) -> None:
    fake = script_engine(monkeypatch)
    shandu("run", "q")
    fake.runtime.scripts["reporter"] = NO_MODEL

    result = shandu("report", only_run_id()[:8], "--model", "typo/x")

    assert "Check the writer model typo/x given with --model" in result.stderr


def test_a_blank_writer_model_means_the_configured_one(monkeypatch) -> None:
    config.set("api", "models", {"writer": "anthropic:claude"})
    fake = script_engine(monkeypatch)
    shandu("run", "q")

    result = shandu("report", only_run_id()[:8], "--model", "   ")

    assert result.exit_code == 0, result.output
    assert fake.writer_models[-1] is None
    assert "anthropic:claude" in result.stdout


@pytest.mark.parametrize("command", [["run", "q"], ["resume"], ["report"]])
def test_an_output_that_cannot_be_written_names_the_stored_report(
    monkeypatch, tmp_path, command
) -> None:
    script_engine(monkeypatch)
    if command[0] != "run":
        shandu("run", "q")
        command = [*command, only_run_id()[:8]]
    blocker = tmp_path / "notes.txt"
    blocker.write_text("x", encoding="utf-8")

    result = shandu(*command, "--output", str(blocker / "report.md"))

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert f"Could not write {blocker / 'report.md'}" in result.stderr
    newest = default_run_store().list_runs()[0]
    assert f"The report is saved in {newest.report_path}" in result.stderr


def test_run_output_saves_the_report_to_the_file(monkeypatch, tmp_path) -> None:
    script_engine(monkeypatch)

    result = shandu("run", "q", "--output", "out/report.md")

    assert result.exit_code == 0, result.output
    assert "The claim holds" in (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Output saved to out/report.md" in result.stdout


def test_show_prints_the_report_of_a_run_named_by_the_start_of_its_id() -> None:
    stored_run(FIRST, report="# Mine")
    stored_run("9b2c0d1e5f6a4b7c8d9e0f1a2b3c4d5e", report="# Other")

    result = shandu("show", "473677ec")

    assert result.exit_code == 0, result.output
    assert "Mine" in result.stdout and "Other" not in result.stdout


@pytest.mark.parametrize(
    "status,resumable",
    [("cancelled", True), ("failed", True), ("running", False), ("completed", False)],
)
def test_show_names_the_status_of_a_run_without_a_report(status, resumable) -> None:
    stored_run(FIRST, status, report="")

    result = shandu("show", "473677ec")

    assert result.exit_code == 0, result.output
    assert status in result.stdout
    assert "This run has no report yet." in result.stdout
    assert ("Continue with: shandu resume 473677ec" in result.stdout) is resumable


def test_inspect_shows_a_runs_status_and_stats(monkeypatch) -> None:
    script_engine(monkeypatch)
    shandu("run", "q")

    result = shandu("inspect", only_run_id()[:8])

    assert result.exit_code == 0, result.output
    assert only_run_id() in result.stdout
    assert "completed" in result.stdout
    assert "evidence" in result.stdout


def test_list_prints_stored_runs_up_to_the_limit() -> None:
    stored_run(FIRST)
    stored_run("9b2c0d1e5f6a4b7c8d9e0f1a2b3c4d5e")

    everything = shandu("list")
    newest = shandu("list", "--limit", "1")

    assert "473677ec" in everything.stdout and "9b2c0d1e" in everything.stdout
    assert "9b2c0d1e" in newest.stdout and "473677ec" not in newest.stdout


def test_list_says_when_nothing_is_stored() -> None:
    assert "No runs stored yet." in shandu("list").stdout


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_list_refuses_a_limit_below_one(limit) -> None:
    result = shandu("list", "--limit", limit)

    assert result.exit_code == 2
    assert "Invalid value for '--limit'" in result.stderr


RUN_ID_COMMANDS = ["show", "inspect", "resume", "report"]


@pytest.mark.parametrize("command", RUN_ID_COMMANDS)
@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_run_id_is_refused_instead_of_matching_every_run(command, blank) -> None:
    stored_run(FIRST)

    result = shandu(command, blank)

    assert result.exit_code == 2
    assert "Give a run id" in result.stderr


@pytest.mark.parametrize("command", RUN_ID_COMMANDS)
def test_an_unknown_run_id_exits_1_and_points_to_list(command) -> None:
    stored_run(FIRST)

    result = shandu(command, "zzzz")

    assert result.exit_code == 1
    assert "No run starts with zzzz. See `shandu list`." in result.stderr


@pytest.mark.parametrize("count,more", [(3, ""), (7, " and 2 more")])
def test_an_ambiguous_run_id_names_up_to_five_candidates(count, more) -> None:
    for index in range(count):
        stored_run(f"4{index}" + "0" * 30)

    result = shandu("show", "4")

    listed = result.stderr.split(f"Run id 4 matches {count} runs: ")[1]
    ids, _, hint = listed.partition(". ")
    assert result.exit_code == 1
    assert hint.strip() == "Type more characters."
    assert ids.endswith(more)
    assert len(ids.removesuffix(more).split(", ")) == min(count, 5)


def test_aisearch_answers_with_its_sources(monkeypatch) -> None:
    fake = script_engine(monkeypatch)

    result = shandu("aisearch", "Which", "browsers", "support", "WebGPU?")

    assert result.exit_code == 0, result.output
    assert fake.search.queries == ["Which browsers support WebGPU?"]
    assert "Yes [1]." in result.stdout
    assert "a.example.org" in result.stdout


def test_aisearch_refuses_a_blank_question() -> None:
    result = shandu("aisearch", "  ")

    assert result.exit_code == 2
    assert "Give a question to answer" in result.stderr


@pytest.mark.parametrize(
    "error,message",
    [
        (NO_MODEL, "does not know this model"),
        (BAD_KEY, "DEEPSEEK_API_KEY and ANTHROPIC_API_KEY"),
    ],
)
def test_aisearch_stops_on_a_rejection_with_the_fix(monkeypatch, error, message) -> None:
    config.set("api", "models", {"writer": "anthropic:claude"})
    script_engine(monkeypatch, quick_answer=error)

    result = shandu("aisearch", "q")

    assert result.exit_code == 1
    assert message in result.stderr


def test_aisearch_says_why_it_failed(monkeypatch) -> None:
    fake = script_engine(monkeypatch)

    async def unreachable(query, max_results):
        raise OSError("Network\nis unreachable")

    fake.search.search = unreachable
    result = shandu("aisearch", "q")

    assert result.exit_code == 1
    assert "Search failed: Network is unreachable" in result.stderr


def test_aisearch_output_saves_the_answer_or_says_why_not(monkeypatch, tmp_path) -> None:
    script_engine(monkeypatch)

    saved = shandu("aisearch", "q", "--output", "answer.md")
    refused = shandu("aisearch", "q", "--output", "answer.md/nested.md")

    assert saved.exit_code == 0, saved.output
    assert "Yes [1]." in (tmp_path / "answer.md").read_text(encoding="utf-8")
    assert refused.exit_code == 1
    assert "Could not write answer.md/nested.md" in refused.stderr

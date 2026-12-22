from __future__ import annotations

import pytest
from cli_fakes import isolate, shandu, stored_run

from shandu.services.run_store import default_run_store

FIRST = "473677ec1d73484f919f35932bbdeddd"
SECOND = "9b2c0d1e5f6a4b7c8d9e0f1a2b3c4d5e"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    home = isolate(tmp_path, monkeypatch)
    stored_run(FIRST)
    stored_run(SECOND)
    return home


def _stored() -> set[str]:
    return {run.run_id for run in default_run_store().list_runs()}


def test_delete_asks_first_and_removes_only_the_named_run() -> None:
    result = shandu("delete", "4736", input="y\n")

    assert result.exit_code == 0, result.output
    assert "Delete 1 run for good?" in result.stdout
    assert _stored() == {SECOND}


def test_declining_the_prompt_keeps_every_run() -> None:
    result = shandu("delete", "--all", input="n\n")

    assert result.exit_code == 0, result.output
    assert "Delete 2 runs for good?" in result.stdout
    assert "Nothing deleted." in result.stdout
    assert _stored() == {FIRST, SECOND}


def test_delete_all_removes_the_runs_and_nothing_else(home) -> None:
    saved = home / ".shandu" / "storage" / "config.json"
    saved.write_text("{}", encoding="utf-8")

    result = shandu("delete", "--all", "--force")

    assert result.exit_code == 0, result.output
    assert "for good?" not in result.stdout
    assert _stored() == set()
    assert saved.exists()


def test_a_run_named_twice_is_deleted_once() -> None:
    result = shandu("delete", "4736", FIRST, "--force")

    assert result.exit_code == 0, result.output
    assert "Deleted 1 run." in result.stdout
    assert _stored() == {SECOND}


def test_one_unknown_id_among_several_deletes_nothing() -> None:
    result = shandu("delete", "4736", "zzzz", "--force")

    assert result.exit_code == 1
    assert "No run starts with zzzz." in result.stderr
    assert _stored() == {FIRST, SECOND}


@pytest.mark.parametrize("args", [[], ["4736", "--all"], [""]])
def test_delete_needs_either_run_ids_or_all(args) -> None:
    result = shandu("delete", *args, "--force")

    assert result.exit_code == 2
    assert _stored() == {FIRST, SECOND}


def test_delete_all_with_no_runs_says_so() -> None:
    shandu("delete", "--all", "--force")

    result = shandu("delete", "--all")

    assert result.exit_code == 0, result.output
    assert "No runs stored yet." in result.stdout

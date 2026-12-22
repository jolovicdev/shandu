from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from shandu.agents.evidence import in_scope
from shandu.cli import cli
from shandu.contracts import ResearchRequest, ResearchRunResult
from shandu.engine import ShanduEngine


def test_domain_filters_ignore_ports_and_schemes() -> None:
    request = ResearchRequest(
        query="q",
        include_domains=["https://Docs.Example.com:443/guide", "b.org:8080"],
        exclude_domains=["www.Bad.org:80"],
    )

    assert request.include_domains == ["docs.example.com", "b.org"]
    assert request.exclude_domains == ["bad.org"]


@pytest.mark.parametrize(
    "url",
    [
        "https://bad.org./page",
        "https://www.bad.org./page",
        "https://bad.org\u3002/page",
        "https://пример.рф/page",
        "https://пример.рф\u3002/page",
        "https://news.ПРИМЕР.рф/page",
    ],
)
def test_domain_filters_hold_for_trailing_dot_and_unicode_hosts(url: str) -> None:
    excluded = ResearchRequest(query="q", exclude_domains=["bad.org.", "пример.рф"])
    included = ResearchRequest(query="q", include_domains=["bad.org", "*.пример.рф."])

    assert excluded.exclude_domains == ["bad.org", "xn--e1afmkfd.xn--p1ai"]
    assert included.include_domains == ["bad.org", "xn--e1afmkfd.xn--p1ai"]
    assert not in_scope(url, excluded)
    assert in_scope(url, included)


def test_domain_filters_split_typed_lists_and_drop_wildcards() -> None:
    request = ResearchRequest(
        query="q", include_domains=["*.nature.com", "who.int, cdc.gov; nih.gov  who.int"]
    )

    assert request.include_domains == ["nature.com", "who.int", "cdc.gov", "nih.gov"]


@pytest.mark.parametrize("junk", ["nature", "nature..com", "-bad.org", "who.int/news site"])
def test_domain_filters_refuse_what_is_not_a_site_name(junk: str) -> None:
    with pytest.raises(ValidationError, match="is not a site name"):
        ResearchRequest(query="q", exclude_domains=[junk])


def test_a_named_depth_fills_the_budgets_a_request_leaves_unset() -> None:
    request = ResearchRequest(query="q", depth="deep", max_iterations=1)

    assert (request.max_iterations, request.parallelism, request.max_pages_per_task) == (1, 4, 6)
    assert request.max_searches_per_task == 8


@pytest.mark.parametrize(
    "fields",
    [
        {"query": "  \n"},
        {"query": "q", "max_cost_usd": float("inf")},
        {"query": "q", "depth": ["quick"]},
    ],
    ids=["blank question", "endless budget", "listed depth"],
)
def test_a_request_refuses_what_no_run_can_use(fields: dict) -> None:
    with pytest.raises(ValidationError):
        ResearchRequest(**fields)


def test_depth_preset_sets_budgets_and_flags_override_it(monkeypatch) -> None:
    seen: dict[str, ResearchRequest] = {}

    async def run(request, progress_callback=None):
        seen["request"] = request
        return ResearchRunResult(run_id="r", request=request, report_markdown="Body")

    engine = SimpleNamespace(run=run, close=lambda: None, report_path=lambda run_id: Path("missing"))
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    result = CliRunner(mix_stderr=False).invoke(
        cli, ["run", "q", "--depth", "max", "--max-iterations", "2"]
    )

    assert result.exit_code == 0, result.output
    request = seen["request"]
    assert request.depth == "max"
    assert (request.max_iterations, request.parallelism, request.max_pages_per_task) == (2, 6, 8)
    assert request.max_searches_per_task == 10


def test_standard_depth_matches_the_default_budgets(monkeypatch) -> None:
    seen: list[ResearchRequest] = []

    async def run(request, progress_callback=None):
        seen.append(request)
        return ResearchRunResult(run_id="r", request=request, report_markdown="Body")

    engine = SimpleNamespace(run=run, close=lambda: None, report_path=lambda run_id: Path("missing"))
    monkeypatch.setattr(ShanduEngine, "from_config", classmethod(lambda cls: engine))

    for args in (["run", "q"], ["run", "q", "--depth", "standard"]):
        result = CliRunner(mix_stderr=False).invoke(cli, args)
        assert result.exit_code == 0, result.output

    fields = {
        "depth",
        "max_iterations",
        "parallelism",
        "max_pages_per_task",
        "max_results_per_query",
        "max_searches_per_task",
    }
    default, standard = (request.model_dump(include=fields) for request in seen)
    assert default == standard


@pytest.mark.parametrize(
    ("filters", "passes"),
    [
        ({"include_domains": ["a.org"], "exclude_domains": ["a.org"]}, False),
        ({"include_domains": ["blog.a.org"], "exclude_domains": ["a.org"]}, False),
        ({"include_domains": ["a.org"], "exclude_domains": ["blog.a.org"]}, True),
        ({"include_domains": ["a.org", "b.org"], "exclude_domains": ["a.org"]}, True),
        ({"exclude_domains": ["a.org"]}, True),
        ({"since": "2999-01-01"}, False),
        ({"since": "2020-01-01"}, True),
    ],
)
def test_filters_no_page_can_pass_are_known_before_a_run(filters, passes) -> None:
    assert (ResearchRequest(query="q", **filters).filters_nothing_passes() is None) == passes


def test_a_run_whose_filters_exclude_everything_is_refused() -> None:
    result = CliRunner(mix_stderr=False).invoke(
        cli, ["run", "q", "--include-domain", "a.org", "--exclude-domain", "a.org"]
    )

    assert result.exit_code == 2
    assert "also the sites to skip" in result.stderr

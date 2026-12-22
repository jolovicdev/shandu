from __future__ import annotations

import asyncio

from fakes import FakeScraper, FakeSearch, ScriptedRuntime, hit, page
from research_fakes import assignment, traces

from shandu.agents.pipeline import PipelineResearcher


def researcher(web, scraper=None, papers=None, runtime=None) -> PipelineResearcher:
    return PipelineResearcher(
        runtime or ScriptedRuntime(), web, papers or FakeSearch(), scraper or FakeScraper()
    )


def urls(*names: str) -> list[str]:
    return [f"https://example.com/{name}" for name in names]


def hits(*names: str, **fields):
    return [hit(url, **fields) for url in urls(*names)]


def blocked(*names: str):
    return [page(url, fetch_error="blocked_403") for url in urls(*names)]


def redirect(url: str, to: str, **fields):
    return page(to, requested_url=url, **fields)


def test_queries_take_turns_and_a_url_is_read_once(tmp_path) -> None:
    web = FakeSearch(
        first=[hit("https://example.com/a", query="first"), hit("https://example.com/b")],
        second=[
            hit("HTTPS://Example.com/b#section", query="second"),
            hit("https://example.com/c", query="second"),
        ],
    )
    scraper = FakeScraper()

    gathered = asyncio.run(
        researcher(web, scraper).gather(assignment(tmp_path, queries=("first", "second")))
    )

    assert [item.requested_url for item in gathered.evidence] == urls("a", "b", "c")
    assert [item.search_query for item in gathered.evidence] == ["first", "second", "second"]
    assert scraper.batches == [urls("a", "b", "c")]


def test_a_task_runs_no_more_queries_than_its_search_cap(tmp_path) -> None:
    web = FakeSearch()

    asyncio.run(
        researcher(web).gather(
            assignment(tmp_path, queries=("q1", "q2", "q3"), max_searches_per_task=2)
        )
    )

    assert web.queries == ["q1", "q2"]


def test_site_scoping_keeps_every_query_on_the_first_site_under_the_cap(tmp_path) -> None:
    web, papers = FakeSearch(), FakeSearch()
    job = assignment(
        tmp_path,
        queries=("q1", "q2"),
        scholarly=True,
        include_domains=["a.org", "b.org", "c.org"],
        max_searches_per_task=3,
    )

    asyncio.run(researcher(web, papers=papers).gather(job))

    assert web.queries == ["q1 site:a.org", "q2 site:a.org", "q1 site:b.org"]
    assert papers.queries == [
        f"{query} site:a.org site:b.org site:c.org" for query in ("q1", "q2")
    ]


def test_only_a_scholarly_task_searches_papers(tmp_path) -> None:
    papers = FakeSearch(hits("paper"))
    agent = researcher(FakeSearch(hits("web")), papers=papers)

    plain = asyncio.run(agent.gather(assignment(tmp_path)))
    assert papers.queries == []
    scholarly = asyncio.run(agent.gather(assignment(tmp_path, scholarly=True)))

    assert [item.requested_url for item in plain.evidence] == urls("web")
    assert [item.requested_url for item in scholarly.evidence] == urls("web", "paper")


def test_the_model_ranks_which_pages_are_read(tmp_path) -> None:
    runtime = ScriptedRuntime(selector={"ranked_ids": [3, 1, 99, 3]})
    web = FakeSearch(hits("a", "b", "c", "d", published_at="2026-01-01"))
    events = []

    gathered = asyncio.run(
        researcher(web, runtime=runtime).gather(
            assignment(tmp_path, events=events, max_pages_per_task=3)
        )
    )

    assert [item.requested_url for item in gathered.evidence] == urls("d", "b", "a")
    payload = runtime.payloads("selector")[0]
    assert payload["today"]
    assert payload["candidates"][0]["published_at"] == "2026-01-01"
    assert traces(events, "urls_ranked")


def test_a_failed_ranking_keeps_search_order(tmp_path) -> None:
    job = assignment(tmp_path, max_pages_per_task=2)
    runtime = ScriptedRuntime(selector="not a selection")
    web = FakeSearch(hits("a", "b", "c"))

    gathered = asyncio.run(researcher(web, runtime=runtime).gather(job))

    assert [item.requested_url for item in gathered.evidence] == urls("a", "b")
    assert job.log.fallback_reasons[0].startswith("ranking:")


def test_no_ranking_when_every_hit_will_be_read(tmp_path) -> None:
    runtime = ScriptedRuntime()

    asyncio.run(
        researcher(FakeSearch(hits("a", "b")), runtime=runtime).gather(assignment(tmp_path))
    )

    assert runtime.payloads("selector") == []


def test_unreadable_pages_are_replaced_by_the_next_hits(tmp_path) -> None:
    web = FakeSearch(hits("a", "b", "c", "d", "e"))
    scraper = FakeScraper(*blocked("a", "b"))

    gathered = asyncio.run(
        researcher(web, scraper).gather(assignment(tmp_path, max_pages_per_task=3))
    )

    assert scraper.batches == [urls("a", "b", "c"), urls("d", "e")]
    assert [item.requested_url for item in gathered.evidence] == urls("c", "d", "e", "a", "b")
    assert [item.fetch_error for item in gathered.evidence][3:] == ["blocked_403"] * 2


def test_replacing_stops_after_three_rounds(tmp_path) -> None:
    names = "abcdefghij"
    scraper = FakeScraper(*blocked(*names))

    gathered = asyncio.run(
        researcher(FakeSearch(hits(*names)), scraper).gather(
            assignment(tmp_path, max_pages_per_task=2, max_results_per_query=10)
        )
    )

    assert [len(batch) for batch in scraper.batches] == [2, 2, 2]
    assert len(gathered.evidence) == 6


def test_claimed_pages_are_never_read_again(tmp_path) -> None:
    claimed = set(urls("a", "b"))
    scraper = FakeScraper()

    asyncio.run(
        researcher(FakeSearch(hits("a", "b", "c")), scraper).gather(
            assignment(tmp_path, claimed=claimed)
        )
    )

    assert scraper.batches == [urls("c")]
    assert claimed == set(urls("a", "b", "c"))


def test_a_page_a_sibling_claims_during_ranking_is_skipped(tmp_path) -> None:
    claimed: set[str] = set()

    def sibling_claims(payload):
        claimed.update(urls("a"))
        return {"ranked_ids": [0, 1]}

    scraper = FakeScraper()
    runtime = ScriptedRuntime(selector=sibling_claims)

    asyncio.run(
        researcher(FakeSearch(hits("a", "b", "c")), scraper, runtime=runtime).gather(
            assignment(tmp_path, claimed=claimed, max_pages_per_task=1)
        )
    )

    assert scraper.batches == [urls("b")]


def test_parallel_tasks_share_the_pages_between_them(tmp_path) -> None:
    claimed: set[str] = set()
    scraper = FakeScraper()
    agent = researcher(FakeSearch(hits("a", "b")), scraper)

    async def both():
        return await asyncio.gather(
            agent.gather(assignment(tmp_path, claimed=claimed)),
            agent.gather(assignment(tmp_path, claimed=claimed)),
        )

    first, second = asyncio.run(both())

    assert scraper.batches == [urls("a", "b")]
    assert len(first.evidence) + len(second.evidence) == 2


def test_two_hits_that_redirect_to_one_page_give_one_record(tmp_path) -> None:
    scraper = FakeScraper(
        redirect("https://example.com/a", "https://example.com/final"),
        redirect("https://example.com/b", "https://example.com/final"),
    )

    gathered = asyncio.run(
        researcher(FakeSearch(hits("a", "b", "c")), scraper).gather(
            assignment(tmp_path, max_pages_per_task=2)
        )
    )

    assert [item.final_url for item in gathered.evidence] == urls("final", "c")


def test_a_redirect_to_a_claimed_page_is_replaced(tmp_path) -> None:
    scraper = FakeScraper(redirect("https://example.com/a", "https://example.com/read"))

    gathered = asyncio.run(
        researcher(FakeSearch(hits("a", "b")), scraper).gather(
            assignment(tmp_path, claimed=set(urls("read")), max_pages_per_task=1)
        )
    )

    assert [item.requested_url for item in gathered.evidence] == urls("b")


def test_a_redirect_off_the_allowed_sites_is_replaced(tmp_path) -> None:
    scraper = FakeScraper(redirect("https://example.com/a", "https://elsewhere.net/a"))

    gathered = asyncio.run(
        researcher(FakeSearch(hits("a", "b")), scraper).gather(
            assignment(tmp_path, include_domains=["example.com"], max_pages_per_task=1)
        )
    )

    assert [item.requested_url for item in gathered.evidence] == urls("b")


def test_hits_outside_the_domain_filters_are_never_fetched(tmp_path) -> None:
    web = FakeSearch(
        [
            hit("https://docs.example.org/a"),
            hit("https://other.com/b"),
            hit("https://blocked.example.org/c"),
        ]
    )
    scraper = FakeScraper()
    job = assignment(
        tmp_path, include_domains=["example.org"], exclude_domains=["blocked.example.org"]
    )

    asyncio.run(researcher(web, scraper).gather(job))

    assert scraper.batches == [["https://docs.example.org/a"]]


def test_since_drops_older_pages_and_keeps_undated_and_coarse_dates(tmp_path) -> None:
    web = FakeSearch(
        [hit("https://example.com/listed-old", published_at="2019-01-01")]
        + hits("old", "coarse", "month", "undated")
    )
    scraper = FakeScraper(
        page("https://example.com/old", published_at="2023-05-01T10:00:00Z"),
        page("https://example.com/coarse", published_at="2024"),
        page("https://example.com/month", published_at="2024-06"),
    )
    events = []

    gathered = asyncio.run(
        researcher(web, scraper).gather(
            assignment(tmp_path, events=events, since="2024-06-15")
        )
    )

    assert scraper.batches[0] == urls("old", "coarse", "month", "undated")
    assert [item.requested_url for item in gathered.evidence] == urls("coarse", "month", "undated")
    assert traces(events, "scrape_completed")[0].payload["dated_before_since"] == 1


def test_a_failed_search_is_reported_with_its_reason(tmp_path) -> None:
    web = FakeSearch()
    web.errors["query"] = "backend down"
    events = []

    gathered = asyncio.run(researcher(web).gather(assignment(tmp_path, events=events)))

    assert gathered.evidence == []
    failed = traces(events, "search_failed")[0]
    assert (failed.stage, failed.payload["reason"]) == ("error", "backend down")

from __future__ import annotations

import asyncio
import concurrent.futures
import gc
import threading
import time
from pathlib import Path

import pytest

import shandu
from shandu.runtime import async_runner
from shandu.runtime.async_runner import AsyncRunner, get_async_runner


def loop_errors_of(runner: AsyncRunner) -> list[dict]:
    errors: list[dict] = []

    async def install() -> None:
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: errors.append(context)
        )

    runner.run(install())
    return errors


def test_every_call_runs_on_the_same_loop() -> None:
    async def loop():
        return asyncio.get_running_loop()

    assert get_async_runner().run(loop()) is get_async_runner().run(loop())


def test_threads_that_ask_first_together_share_one_runner(monkeypatch) -> None:
    starting = threading.Barrier(4)
    original = AsyncRunner.__init__

    def slow_start(self) -> None:
        time.sleep(0.05)
        original(self)

    def ask(_: int) -> AsyncRunner:
        starting.wait(5)
        return get_async_runner()

    monkeypatch.setattr(AsyncRunner, "__init__", slow_start)
    async_runner._shared_runner.cache_clear()
    with concurrent.futures.ThreadPoolExecutor(4) as threads:
        assert len(set(threads.map(ask, range(4)))) == 1


def test_cancelling_a_submission_cancels_its_coroutine() -> None:
    runner = AsyncRunner()
    started, cleaned = threading.Event(), threading.Event()

    async def work() -> None:
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            cleaned.set()

    submission = runner.submit(work())
    assert started.wait(5)
    runner.cancel_and_wait(submission)

    assert cleaned.is_set()
    with pytest.raises(concurrent.futures.CancelledError):
        submission.result()


def test_what_cannot_be_scheduled_fails_its_submission() -> None:
    submission = AsyncRunner().submit("not a coroutine")

    with pytest.raises(TypeError):
        submission.result(timeout=5)
    assert submission.finished.wait(5)


def test_a_submission_cancelled_before_it_starts_is_finished_at_once() -> None:
    runner = AsyncRunner()
    blocking, gate = threading.Event(), threading.Event()
    ran = []

    async def block() -> None:
        blocking.set()
        gate.wait(5)

    async def never() -> None:
        ran.append(True)

    runner.submit(block())
    assert blocking.wait(5)
    queued = runner.submit(never())
    queued.cancel()
    gate.set()

    assert queued.finished.wait(5)
    assert ran == []


def test_cancelling_as_the_coroutine_finishes_raises_nothing_on_the_loop() -> None:
    runner = AsyncRunner()
    errors = loop_errors_of(runner)
    holder: list[concurrent.futures.Future] = []

    class CancelledOnInspect(asyncio.Task):
        def exception(self):
            # The caller's cancel lands as the finished task is being read.
            holder[0].cancel()
            return super().exception()

    gate = threading.Event()

    async def install() -> None:
        asyncio.get_running_loop().set_task_factory(
            lambda loop, coroutine, **options: CancelledOnInspect(coroutine, loop=loop)
        )

    async def work() -> str:
        while not gate.is_set():
            await asyncio.sleep(0.001)
        return "finished"

    runner.run(install())
    submission = runner.submit(work())
    holder.append(submission)
    gate.set()

    assert submission.finished.wait(5)
    assert submission.cancelled()
    assert errors == []


def test_a_failure_during_cancelled_cleanup_is_not_left_unretrieved() -> None:
    runner = AsyncRunner()
    errors = loop_errors_of(runner)
    started = threading.Event()

    async def fails_on_cancel() -> None:
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            raise RuntimeError("cleanup failed")

    submission = runner.submit(fails_on_cancel())
    assert started.wait(5)
    runner.cancel_and_wait(submission)
    runner.run(asyncio.sleep(0))
    gc.collect()

    assert errors == []


def test_run_from_its_own_loop_is_refused() -> None:
    runner = AsyncRunner()

    async def nested() -> None:
        with pytest.raises(RuntimeError, match="own event loop"):
            runner.run(asyncio.sleep(0))

    runner.run(nested())


def test_the_package_runs_coroutines_only_through_the_runner() -> None:
    sources = Path(shandu.__file__).parent.rglob("*.py")

    assert [path for path in sources if "asyncio.run(" in path.read_text("utf-8")] == []

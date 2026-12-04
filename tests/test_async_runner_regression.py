from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from shandu.runtime.async_runner import get_async_runner


def test_async_runner_reuses_single_event_loop() -> None:
    runner = get_async_runner()

    async def current_loop_id() -> int:
        return id(asyncio.get_running_loop())

    first = runner.run(current_loop_id())
    second = runner.run(current_loop_id())

    assert first == second


def test_async_runner_submit_returns_cancellable_future() -> None:
    import concurrent.futures

    runner = get_async_runner()
    started = threading.Event()

    async def work() -> str:
        started.set()
        await asyncio.sleep(3600)
        return "done"

    future = runner.submit(work())
    assert started.wait(timeout=5)
    assert future.cancel()
    with pytest.raises(concurrent.futures.CancelledError):
        future.result(timeout=5)

    async def probe() -> str:
        return "alive"

    assert runner.run(probe()) == "alive"


def test_package_has_no_asyncio_run_calls() -> None:
    package_root = Path("shandu")
    offenders: list[str] = []
    for path in package_root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "asyncio.run(" in text:
            offenders.append(str(path))

    assert offenders == []


def test_cancel_and_wait_returns_promptly_when_cancelled_before_start() -> None:
    import time

    runner = get_async_runner()
    gate = threading.Event()
    blocker_started = threading.Event()

    async def block_loop() -> None:
        blocker_started.set()
        gate.wait(timeout=2)

    async def never_runs() -> str:
        return "unreachable"

    blocker = runner.submit(block_loop())
    assert blocker_started.wait(timeout=2)
    queued = runner.submit(never_runs())
    queued.cancel()
    gate.set()
    started = time.monotonic()
    runner.cancel_and_wait(queued, timeout=2.0)
    elapsed = time.monotonic() - started
    blocker.result(timeout=2)
    assert elapsed < 0.5


def test_cancel_racing_the_tasks_completion_raises_nothing_on_the_loop() -> None:
    # Found by model checking AsyncRunner's cancel handshake: the caller can
    # cancel the future after _on_task_done has seen it pending, and
    # set_result then raised InvalidStateError inside the loop callback.
    import concurrent.futures

    from shandu.runtime.async_runner import AsyncRunner

    runner = AsyncRunner()
    holder: dict[str, concurrent.futures.Future] = {}
    callback_errors: list[dict] = []

    class _CancelOnInspect(asyncio.Task):
        def exception(self):  # type: ignore[override]
            # The caller's Ctrl-C lands between the done() check and set_result.
            holder["future"].cancel()
            return super().exception()

    gate: dict[str, asyncio.Event] = {}

    async def install() -> None:
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _loop, context: callback_errors.append(context))
        loop.set_task_factory(lambda lp, coro, **kw: _CancelOnInspect(coro, loop=lp, **kw))
        gate["go"] = asyncio.Event()

    async def work() -> str:
        await gate["go"].wait()
        return "finished"

    runner.run(install())
    future = runner.submit(work())
    holder["future"] = future
    loop = runner._loop
    assert loop is not None
    loop.call_soon_threadsafe(gate["go"].set)

    with pytest.raises(concurrent.futures.CancelledError):
        future.result(timeout=5)
    assert getattr(future, "_shandu_done").wait(timeout=5)
    runner.run(asyncio.sleep(0))

    assert callback_errors == []


def test_async_runner_handles_invalid_awaitable_and_cancelled_failure() -> None:
    import gc

    from shandu.runtime.async_runner import AsyncRunner

    runner = AsyncRunner()
    loop_errors: list[dict] = []

    async def install() -> None:
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: loop_errors.append(context)
        )

    runner.run(install())

    # A non-awaitable must fail the future promptly instead of hanging.
    bad = runner.submit("not-an-awaitable")
    with pytest.raises(TypeError):
        bad.result(timeout=2)
    assert getattr(bad, "_shandu_done").wait(timeout=2)

    # Cancelling a task that raises during cleanup must not log an unretrieved exception.
    started = threading.Event()

    async def raises_on_cancel() -> None:
        started.set()
        try:
            await asyncio.sleep(3600)
        finally:
            raise RuntimeError("cleanup boom")

    future = runner.submit(raises_on_cancel())
    assert started.wait(timeout=2)
    runner.cancel_and_wait(future, timeout=2)
    runner.run(asyncio.sleep(0))
    gc.collect()

    assert loop_errors == []


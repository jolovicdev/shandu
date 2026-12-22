from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine
from concurrent.futures import Future
from functools import cache
from typing import Any


class Submission(Future[Any]):
    """The result of a coroutine running on another thread's loop."""

    def __init__(self) -> None:
        super().__init__()
        # Set once the coroutine's own cleanup has run, which a cancelled
        # future does not wait for.
        self.finished = threading.Event()


class AsyncRunner:
    """An event loop on a background thread, for callers that are not async."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    def submit(self, coroutine: Coroutine[Any, Any, Any]) -> Submission:
        submission = Submission()

        def finish(task: asyncio.Task[Any]) -> None:
            if task.cancelled():
                submission.cancel()
            else:
                error = task.exception()
                if submission.set_running_or_notify_cancel():
                    if error is not None:
                        submission.set_exception(error)
                    else:
                        submission.set_result(task.result())
            submission.finished.set()

        def start() -> None:
            if submission.cancelled():
                coroutine.close()
                submission.finished.set()
                return
            try:
                task = self._loop.create_task(coroutine)
            except Exception as exc:
                # Nothing else would end the caller's wait.
                if submission.set_running_or_notify_cancel():
                    submission.set_exception(exc)
                submission.finished.set()
                return
            task.add_done_callback(finish)
            submission.add_done_callback(
                lambda done: done.cancelled() and self._loop.call_soon_threadsafe(task.cancel)
            )

        self._loop.call_soon_threadsafe(start)
        return submission

    @staticmethod
    def cancel_and_wait(submission: Submission, timeout: float = 5.0) -> None:
        """Cancel a coroutine and wait for its cleanup to run."""
        submission.cancel()
        submission.finished.wait(timeout)

    def run(self, coroutine: Coroutine[Any, Any, Any]) -> Any:
        if threading.current_thread() is self._thread:
            coroutine.close()
            raise RuntimeError("AsyncRunner.run() cannot be called from its own event loop thread")
        submission = self.submit(coroutine)
        try:
            return submission.result()
        except BaseException:
            self.cancel_and_wait(submission)
            raise


@cache
def _shared_runner() -> AsyncRunner:
    return AsyncRunner()


# ``cache`` alone lets threads that miss it together each start a loop.
_shared_runner_lock = threading.Lock()


def get_async_runner() -> AsyncRunner:
    with _shared_runner_lock:
        return _shared_runner()

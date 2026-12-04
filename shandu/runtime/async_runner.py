from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from concurrent.futures import Future
from typing import Any


class AsyncRunner:
    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()

    def _start(self) -> None:
        with self._lock:
            if self._thread is not None:
                return

            def runner() -> None:
                loop: asyncio.AbstractEventLoop | None = None
                try:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    self._loop = loop
                finally:
                    self._ready.set()
                if loop is not None:
                    loop.run_forever()

            self._thread = threading.Thread(target=runner, daemon=True)
            self._thread.start()

    def submit(self, awaitable: Any) -> Future[Any]:
        try:
            self._start()
            self._ready.wait()
            loop = self._loop
            if loop is None:
                raise RuntimeError("Async runner loop is not initialized")
            done = threading.Event()
            future: Future[Any] = Future()
            setattr(future, "_shandu_done", done)

            def _schedule() -> None:
                if future.cancelled():
                    close = getattr(awaitable, "close", None)
                    if callable(close):
                        close()
                    done.set()
                    return
                try:
                    task = asyncio.ensure_future(awaitable, loop=loop)
                except BaseException as exc:
                    close = getattr(awaitable, "close", None)
                    if callable(close):
                        close()
                    try:
                        if not future.done():
                            future.set_exception(exc)
                    except concurrent.futures.InvalidStateError:
                        pass
                    finally:
                        done.set()
                    return

                def _on_task_done(finished: asyncio.Future[Any]) -> None:
                    try:
                        # Always retrieve any task exception so cancellation
                        # racing a failure never logs an unretrieved exception.
                        exc = None if finished.cancelled() else finished.exception()
                        if future.done():
                            return
                        if finished.cancelled():
                            future.cancel()
                        else:
                            try:
                                if exc is not None:
                                    future.set_exception(exc)
                                else:
                                    future.set_result(finished.result())
                            except concurrent.futures.InvalidStateError:
                                # The caller cancelled after the check above;
                                # its cancellation stands.
                                pass
                    finally:
                        done.set()

                task.add_done_callback(_on_task_done)

                def _on_future_done(resolved: Future[Any]) -> None:
                    if resolved.cancelled():
                        loop.call_soon_threadsafe(task.cancel)

                future.add_done_callback(_on_future_done)

            loop.call_soon_threadsafe(_schedule)
            return future
        except BaseException:
            close = getattr(awaitable, "close", None)
            if callable(close):
                close()
            raise

    @staticmethod
    def cancel_and_wait(future: Future[Any], timeout: float = 5.0) -> None:
        """Cancel a submitted future and wait for its coroutine cleanup to run."""
        future.cancel()
        done = getattr(future, "_shandu_done", None)
        if isinstance(done, threading.Event):
            done.wait(timeout=timeout)
        else:
            try:
                future.result(timeout=timeout)
            except (
                concurrent.futures.CancelledError,
                concurrent.futures.TimeoutError,
                Exception,
            ):
                pass

    def run(self, awaitable: Any) -> Any:
        if threading.current_thread() is self._thread:
            close = getattr(awaitable, "close", None)
            if callable(close):
                close()
            raise RuntimeError("AsyncRunner.run() cannot be called from its own event loop thread")
        future = self.submit(awaitable)
        try:
            return future.result()
        except BaseException:
            self.cancel_and_wait(future)
            raise


_runner: AsyncRunner | None = None
_runner_lock = threading.Lock()


def get_async_runner() -> AsyncRunner:
    global _runner
    if _runner is None:
        with _runner_lock:
            if _runner is None:
                _runner = AsyncRunner()
    return _runner

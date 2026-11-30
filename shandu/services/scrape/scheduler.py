from __future__ import annotations

import asyncio
import time


class _DomainScheduler:
    def __init__(self, max_concurrent_per_domain: int = 2, base_delay: float = 0.5) -> None:
        self._max_concurrent = max(1, max_concurrent_per_domain)
        self._base_delay = base_delay
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._semaphores_loop: asyncio.AbstractEventLoop | None = None
        self._last_fetch: dict[str, float] = {}
        self._backoff: dict[str, float] = {}

    async def acquire(self, domain: str) -> None:
        # A semaphore belongs to the first loop that waits on it, so a new
        # loop starts with its own; spacing and backoff carry over.
        loop = asyncio.get_running_loop()
        if self._semaphores_loop is not loop:
            self._semaphores = {}
            self._semaphores_loop = loop
        sem = self._semaphores.setdefault(domain, asyncio.Semaphore(self._max_concurrent))
        await sem.acquire()
        previous = self._last_fetch.get(domain)
        fire_at: float | None = None
        try:
            now = time.monotonic()
            if previous is None:
                fire_at = now
            else:
                back = self._backoff.get(domain, 0.0)
                # Reserve the fire time before sleeping so concurrent slots
                # for one domain stagger instead of waking together.
                fire_at = max(now, previous + back + self._base_delay)
            self._last_fetch[domain] = fire_at
            wait = fire_at - now
            if wait > 0:
                await asyncio.sleep(wait)
        except BaseException:
            if fire_at is not None and self._last_fetch.get(domain) == fire_at:
                if previous is None:
                    self._last_fetch.pop(domain, None)
                else:
                    self._last_fetch[domain] = previous
            sem.release()
            raise

    async def release(self, domain: str) -> None:
        # A slow fetch pushes spacing out; a fast one keeps the
        # reservation so the next slot still waits its turn. No awaits here so
        # cancellation cannot skip sem.release().
        now = time.monotonic()
        last = self._last_fetch.get(domain)
        self._last_fetch[domain] = now if last is None else max(last, now)
        sem = self._semaphores.get(domain)
        if sem:
            sem.release()

    def bump_backoff(self, domain: str) -> None:
        current = self._backoff.get(domain, 0)
        self._backoff[domain] = min(current * 2 + 1, 60) if current else 2

    def reset_backoff(self, domain: str) -> None:
        self._backoff.pop(domain, None)

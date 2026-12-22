"""An asyncio primitive or aiohttp session belongs to the loop that first uses it,
and an engine awaited under ``asyncio.run`` twice runs on two loops."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import aiohttp


class PerLoop[T]:
    def __init__(self, factory: Callable[[], T]) -> None:
        self._factory = factory
        self._held: tuple[asyncio.AbstractEventLoop, T] | None = None

    def get(self) -> T:
        loop = asyncio.get_running_loop()
        if self._held is None or self._held[0] is not loop:
            self._held = (loop, self._factory())
        return self._held[1]


class LoopSession:
    def __init__(self, factory: Callable[[], aiohttp.ClientSession]) -> None:
        self._factory = factory
        self._session: aiohttp.ClientSession | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def get(self) -> aiohttp.ClientSession:
        loop = asyncio.get_running_loop()
        old = self._session
        if old is not None and not old.closed and self._loop is loop:
            return old
        session = self._session = self._factory()
        self._loop = loop
        if old is not None and not old.closed:
            await old.close()
        return session

    async def aclose(self) -> None:
        session, self._session = self._session, None
        if session is not None and not session.closed:
            await session.close()

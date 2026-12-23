from __future__ import annotations

import asyncio
import time

from .per_loop import PerLoop


class Throttle:
    """Keeps a minimum interval between calls to one provider across tasks."""

    def __init__(self, interval: float) -> None:
        self._interval = interval
        self._lock = PerLoop(asyncio.Lock)
        self._last = 0.0

    async def wait(self) -> None:
        async with self._lock.get():
            delay = self._last + self._interval - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self._last = time.monotonic()


EUTILS_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
# NCBI allows an address three E-utilities requests a second without an API
# key, so the paper search and the scraper wait on one throttle. Calls spaced
# exactly that far apart arrive closer together under parallel tasks and draw
# 429s, so the spacing keeps a margin.
eutils_throttle = Throttle(0.5)

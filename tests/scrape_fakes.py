"""Stand-ins for the parts of an aiohttp session and response the scraper reads."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable


class _Body:
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def iter_chunked(self, size: int) -> AsyncIterator[bytes]:
        for start in range(0, len(self._data), size):
            yield self._data[start : start + size]


class FakeResponse:
    charset = None

    def __init__(
        self,
        body: str | bytes = "",
        *,
        status: int = 200,
        url: str = "https://example.com",
        headers: dict[str, str] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.content = _Body(body.encode() if isinstance(body, str) else body)
        self.status = status
        self.url = url
        self.headers = {"content-type": "text/html", **(headers or {})}
        self.error = error

    @property
    def content_length(self) -> int | None:
        value = self.headers.get("content-length")
        return int(value) if value else None

    async def __aenter__(self) -> FakeResponse:
        if self.error is not None:
            raise self.error
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class FakeSession:
    """Answers each request with ``respond(url)`` and records the URLs asked for."""

    def __init__(self, respond: Callable[[str], FakeResponse]) -> None:
        self.closed = False
        self.requested: list[str] = []
        self._respond = respond

    def get(self, url: str, **kwargs: object) -> FakeResponse:
        self.requested.append(url)
        return self._respond(url)

    async def close(self) -> None:
        self.closed = True

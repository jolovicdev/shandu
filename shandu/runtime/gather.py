from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine, Iterable
from typing import Any, TypeVar

T = TypeVar("T")


async def gather_all(coroutines: Iterable[Coroutine[Any, Any, T]]) -> list[T]:
    """Run coroutines together; the first failure cancels the rest and is raised."""
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(coroutine) for coroutine in coroutines]
    except BaseExceptionGroup as failures:
        raise failures.exceptions[0] from None
    return [task.result() for task in tasks]


async def close_all(closers: Iterable[Callable[[], Awaitable[None]]]) -> None:
    """Call every closer, even after one fails, then raise the first failure."""
    failures: list[Exception] = []
    for close in closers:
        try:
            await close()
        except Exception as exc:
            failures.append(exc)
    if failures:
        raise failures[0]

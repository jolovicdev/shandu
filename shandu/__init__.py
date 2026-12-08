from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .contracts import AISearchResult, ResearchRequest, ResearchRunResult, RunEvent

if TYPE_CHECKING:
    from .engine import ShanduEngine

__version__ = "4.0.1"

__all__ = ["AISearchResult", "ResearchRequest", "ResearchRunResult", "RunEvent", "ShanduEngine"]


def __getattr__(name: str) -> Any:
    if name == "ShanduEngine":
        from .engine import ShanduEngine

        return ShanduEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

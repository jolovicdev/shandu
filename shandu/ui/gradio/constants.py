from __future__ import annotations

from ...contracts import DepthPolicy, ReportLength

DETAIL_LEVELS: tuple[ReportLength, ...] = ("auto", "concise", "standard", "high")
DEPTH_POLICIES: tuple[DepthPolicy, ...] = ("adaptive", "fixed")

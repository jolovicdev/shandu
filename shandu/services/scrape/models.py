from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ..normalize import printable


BlockType = Literal["heading", "paragraph", "list_item", "table", "blockquote", "code", "caption"]


class ContentBlock(BaseModel):
    type: BlockType
    text: str


class PageLink(BaseModel):
    url: str
    text: str


class ScrapedPage(BaseModel):
    requested_url: str
    url: str
    title: str
    text: str
    blocks: list[ContentBlock] = Field(default_factory=list)
    links: list[PageLink] = Field(default_factory=list)
    domain: str
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    published_at: str | None = None
    content_type: str | None = None
    fetch_error: str | None = None
    http_status: int | None = None
    site_name: str | None = None

    @field_validator("title", "text")
    @classmethod
    def _printable(cls, text: str) -> str:
        return printable(text)


@dataclass(slots=True)
class _ExtractionResult:
    title: str = ""
    text: str = ""
    blocks: list[ContentBlock] = field(default_factory=list)
    published_at: str | None = None
    site_name: str | None = None


@dataclass(slots=True)
class _FetchResult:
    page: ScrapedPage
    retryable: bool = False
    retry_after: float | None = None


class _ParseError(Exception):
    def __init__(self, fetch_error: str, message: str = "") -> None:
        self.fetch_error = fetch_error
        super().__init__(message)

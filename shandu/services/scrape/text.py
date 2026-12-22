"""Page text: decoded from bytes and capped."""

from __future__ import annotations

import re

import chardet

from .constants import _MAX_EXTRACTED_CHARS


def _cap_text(text: str) -> str:
    text = text.strip()
    if len(text) <= _MAX_EXTRACTED_CHARS:
        return text
    return text[:_MAX_EXTRACTED_CHARS].rstrip()


_META_CHARSET = re.compile(
    rb'<meta[^>]+charset\s*=\s*["\']?\s*([A-Za-z0-9._-]+)',
    re.IGNORECASE,
)


def _decode_text_bytes(
    data: bytes, charset: str | None, *, inspect_html_meta: bool = False
) -> str:
    if charset:
        try:
            return data.decode(charset, errors="replace").lstrip("\ufeff")
        except LookupError:
            pass
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    if inspect_html_meta:
        meta = _META_CHARSET.search(data[:4096])
        if meta:
            declared = meta.group(1).decode("ascii", errors="ignore").strip()
            if declared:
                try:
                    return data.decode(declared, errors="replace").lstrip("\ufeff")
                except LookupError:
                    pass
    detected = chardet.detect(data[:32768]).get("encoding")
    if detected:
        try:
            return data.decode(detected, errors="replace").lstrip("\ufeff")
        except LookupError:
            pass
    return data.decode("utf-8-sig", errors="replace")

"""One spelling for the text, hosts, and dates that pages and search APIs hand over."""

from __future__ import annotations

import re
from datetime import date

# With the control characters, the halves of an emoji cut in two: JSON can carry
# one, but no file or request can be written with it.
_UNPRINTABLE = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f\ud800-\udfff]")
_LINE_BREAKS = re.compile(r"\r\n?|[\x0b\x0c]")
# Text decoded as Latin-1 holds its dashes and quotes as these control characters.
_WINDOWS_PUNCTUATION = {
    code: bytes([code]).decode("cp1252", errors="ignore") for code in range(0x80, 0xA0)
}


def printable(text: str) -> str:
    """Text without control characters, which could drive the terminal that
    prints it, or lone surrogates, which cannot be encoded. The ones that stand
    for a dash or a line break become it, so the numbers beside them stay apart."""
    text = _LINE_BREAKS.sub("\n", text).translate(_WINDOWS_PUNCTUATION)
    return _UNPRINTABLE.sub("", text)


def normalize_host(host: str) -> str:
    """One spelling per site: case, a trailing dot, "www.", and the Unicode
    form of a punycode name do not make another one."""
    host = host.lower().rstrip(".")
    if not host.isascii():
        try:
            host = host.encode("idna").decode("ascii").rstrip(".")
        except UnicodeError:
            pass
    return host.removeprefix("www.")


_MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
_YEAR = r"(?P<year>(?:1[5-9]|20)\d\d)"
_MONTH = r"(?P<month>[A-Za-z]{3,9})"
_DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
_NAMED_DATES = tuple(
    re.compile(pattern)
    for pattern in (
        rf"\b{_DAY}[ -]{_MONTH}\.?,?[ -]{_YEAR}\b",  # 3 May 2024, RFC 2822
        rf"\b{_MONTH}\.? {_DAY},? {_YEAR}\b",  # May 3, 2024
        rf"^{_YEAR} {_MONTH}(?: {_DAY})?$",  # 2024 May 3, as PubMed writes it
        rf"^{_MONTH}\.?,? {_YEAR}$",  # May 2024
    )
)
# Year first only: 03/05/2024 is March in one country and May in another.
_NUMERIC_DATE = re.compile(
    rf"{_YEAR}(?:([-/.])(?P<month>\d{{1,2}})(?:\2(?P<day>\d{{1,2}}))?"
    r"|(?P<compact_month>\d\d)(?P<compact_day>\d\d))?(?!\d)"
)


def _month_number(name: str) -> int | None:
    return next(
        (number for number, month in enumerate(_MONTHS, 1) if month.startswith(name.lower())),
        None,
    )


def iso_date(value: object) -> str | None:
    """The date written in ``value`` as YYYY-MM-DD, YYYY-MM, or YYYY, as
    precise as it was written, or None when it cannot be read for certain."""
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    for pattern in _NAMED_DATES:
        match = pattern.search(text)
        if match and (month := _month_number(match["month"])):
            return _format(match["year"], month, match.groupdict().get("day"))
    match = _NUMERIC_DATE.match(text)
    if match is None:
        return None
    month_digits = match["month"] or match["compact_month"]
    return _format(
        match["year"],
        int(month_digits) if month_digits else None,
        match["day"] or match["compact_day"],
    )


def _format(year: str, month: int | None, day: str | None) -> str | None:
    try:
        parsed = date(int(year), 1 if month is None else month, int(day or 1))
    except ValueError:
        return None
    precision = 4 if month is None else 7 if day is None else 10
    return parsed.isoformat()[:precision]

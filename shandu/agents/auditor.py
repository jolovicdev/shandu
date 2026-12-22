from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from itertools import batched
from typing import Any, Literal

from pydantic import BaseModel
from pydantic_ai import Agent

from ..contracts import CitationEntry, CitationVerdict, EvidenceRecord
from ..prompts import AUDITOR_INSTRUCTIONS, auditor_job
from ..runtime.gather import gather_all
from ..runtime.models import ModelCallError, ModelRuntime
from ..runtime.run_log import RunLog
from ..services.report import code_and_link_spans, outside_fences

_UNITS_PER_BATCH = 12
_BATCH_CONCURRENCY = 4
_UNVERIFIED = "(unverified)"
# Enough for the extractor's whole evidence text plus its quotes: the writer
# saw that much, and a shorter cut marks true citations unsupported.
_SOURCE_CHARS = 12_000
_MARKER = re.compile(r"\[(\d+)\]")
# A sentence ends at terminal punctuation (optionally wrapped in closing quotes,
# bold/italic marks, or parentheses) followed by space and the start of a new
# sentence. Markers right after the punctuation belong to the sentence they close.
_SENTENCE_END = re.compile(
    r"(?<=[.!?])([*_\"'”’)\]]*(?:\s*\[\d+\])*[*_\"'”’)\]]*)\s+(?!\[\d+\])(?=[*_\"'“‘(\[\x00]*[A-Z0-9\x00])"
)
_ABBREVIATION = re.compile(
    r"(?:^|[\s(\[\"“‘])(?:dr|mr|mrs|ms|prof|jr|sr|st|vs|fig|no|eq|vol|al|e\.g|i\.e|u\.s|u\.k)\.$",
    re.IGNORECASE,
)
_LIST_OR_QUOTE_PREFIX = re.compile(r"^\s*(?:[-*+>]|(?:\d+[.)]))\s+$")


class _MarkerVerdict(BaseModel):
    citation_id: int
    verdict: Literal["supported", "partial", "unsupported"]


class _UnitVerdict(BaseModel):
    unit_id: int
    markers: list[_MarkerVerdict]


class _Audit(BaseModel):
    units: list[_UnitVerdict]


_auditor = Agent(name="auditor", output_type=_Audit, instructions=AUDITOR_INSTRUCTIONS)


@dataclass(frozen=True, slots=True)
class _Unit:
    """A sentence, bullet, or table row that carries citation markers."""

    unit_id: int
    line: int
    start: int
    end: int
    text: str
    # (start, end, citation id) of each marker, relative to ``text``.
    markers: tuple[tuple[int, int, int], ...]

    @property
    def citation_ids(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys(citation_id for _, _, citation_id in self.markers))


@dataclass(frozen=True, slots=True)
class _Source:
    entry: CitationEntry
    records: list[EvidenceRecord]

    def payload(self) -> dict[str, Any]:
        share = _SOURCE_CHARS // max(1, len(self.records))
        return {
            "citation_id": self.entry.citation_id,
            "title": self.entry.title,
            "publisher": self.entry.publisher,
            "url": self.entry.url,
            "published_at": sorted({r.published_at for r in self.records if r.published_at}),
            "text": "\n".join(_evidence_text(record, share) for record in self.records),
        }


def _evidence_text(record: EvidenceRecord, limit: int) -> str:
    """What the page says, with its verified quotes, which keep at least a
    third of the room when the text is cut."""
    quotes = "\n".join(f'"{claim.quote}"' for claim in record.claims)
    if len(record.extracted_text) + len(quotes) + 1 > limit:
        quotes = quotes[: limit // 3]
    text = record.extracted_text[: max(0, limit - len(quotes) - 1)]
    return f"{text}\n{quotes}".strip()


def _starts_a_word(line: str, index: int) -> bool:
    """Whether the code span or link at ``index`` opens with a word, as the
    start of a sentence does, rather than with punctuation."""
    return line[index:].lstrip("`[ ")[:1].isalnum()


def _sentence_spans(line: str, masked: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_END.finditer(masked):
        if _ABBREVIATION.search(line[cursor : match.start()]):
            continue
        if masked[match.end()] == "\x00" and not _starts_a_word(line, match.end()):
            continue
        spans.append((cursor, match.end(1)))
        cursor = match.end()
    return [*spans, (cursor, len(line))]


def _cited_units(lines: list[str]) -> list[_Unit]:
    """Code and links are masked, so digits in brackets there are never read
    as markers or sentence ends."""
    units: list[_Unit] = []
    for index, line in outside_fences(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        masked = line
        for start, end in code_and_link_spans(line):
            masked = masked[:start] + "\x00" * (end - start) + masked[end:]
        is_row = stripped.startswith("|")
        for start, end in [(0, len(line))] if is_row else _sentence_spans(line, masked):
            markers = tuple(
                (match.start() - start, match.end() - start, int(match[1]))
                for match in _MARKER.finditer(masked, start, end)
            )
            if markers:
                units.append(_Unit(len(units) + 1, index, start, end, line[start:end], markers))
    return units


def _without_markers(unit: _Unit, dropped: set[int], note: str = "") -> str:
    """The unit's text without the dropped markers; a note takes the last one's place."""
    text = unit.text
    for start, end, citation_id in reversed(unit.markers):
        if citation_id not in dropped:
            continue
        if note:
            space = "" if start == 0 or text[start - 1].isspace() else " "
            text = text[:start] + space + note + text[end:]
            note = ""
            continue
        # The space before a marker goes with it, unless a surviving marker
        # follows. A marker that opens the text gives up the space after it.
        opens = start == 0 or (unit.start == 0 and _LIST_OR_QUOTE_PREFIX.match(text[:start]))
        if opens:
            end += text[end : end + 1] == " "
        elif text[start - 1] == " " and text[end : end + 1] != "[":
            start -= 1
        text = text[:start] + text[end:]
    return text


class CitationAuditor:
    """Checks each cited sentence against the evidence behind its markers.

    Unsupported markers are removed from the sentence that carries them, and a
    sentence left without any is noted as unverified; partial and supported
    markers stay. A batch whose call fails leaves its
    markers in place and records them as unchecked.
    """

    def __init__(self, runtime: ModelRuntime) -> None:
        self._runtime = runtime

    async def audit(
        self,
        markdown: str,
        citations: list[CitationEntry],
        evidence: list[EvidenceRecord],
        log: RunLog,
    ) -> tuple[str, list[CitationVerdict]]:
        """The report without its unsupported markers, and every marker's verdict."""
        body, separator, references = markdown.rpartition("\n## References\n")
        if not separator:
            body, references = references, ""
        records = {record.evidence_id: record for record in evidence}
        sources = {
            entry.citation_id: _Source(
                entry, [records[key] for key in entry.evidence_ids if key in records]
            )
            for entry in citations
        }
        lines = body.split("\n")
        units = _cited_units(lines)
        slots = asyncio.Semaphore(_BATCH_CONCURRENCY)

        async def judge(batch: tuple[_Unit, ...]) -> list[_UnitVerdict]:
            cited = sorted({citation_id for unit in batch for citation_id in unit.citation_ids})
            payload = {
                "sources": [sources[number].payload() for number in cited if number in sources],
                "units": [
                    {"unit_id": unit.unit_id, "text": unit.text, "citation_ids": unit.citation_ids}
                    for unit in batch
                ],
            }
            try:
                async with slots:
                    audit = await self._runtime.call(
                        _auditor, auditor_job(payload), role="auditor", usage=log.usage
                    )
            except ModelCallError as exc:
                await log.fell_back("citation_audit", "Citation audit left a batch unchecked", exc)
                return []
            # Models may number from 1 again, which would hit another batch's units.
            asked = {unit.unit_id for unit in batch}
            return [verdict for verdict in audit.units if verdict.unit_id in asked]

        judged = {
            (verdict.unit_id, marker.citation_id): marker.verdict
            for batch in await gather_all(judge(batch) for batch in batched(units, _UNITS_PER_BATCH))
            for verdict in batch
            for marker in verdict.markers
        }
        verdicts = [
            CitationVerdict(
                sentence=" ".join(_without_markers(unit, set(unit.citation_ids)).split()),
                url=sources[citation_id].entry.url if citation_id in sources else "",
                verdict=judged.get((unit.unit_id, citation_id), "unchecked"),
            )
            for unit in units
            for citation_id in unit.citation_ids
        ]
        # Right to left, so earlier offsets on a line stay valid.
        for unit in reversed(units):
            unsupported = {
                citation_id
                for citation_id in unit.citation_ids
                if judged.get((unit.unit_id, citation_id)) == "unsupported"
            }
            line = lines[unit.line]
            lines[unit.line] = (
                line[: unit.start]
                # Without a note, the claim would read as one nobody questioned.
                + _without_markers(
                    unit, unsupported, _UNVERIFIED if unsupported == set(unit.citation_ids) else ""
                )
                + line[unit.end :]
            )
        return "\n".join(lines) + separator + references, verdicts

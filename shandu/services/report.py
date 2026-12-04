from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

from ..contracts import CitationEntry, FinalReportDraft, ResearchRequest
from .run_store import default_run_store

# Placeholder for a protected segment (fenced code, inline code, link) while
# the marker passes run. Null bytes cannot appear in model output, and the
# token carries no brackets, pipes, or markdown structure the passes scan for.
_PROTECTED_TEMPLATE = "\x00shandu-protected-{}:\x00"
_PROTECTED_INDEX = re.compile(_PROTECTED_TEMPLATE.format(r"(\d+)"))

# A line that opens or closes a fenced code block. A fence inside a list item
# sits at the item's indentation, which can run past three spaces, and one in
# a block quote follows its ">" marks. The citation auditor shares this so both
# passes see the same code as code.
FENCE_LINE = re.compile(r"^((?:[ \t]*>)*)[ \t]*(`{3,}|~{3,})(.*)$")

# Inline code spans pair identical backtick runs; the backreference keeps
# double-backtick spans containing single backticks intact.
_CODE_SPAN_PATTERN = re.compile(r"(?P<ticks>`+)(?P<body>.+?)(?P=ticks)")

# Table headers whose whole purpose is provenance; the reporter prompt bans
# them, and this renderer pass removes any that slip through.
_BANNED_PROVENANCE_HEADERS = {
    "source",
    "sources",
    "evidence source",
    "reference",
    "references",
    "ref",
    "citation",
    "citations",
    "provenance",
    "links",
    "key sources",
    "key proponents / sources",
}


# Writers sometimes print a placeholder where a citation would go.
_PLACEHOLDER_MARKER = re.compile(
    r"(?:(?<=\S)[ \t\u00a0]+)?\[(?:no marker|no citation|citation needed|source needed|unsourced|uncited)\]",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RecentReport:
    run_id: str
    title: str
    started_at: str
    citations: int | None
    usd_spent: float | None
    path: str


def list_recent_reports() -> list[RecentReport]:
    reports: list[RecentReport] = []
    for run in default_run_store().list_runs():
        if run.report_path is None:
            continue
        # Runs are listed by start, so the start is the time shown; it also
        # tells apart runs of one question on the same day.
        try:
            started = datetime.fromisoformat(run.created_at).astimezone()
        except ValueError:
            started = datetime.fromtimestamp(run.report_path.stat().st_mtime)
        reports.append(
            RecentReport(
                run_id=run.run_id,
                title=run.query or run.run_id,
                started_at=started.strftime("%d %b %Y, %H:%M"),
                citations=run.citation_count,
                usd_spent=run.usd_spent,
                path=str(run.report_path),
            )
        )
    return reports


@dataclass(frozen=True, slots=True)
class RenderedReport:
    markdown: str
    citations: list[CitationEntry]


class ReportService:
    def render(
        self,
        request: ResearchRequest,
        draft: FinalReportDraft,
        citations: list[CitationEntry],
    ) -> str:
        return self.render_result(request, draft, citations).markdown

    def render_result(
        self,
        request: ResearchRequest,
        draft: FinalReportDraft,
        citations: list[CitationEntry],
    ) -> RenderedReport:
        markdown = (
            draft.markdown.strip()
            if draft.markdown and draft.markdown.strip()
            else self._render_from_sections(request, draft)
        )
        prose, protected = self._extract_protected_segments(markdown)
        prose = self._strip_provenance_columns(prose, protected)
        prose = self._strip_horizontal_rules(prose)
        prose = self._strip_references_section(prose, protected)
        body = self._normalize_citation_markers(prose, citations)
        body, normalized_citations = self._filter_and_reindex_used_citations(
            body,
            citations,
        )
        body = self._restore_protected_segments(body, protected)
        reference_lines = self._reference_lines(normalized_citations)
        if not reference_lines:
            return RenderedReport(markdown=body.strip(), citations=normalized_citations)
        rendered = "\n".join(
            [body.strip(), "", "## References", "", *reference_lines]
        ).strip()
        return RenderedReport(markdown=rendered, citations=normalized_citations)

    def _render_from_sections(
        self, request: ResearchRequest, draft: FinalReportDraft
    ) -> str:
        lines: list[str] = []
        lines.append(f"# {draft.title.strip()}")
        lines.append("")
        lines.append("## Executive Summary")
        lines.append("")
        lines.append(draft.executive_summary.strip())
        lines.append("")
        lines.append("## Research Configuration")
        lines.append("")
        lines.append(f"- Query: {request.query}")
        lines.append(f"- Max iterations: {request.max_iterations}")
        lines.append(f"- Parallelism: {request.parallelism}")
        lines.append(f"- Detail level: {request.detail_level}")
        lines.append("")
        for section in draft.sections:
            heading = section.heading.strip()
            content = section.content.strip()
            if not heading or not content:
                continue
            lines.append(f"## {heading}")
            lines.append("")
            lines.append(content)
            lines.append("")
        return "\n".join(lines).strip()

    def _reference_lines(self, citations: list[CitationEntry]) -> list[str]:
        lines: list[str] = []
        for entry in sorted(citations, key=lambda item: item.citation_id):
            publisher = " ".join(entry.publisher.split())
            title = " ".join(entry.title.split())
            url = (
                entry.url.strip()
                .replace(" ", "%20")
                .replace("(", "%28")
                .replace(")", "%29")
            )
            lines.append(
                f"- **[{entry.citation_id}] {publisher}** - "
                f'"{title}". [Source]({url}) '
                f"(accessed {entry.accessed_at})"
            )
        return lines

    def _strip_provenance_columns(
        self, markdown: str, protected: Sequence[str] = ()
    ) -> str:
        lines = markdown.splitlines()
        output: list[str] = []
        index = 0
        while index < len(lines):
            if not self._is_table_row(lines[index]):
                output.append(lines[index])
                index += 1
                continue
            block_end = index
            while block_end < len(lines) and self._is_table_row(lines[block_end]):
                block_end += 1
            output.extend(self._rewrite_table(lines[index:block_end], protected))
            index = block_end
        return "\n".join(output)

    @staticmethod
    def _is_table_row(line: str) -> bool:
        stripped = line.strip()
        return len(stripped) > 1 and stripped.startswith("|") and stripped.endswith("|")

    @staticmethod
    def _split_row(line: str) -> list[str]:
        return [
            cell.strip()
            for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))
        ]

    def _rewrite_table(self, rows: list[str], protected: Sequence[str] = ()) -> list[str]:
        if len(rows) < 2:
            return rows
        header = self._split_row(rows[0])
        separator = self._split_row(rows[1])
        if len(separator) != len(header) or not all(
            re.fullmatch(r":?-{2,}:?", cell) for cell in separator
        ):
            return rows
        banned = {
            index
            for index, cell in enumerate(header)
            if cell.strip("*").strip().casefold() in _BANNED_PROVENANCE_HEADERS
        }
        if not banned or len(banned) >= len(header):
            return rows
        body = [self._split_row(row) for row in rows[2:]]
        if any(len(cells) != len(header) for cells in body):
            return rows

        marker_pattern = re.compile(
            r"\[(?:\d+[ \t]*[-\u2013][ \t]*\d+|[A-Za-z0-9_-]{1,64}|\d+(?:\s*,\s*\d+)+)\]"
        )

        def cites(cell: str) -> bool:
            # Stashed links start with "[", stashed code spans with a backtick.
            return bool(marker_pattern.search(cell)) or any(
                int(number) < len(protected) and protected[int(number)].startswith("[")
                for number in _PROTECTED_INDEX.findall(cell)
            )

        # A column named like provenance that holds no marker or link is data,
        # such as the energy sources in a generation-mix table, and stays.
        banned = {index for index in banned if any(cites(cells[index]) for cells in body)}
        if not banned:
            return rows

        # A table inside a list item keeps the item's indentation.
        indent = rows[0][: len(rows[0]) - len(rows[0].lstrip())]

        def join(cells: list[str]) -> str:
            return indent + "| " + " | ".join(cells) + " |"

        rewritten = [
            join([cell for index, cell in enumerate(header) if index not in banned]),
            join([cell for index, cell in enumerate(separator) if index not in banned]),
        ]
        for cells in body:
            kept = [cell for index, cell in enumerate(cells) if index not in banned]
            markers = [
                marker
                for index in sorted(banned)
                for marker in marker_pattern.findall(cells[index])
            ]
            fresh = [
                marker
                for marker in dict.fromkeys(markers)
                if all(marker not in cell for cell in kept)
            ]
            if kept and fresh:
                kept[0] = f"{kept[0]} {' '.join(fresh)}".strip()
            rewritten.append(join(kept))
        return rewritten

    def _strip_references_section(
        self, markdown: str, protected: list[str]
    ) -> str:
        heading_pattern = re.compile(
            r"^\s{0,3}(#{1,6}\s*)?(?:\*\*|__)?(?:key\s+)?"
            r"(?:references?|sources?|bibliography|citations?)\s*:?(?:\*\*|__)?\s*$",
            re.IGNORECASE,
        )
        lines = markdown.splitlines()
        output: list[str] = []
        index = 0
        while index < len(lines):
            match = heading_pattern.match(lines[index])
            if not match:
                output.append(lines[index])
                index += 1
                continue
            # A bare heading sorts below every ATX level so any later
            # heading ends its block.
            level = len(match.group(1).strip()) if match.group(1) else 7
            block_end = self._bibliography_end(lines, index, level, protected)
            if block_end is None:
                output.append(lines[index])
                index += 1
                continue
            index = block_end
        return "\n".join(output).strip()

    def _bibliography_end(
        self, lines: list[str], start: int, level: int, protected: list[str]
    ) -> int | None:
        cursor = start + 1
        while cursor < len(lines) and not lines[cursor].strip():
            cursor += 1
        if cursor >= len(lines):
            return len(lines)
        # The trigger line is tested with protected segments resolved so a
        # link or code span inside an entry still reads as one.
        candidate = self._restore_protected_segments(lines[cursor].strip(), protected)
        if not self._looks_like_reference_entry(candidate):
            return None
        end = cursor + 1
        while end < len(lines):
            boundary = re.match(r"^\s{0,3}(#{1,6})\s+", lines[end])
            if boundary and len(boundary.group(1)) <= level:
                break
            if level == 7 and lines[end].strip():
                resolved = self._restore_protected_segments(lines[end].strip(), protected)
                if not (
                    self._looks_like_reference_entry(resolved)
                    or lines[end].startswith((" ", "\t"))
                ):
                    break
            end += 1
        return end

    @staticmethod
    def _looks_like_reference_entry(line: str) -> bool:
        if re.match(r"^(?:[-*+]\s*)?(?:\*\*|__)?(?:\[\d+\]|\d+[.)])(?:\*\*|__)?\s+", line):
            return True
        # A bulleted item carrying a URL or markdown link is a bibliography
        # entry; the same URL in running prose is not.
        if not re.match(r"^[-*+]\s+\S+", line):
            return False
        return bool(
            re.search(r"https?://|www\.", line, re.IGNORECASE)
            or re.search(r"\[[^\]]+\]\([^)]*\)", line)
        )

    @staticmethod
    def _strip_horizontal_rules(markdown: str) -> str:
        # Only blank-line-surrounded rules; a setext heading underline
        # ("Title\n---") has text directly above and must survive.
        return re.sub(
            r"(\n[ \t]*\n)[ ]{0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})(?:\n|$)",
            r"\1",
            markdown,
        )

    def _extract_protected_segments(
        self, markdown: str
    ) -> tuple[str, list[str]]:
        # Placeholders hold each segment's line position so surrounding blank
        # runs still collapse.
        protected: list[str] = []

        def stash(segment: str) -> str:
            protected.append(segment)
            return _PROTECTED_TEMPLATE.format(len(protected) - 1)

        chunks: list[str] = []
        fence: list[str] = []
        fence_char = ""
        fence_len = 0
        fence_quotes = 0
        for line in markdown.splitlines(keepends=True):
            line_body = line.rstrip("\r\n")
            line_end = line[len(line_body) :]
            fence_match = FENCE_LINE.match(line_body)
            if fence_match:
                prefix, marker, info = (
                    fence_match.group(1),
                    fence_match.group(2),
                    fence_match.group(3),
                )
                quote_depth = prefix.count(">")
                if fence_char:
                    fence.append(line)
                    if (
                        quote_depth == fence_quotes
                        and marker[0] == fence_char
                        and len(marker) >= fence_len
                        and not info.strip()
                    ):
                        # Keep the closing line break outside the placeholder so
                        # a table or heading right after the fence stays at column 0.
                        block = "".join(fence)
                        if line_end and block.endswith(line_end):
                            chunks.append(stash(block[: -len(line_end)]) + line_end)
                        else:
                            chunks.append(stash(block))
                        fence = []
                        fence_char = ""
                        fence_len = 0
                        fence_quotes = 0
                    continue
                if not (marker[0] == "`" and "`" in info):
                    fence_char = marker[0]
                    fence_len = len(marker)
                    fence_quotes = quote_depth
                    fence.append(line)
                    continue
            if fence_char:
                fence.append(line)
                continue
            chunks.append(self._stash_line_segments(line, stash))
        if fence:
            chunks.append(stash("".join(fence)))
        return "".join(chunks), protected

    def _stash_line_segments(
        self, line: str, stash: Callable[[str], str]
    ) -> str:
        candidates = sorted(
            [(match.start(), match.end()) for match in _CODE_SPAN_PATTERN.finditer(line)]
            + self._link_spans(line)
        )
        spans: list[tuple[int, int]] = []
        for start, end in candidates:
            if spans and start < spans[-1][1]:
                continue
            spans.append((start, end))
        if not spans:
            return line
        output: list[str] = []
        cursor = 0
        for start, end in spans:
            output.append(line[cursor:start])
            output.append(stash(line[start:end]))
            cursor = end
        output.append(line[cursor:])
        return "".join(output)

    @staticmethod
    def _link_spans(line: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        for match in re.finditer(r"\[[^\[\]\n]+\]\(", line):
            depth = 1
            index = match.end()
            while index < len(line) and depth > 0:
                if line[index] == "(":
                    depth += 1
                elif line[index] == ")":
                    depth -= 1
                index += 1
            if depth == 0:
                spans.append((match.start(), index))
        return spans

    @staticmethod
    def _restore_protected_segments(
        markdown: str, protected: list[str]
    ) -> str:
        for index, segment in enumerate(protected):
            markdown = markdown.replace(
                _PROTECTED_TEMPLATE.format(index), segment
            )
        return markdown

    @staticmethod
    def _clean_citations_whitespace(text: str) -> str:
        text = re.sub(r"(\[(\d+)\])(?:[ \t\u00a0]*\[\2\])+", r"[\2]", text)
        text = re.sub(r"(?<![ \t])[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _normalize_citation_markers(
        self,
        markdown: str,
        citations: list[CitationEntry],
    ) -> str:
        valid_numbers = {str(entry.citation_id) for entry in citations}

        def split_group(match: re.Match[str]) -> str:
            tokens = re.split(r"\s*,\s*", match.group(1))
            # A group splits only when every number is a live citation; a
            # numeric array or interval such as [0, 1] stays literal.
            if not all(token in valid_numbers for token in tokens):
                return match.group(0)
            return "".join(f"[{int(token)}]" for token in tokens)

        markdown = re.sub(r"\[(\d+(?:\s*,\s*\d+)+)\]", split_group, markdown)
        evidence_to_number: dict[str, str] = {}
        for entry in citations:
            number = str(entry.citation_id)
            for evidence_id in entry.evidence_ids:
                if evidence_id:
                    evidence_to_number[evidence_id] = number

        # A dropped marker run takes the spaces before it, so "size [99]." reads
        # "size." rather than "size .", except at a line start, where they are
        # indentation. Matching a full adjacent cluster keeps the space before
        # any surviving marker in "word [99][1].". A range such as [2-4] or
        # [2–4] counts as one marker.
        marker_token = r"\d+[ \t]*[-\u2013][ \t]*\d+|[A-Za-z0-9_-]{1,64}"
        cluster_pattern = re.compile(
            rf"(?<![ \t\u00a0])([ \t\u00a0]*)((?:\[(?:{marker_token})\])+)"
        )
        token_pattern = re.compile(rf"\[({marker_token})\]")
        range_pattern = re.compile(r"(\d+)[ \t]*[-\u2013][ \t]*(\d+)")

        def replace(match: re.Match[str]) -> str:
            space, cluster = match.groups()
            starts_line = match.start() == 0 or match.string[match.start() - 1] == "\n"
            kept: list[str] = []
            for token_match in token_pattern.finditer(cluster):
                token = token_match.group(1)
                span = range_pattern.fullmatch(token)
                if token.isdigit():
                    if token in valid_numbers:
                        kept.append(f"[{int(token)}]")
                elif span:
                    # A range expands only when every number in it is a live
                    # citation; a numeric interval such as [0–1] stays as
                    # printed, as a group such as [0, 1] does.
                    first, last = int(span.group(1)), int(span.group(2))
                    if first <= last and all(
                        str(number) in valid_numbers for number in range(first, last + 1)
                    ):
                        kept.extend(f"[{number}]" for number in range(first, last + 1))
                    else:
                        kept.append(token_match.group(0))
                elif token in evidence_to_number:
                    kept.append(f"[{evidence_to_number[token]}]")
                elif not re.fullmatch(r"[0-9a-fA-F]{32}", token):
                    kept.append(token_match.group(0))
            if not kept:
                return space if starts_line else ""
            return f"{space}{''.join(kept)}"

        text = cluster_pattern.sub(replace, markdown)
        text = _PLACEHOLDER_MARKER.sub("", text)
        return self._clean_citations_whitespace(text)

    def _filter_and_reindex_used_citations(
        self,
        body: str,
        citations: list[CitationEntry],
    ) -> tuple[str, list[CitationEntry]]:
        if not citations:
            return self._clean_citations_whitespace(body), []

        marker_pattern = re.compile(r"\[(\d+)\]")
        used_markers = [int(token) for token in marker_pattern.findall(body)]
        if not used_markers:
            ordered = sorted(citations, key=lambda item: item.citation_id)
            reindexed = [
                entry.model_copy(update={"citation_id": index})
                for index, entry in enumerate(ordered, start=1)
            ]
            return self._clean_citations_whitespace(body), reindexed

        ordered_used = list(OrderedDict.fromkeys(used_markers))
        citation_by_id = {entry.citation_id: entry for entry in citations}
        kept_entries: list[CitationEntry] = []
        id_map: dict[int, int] = {}
        for old_id in ordered_used:
            entry = citation_by_id.get(old_id)
            if entry is None:
                continue
            new_id = len(kept_entries) + 1
            kept_entries.append(entry.model_copy(update={"citation_id": new_id}))
            id_map[old_id] = new_id

        def replace(match: re.Match[str]) -> str:
            old_id = int(match.group(1))
            mapped = id_map.get(old_id)
            if mapped is None:
                return ""
            return f"[{mapped}]"

        normalized_body = marker_pattern.sub(replace, body)
        return self._clean_citations_whitespace(normalized_body), kept_entries

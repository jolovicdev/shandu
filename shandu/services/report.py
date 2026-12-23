from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby

from ..contracts import CitationEntry
from .run_store import default_run_store

# Placeholder for a protected segment (fenced code, inline code, link) while
# the marker passes run. Null bytes cannot appear in model output, and the
# token carries no brackets, pipes, or markdown structure the passes scan for.
_PROTECTED_TEMPLATE = "\x00shandu-protected-{}:\x00"
_PROTECTED_INDEX = re.compile(_PROTECTED_TEMPLATE.format(r"(\d+)"))

# A line that opens or closes a fenced code block. A fence inside a list item
# sits at the item's indentation, which can run past three spaces, and one in
# a block quote follows its ">" marks.
_FENCE_LINE = re.compile(r"^((?:[ \t]*>)*)[ \t]*(`{3,}|~{3,})(.*)$")

# Inline code spans pair identical backtick runs; the backreference keeps
# double-backtick spans containing single backticks intact.
_CODE_SPAN = re.compile(r"(`+).+?\1")

# The start of a markdown link, whose text may itself hold brackets, as in
# "[RFC [2119]](url)". "[[1]](url)" is left out: it is a citation the writer
# linked, and its marker still counts.
_LINK_OPENING = re.compile(
    r"\[(?!\[[^\[\]\n]*\]\])(?:[^\[\]\n]|\[[^\[\]\n]*\])*\]\("
)

# What a writer puts between the brackets of one marker: a number, an evidence
# id, or a range such as 2-4.
_MARKER_TOKEN = r"\d+[ \t]*[-\u2013][ \t]*\d+|[A-Za-z0-9_-]{1,64}"
_NUMBER_MARKER = re.compile(r"\[(\d+)\]")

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
    has_report: bool = True
    # A run that was cut short can have a report too, rewritten from what it read.
    finished: bool = True
    cost_is_partial: bool = False


def list_recent_reports() -> list[RecentReport]:
    """Every stored run, newest first, those that have no report yet included."""
    reports: list[RecentReport] = []
    for run in default_run_store().list_runs():
        # Runs are listed by start, so the start is the time shown; it also
        # tells apart runs of one question on the same day.
        try:
            started = datetime.fromisoformat(run.created_at).astimezone()
        except ValueError:
            directory = default_run_store().run_dir(run.run_id)
            started = datetime.fromtimestamp(directory.stat().st_mtime)
        reports.append(
            RecentReport(
                run_id=run.run_id,
                title=run.query or run.run_id,
                started_at=started.strftime("%d %b %Y, %H:%M"),
                citations=run.citation_count,
                usd_spent=run.usd_spent,
                has_report=run.report_path is not None,
                finished=run.report_path is not None
                and run.status not in ("running", "cancelled", "failed"),
                cost_is_partial=run.cost_is_partial,
            )
        )
    return reports


@dataclass(frozen=True, slots=True)
class RenderedReport:
    markdown: str
    citations: list[CitationEntry]


def outside_fences(lines: Iterable[str]) -> Iterator[tuple[int, str]]:
    """Each line that is not fenced code, with its index. The lines that open
    and close a fence count as code."""
    marks = ""  # what opened the current fence
    depth = 0
    for index, line in enumerate(lines):
        # A fence in a block quote ends where the quote does, closed or not.
        if marks and line[: len(line) - len(line.lstrip(" \t>"))].count(">") < depth:
            marks = ""
        match = _FENCE_LINE.match(line)
        if marks:
            if (
                match
                and match[1].count(">") == depth
                and match[2].startswith(marks)
                and not match[3].strip()
            ):
                marks = ""
        elif match and not (match[2][0] == "`" and "`" in match[3]):
            marks, depth = match[2], match[1].count(">")
        else:
            yield index, line


def code_and_link_spans(line: str) -> list[tuple[int, int]]:
    """Where a line holds inline code or markdown links, as sorted, disjoint
    (start, end) pairs."""
    found = [match.span() for match in _CODE_SPAN.finditer(line)]
    for match in _LINK_OPENING.finditer(line):
        depth = 1
        end = match.end()
        while end < len(line) and depth > 0:
            depth += {"(": 1, ")": -1}.get(line[end], 0)
            end += 1
        if depth == 0:
            found.append((match.start(), end))
    spans: list[tuple[int, int]] = []
    for start, end in sorted(found):
        if not spans or start >= spans[-1][1]:
            spans.append((start, end))
    return spans


def render_report(markdown: str, citations: list[CitationEntry]) -> RenderedReport:
    prose, protected = _extract_protected_segments(markdown.strip())
    prose = _strip_provenance_columns(prose, protected)
    prose = _strip_horizontal_rules(prose)
    prose = _strip_references_section(prose, protected)
    prose = _normalize_citation_markers(prose, citations)
    prose, used = _renumber_citations(prose, citations)
    body = _restore_protected_segments(prose, protected).strip()
    if used:
        body = "\n".join([body, "", "## References", "", *_reference_lines(used)]).strip()
    return RenderedReport(markdown=body, citations=used)


def _reference_lines(citations: list[CitationEntry]) -> list[str]:
    def text(value: str) -> str:
        # A page title such as "std::vector<int>" would lose "<int>" as HTML.
        return " ".join(value.split()).replace("<", "\\<")

    lines: list[str] = []
    for entry in citations:
        url = (
            entry.url.strip()
            .replace(" ", "%20")
            .replace("(", "%28")
            .replace(")", "%29")
        )
        lines.append(
            f"- **[{entry.citation_id}] {text(entry.publisher)}** - "
            f'"{text(entry.title)}". [Source]({url}) '
            f"(accessed {entry.accessed_at})"
        )
    return lines


def _strip_provenance_columns(markdown: str, protected: Sequence[str] = ()) -> str:
    lines = markdown.splitlines()
    output: list[str] = []
    index = 0
    while index < len(lines):
        if not _is_table_row(lines[index]):
            output.append(lines[index])
            index += 1
            continue
        block_end = index
        while block_end < len(lines) and _is_table_row(lines[block_end]):
            block_end += 1
        output.extend(_rewrite_table(lines[index:block_end], protected))
        index = block_end
    return "\n".join(output)


def _is_table_row(line: str) -> bool:
    stripped = line.strip()
    return len(stripped) > 1 and stripped.startswith("|") and stripped.endswith("|")


def _split_row(line: str) -> list[str]:
    # Only the outer pipes come off: "||" at either end is an empty cell.
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip()[1:-1])]


def _rewrite_table(rows: list[str], protected: Sequence[str]) -> list[str]:
    if len(rows) < 2:
        return rows
    header = _split_row(rows[0])
    separator = _split_row(rows[1])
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
    body = [_split_row(row) for row in rows[2:]]
    if any(len(cells) != len(header) for cells in body):
        return rows

    marker_pattern = re.compile(rf"\[(?:{_MARKER_TOKEN}|\d+(?:\s*,\s*\d+)+)\]")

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


def _strip_references_section(markdown: str, protected: list[str]) -> str:
    heading_pattern = re.compile(
        r"^\s{0,3}(#{1,6}\s*)?(?:\*\*|__)?(?:key\s+)?"
        r"(?:references?|sources?|bibliography|citations?)\s*:?(?:\*\*|__)?\s*:?\s*$",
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
        # A bare heading sorts below every ATX level so any later heading
        # ends its block.
        level = len(match.group(1).strip()) if match.group(1) else 7
        block_end = _bibliography_end(lines, index, level, protected)
        if block_end is None:
            output.append(lines[index])
            index += 1
            continue
        index = block_end
    return "\n".join(output).strip()


def _bibliography_end(
    lines: list[str], start: int, level: int, protected: list[str]
) -> int | None:
    cursor = start + 1
    while cursor < len(lines) and not lines[cursor].strip():
        cursor += 1
    if cursor >= len(lines):
        return len(lines)
    # The trigger line is tested with protected segments resolved so a link
    # or code span inside an entry still reads as one.
    candidate = _restore_protected_segments(lines[cursor].strip(), protected)
    if not _looks_like_reference_entry(candidate):
        return None
    end = cursor + 1
    while end < len(lines):
        boundary = re.match(r"^\s{0,3}(#{1,6})\s+", lines[end])
        if boundary and len(boundary.group(1)) <= level:
            break
        if level == 7 and lines[end].strip():
            resolved = _restore_protected_segments(lines[end].strip(), protected)
            if not (
                _looks_like_reference_entry(resolved) or lines[end].startswith((" ", "\t"))
            ):
                break
        end += 1
    return end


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


def _strip_horizontal_rules(markdown: str) -> str:
    # Only blank-line-surrounded rules; a setext heading underline
    # ("Title\n---") has text directly above and must survive.
    return re.sub(
        r"(\n[ \t]*\n)[ ]{0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})(?:\n|$)",
        r"\1",
        markdown,
    )


def _extract_protected_segments(markdown: str) -> tuple[str, list[str]]:
    """Swaps fenced code, inline code and links for placeholders. Each keeps
    its segment's line position, so surrounding blank runs still collapse."""
    protected: list[str] = []

    def stash(segment: str) -> str:
        protected.append(segment)
        return _PROTECTED_TEMPLATE.format(len(protected) - 1)

    lines = markdown.splitlines(keepends=True)
    prose = {index for index, _ in outside_fences(lines)}
    chunks: list[str] = []
    for is_prose, group in groupby(range(len(lines)), prose.__contains__):
        if not is_prose:
            block = "".join(lines[index] for index in group)
            # The closing line break stays outside the placeholder so a table
            # or heading right after the fence stays at column 0.
            code = block.rstrip("\r\n")
            chunks.append(stash(code) + block[len(code) :])
            continue
        for index in group:
            line = lines[index]
            cursor = 0
            for start, end in code_and_link_spans(line):
                chunks += [line[cursor:start], stash(line[start:end])]
                cursor = end
            chunks.append(line[cursor:])
    return "".join(chunks), protected


def _restore_protected_segments(markdown: str, protected: list[str]) -> str:
    return _PROTECTED_INDEX.sub(lambda match: protected[int(match[1])], markdown)


def _normalize_citation_markers(markdown: str, citations: list[CitationEntry]) -> str:
    valid_numbers = {str(entry.citation_id) for entry in citations}

    def split_group(match: re.Match[str]) -> str:
        tokens = re.split(r"\s*,\s*", match.group(1))
        # A group splits only when every number is a live citation; a numeric
        # array or interval such as [0, 1] stays literal.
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
    # indentation. Matching a full adjacent cluster keeps the space before any
    # surviving marker in "word [99][1].". A range such as [2-4] or [2–4]
    # counts as one marker.
    cluster_pattern = re.compile(
        rf"(?<![ \t\u00a0])([ \t\u00a0]*)((?:\[(?:{_MARKER_TOKEN})\])+)"
    )
    token_pattern = re.compile(rf"\[({_MARKER_TOKEN})\]")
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
                # citation; a numeric interval such as [0–1] stays as printed,
                # as a group such as [0, 1] does.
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
    text = re.sub(r"(\[(\d+)\])(?:[ \t\u00a0]*\[\2\])+", r"[\2]", text)
    text = re.sub(r"(?<![ \t])[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _renumber_citations(
    body: str, citations: list[CitationEntry]
) -> tuple[str, list[CitationEntry]]:
    """Numbers the cited sources in order of first use and drops the others;
    a body that cites none keeps them all."""
    by_id = {entry.citation_id: entry for entry in citations}
    used = dict.fromkeys(int(number) for number in _NUMBER_MARKER.findall(body))
    ordered = [number for number in used if number in by_id] or sorted(by_id)
    new_ids = {old: new for new, old in enumerate(ordered, start=1)}
    body = _NUMBER_MARKER.sub(
        lambda match: f"[{new_ids.get(int(match[1]), match[1])}]", body
    )
    return body, [
        by_id[old].model_copy(update={"citation_id": new}) for old, new in new_ids.items()
    ]

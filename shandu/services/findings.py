from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal
from urllib.parse import urlsplit

from ..contracts import (
    Claim,
    EvidenceRecord,
    Finding,
    ResearchBrief,
    SubQuestionCoverage,
)
from .normalize import normalize_host

# A page at or above this credibility counts toward coverage; it admits
# technical references, journalism, and better, and keeps blogs, forums,
# and marketing out.
CREDIBLE = 0.6
# Two claims whose word sets overlap this much state the same fact.
_SAME_CLAIM_OVERLAP = 0.8
_WORD = re.compile(r"[^\W_]+(?:\.[0-9]+)?")
_SIGNED_NUMBER = re.compile(r"(?<![A-Za-z0-9_])[+-]?\d+(?:\.\d+)?%?")
# "n't" also comes with a typographic apostrophe (U+2019, U+02BC), as models
# and quoted pages often write it.
_NEGATION = re.compile(
    r"\b(?:no|not|never|none|neither|nor|without|cannot"
    r"|(?:can|don|doesn|didn|won|isn|aren|wasn|weren|hasn|haven|hadn|shouldn|wouldn|couldn)['\u2019\u02bc]t)\b",
    re.IGNORECASE,
)
# A shorter quote appears in almost any page, so it proves nothing.
_MIN_QUOTE_WORDS = 4
# Chinese, Japanese, Thai, Lao, Khmer, and Burmese put no spaces between
# words, so a quote in them is measured in characters, about two per word.
_UNSPACED_CHAR = re.compile(
    "[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
)
_MIN_UNSPACED_QUOTE_CHARS = 2 * _MIN_QUOTE_WORDS


def _long_enough(quote: str) -> bool:
    return (
        len(quote.split()) >= _MIN_QUOTE_WORDS
        or len(_UNSPACED_CHAR.findall(quote)) >= _MIN_UNSPACED_QUOTE_CHARS
    )


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def verified_claims(
    claims: Iterable[Claim], page_text: str, sub_question_count: int
) -> list[Claim]:
    """Keep claims whose quote appears verbatim in the text the model read.

    Matching ignores whitespace and case only, so a paraphrased quote fails,
    and a quote under four words (eight characters in a script written
    without spaces) is rejected. A sub-question index outside
    the brief is cleared, not trusted.
    """
    haystack = _normalize(page_text)
    kept: list[Claim] = []
    for claim in claims:
        quote = " ".join(claim.quote.split())
        if (
            not claim.statement.strip()
            or not _long_enough(quote)
            or _normalize(quote) not in haystack
        ):
            continue
        index = claim.sub_question
        kept.append(
            claim.model_copy(
                update={
                    "statement": claim.statement.strip(),
                    "quote": quote,
                    "sub_question": index
                    if index is not None and 1 <= index <= sub_question_count
                    else None,
                }
            )
        )
    return kept


def _same_wording(words: list[str], known: list[str]) -> bool:
    shared = set(words) & set(known)
    if len(shared) < _SAME_CLAIM_OVERLAP * len({*words, *known}) or not shared:
        return False
    # "A beats B" and "B beats A" share every word and say opposite things.
    return [word for word in words if word in shared] == [word for word in known if word in shared]


def build_findings(evidence: Iterable[EvidenceRecord]) -> list[Finding]:
    """Merge claims across pages into one finding per distinct statement."""
    findings: list[Finding] = []
    signatures: list[tuple[list[str], list[str], bool]] = []
    for record in evidence:
        confidence = record.credibility_score if record.credibility_score is not None else 0.4
        site = _site_key(record)
        for claim in record.claims:
            words = _WORD.findall(claim.statement.casefold())
            numbers = _SIGNED_NUMBER.findall(claim.statement)
            negated = bool(_NEGATION.search(claim.statement))
            match = next(
                (
                    index
                    for index, (known, known_numbers, known_negated) in enumerate(signatures)
                    if numbers == known_numbers
                    and negated == known_negated
                    and _same_wording(words, known)
                ),
                None,
            )
            if match is None:
                findings.append(Finding(statement=claim.statement))
                signatures.append((words, numbers, negated))
                match = len(findings) - 1
            finding = findings[match]
            if record.evidence_id not in finding.evidence_ids:
                finding.evidence_ids.append(record.evidence_id)
            if claim.quote not in finding.quotes:
                finding.quotes.append(claim.quote)
            if site and site not in finding.domains:
                finding.domains.append(site)
            if claim.sub_question is not None and claim.sub_question not in finding.sub_questions:
                finding.sub_questions.append(claim.sub_question)
            finding.confidence = max(finding.confidence, confidence)
    return findings


def _site_key(record: EvidenceRecord) -> str:
    for raw in (record.final_url, record.requested_url):
        try:
            host = normalize_host(urlsplit(raw or "").hostname or "")
        except ValueError:
            continue
        if host:
            return host
    if record.domain:
        return normalize_host(record.domain.split(":", 1)[0])
    return record.requested_url


# A country's second level, as in bbc.co.uk or abc.net.au, which belongs to
# no single organization.
_SECOND_LEVELS = frozenset({"ac", "co", "com", "edu", "go", "gov", "ne", "net", "or", "org"})
# Platforms whose subdomains are separate sites run by separate people.
_HOSTING_PLATFORMS = frozenset(
    {
        "blogspot.com",
        "github.io",
        "gitlab.io",
        "netlify.app",
        "pages.dev",
        "readthedocs.io",
        "substack.com",
        "vercel.app",
        "wordpress.com",
    }
)


def organization(site: str) -> str:
    """The registrable domain behind a host, so that one organization's
    subdomains (an article's PubMed abstract and its PMC full text, a site's
    mobile pages) count as one source."""
    site = site.rstrip(".")
    labels = site.split(".")
    if len(labels) <= 2 or all(label.isdigit() for label in labels):
        return site
    keep = 2
    if ".".join(labels[-2:]) in _HOSTING_PLATFORMS or (
        len(labels[-1]) == 2 and labels[-2] in _SECOND_LEVELS
    ):
        keep = 3
    return ".".join(labels[-keep:])


def coverage_matrix(
    brief: ResearchBrief, evidence: list[EvidenceRecord]
) -> list[SubQuestionCoverage]:
    """Rate each sub-question by how many independent credible sites support it."""
    findings = build_findings(evidence)
    credibility = {
        record.evidence_id: record.credibility_score or 0.0 for record in evidence
    }
    domains = {record.evidence_id: organization(_site_key(record)) for record in evidence}
    matrix: list[SubQuestionCoverage] = []
    for index, question in enumerate(brief.sub_questions, start=1):
        supporting = [finding for finding in findings if index in finding.sub_questions]
        credible_sites = {
            domains[evidence_id]
            for finding in supporting
            for evidence_id in finding.evidence_ids
            if credibility.get(evidence_id, 0.0) >= CREDIBLE
        }
        strength: Literal["none", "weak", "moderate", "strong"]
        if not supporting:
            strength = "none"
        elif not credible_sites:
            strength = "weak"
        elif len(credible_sites) == 1:
            strength = "moderate"
        else:
            strength = "strong"
        matrix.append(
            SubQuestionCoverage(
                index=index,
                question=question,
                strength=strength,
                findings=len(supporting),
                credible_sources=len(credible_sites),
            )
        )
    return matrix

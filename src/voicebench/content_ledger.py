"""Evidence-linked, deterministic sentence candidates and protected spans.

This is a transparent extraction aid, not a semantic atomizer. It records one
candidate proposition per detected sentence and labels uncertain attributes as
unknown rather than inferring facts the rules cannot support.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from datetime import date, datetime
from typing import Any


SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
CODE_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`")
QUOTE_RE = re.compile(r'"[^"\n]+"|“[^”\n]+”|‘[^’\n]+’')
DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?)\b",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])")
UNIT_RE = re.compile(
    r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?\s*"
    r"(%|percent(?:age)?|kilometers?|kilometres?|km|meters?|metres?|miles?|"
    r"kilograms?|kg|grams?|g|milligrams?|mg|liters?|litres?|ml|"
    r"bytes?|kilobytes?|kb|megabytes?|mb|gigabytes?|gb|terabytes?|tb|"
    r"seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|"
    r"degrees?\s*[CF]|°\s*[CF]|USD|dollars?)(?=$|[^\w])",
    re.IGNORECASE,
)
ENTITY_TOKEN = r"[A-Z][A-Za-z]*(?:['’][A-Za-z]+)*(?:-[A-Za-z]+)*"
ENTITY_RE = re.compile(rf"\b(?:{ENTITY_TOKEN}(?:\s+{ENTITY_TOKEN}){{0,3}}|[A-Z]{{2,}})\b")
MARKDOWN_RE = re.compile(r"(?m)^(?P<marker>#{1,6}(?=\s)|[ \t]*(?:[-*+]|\d+\.)(?=\s)|[ \t]*>|[ \t]*```[^\n]*)")
NEGATION_RE = re.compile(r"\b(?:not|never|no|none|neither|without|cannot|can't|can’t|don't|don’t|doesn't|doesn’t|isn't|isn’t|wasn't|wasn’t|won't|won’t|shouldn't|shouldn’t)\b", re.IGNORECASE)
HEDGE_RE = re.compile(r"\b(?:may|might|could|perhaps|probably|likely|possibly|seems?|appears?|suggests?|often|usually|generally|somewhat|approximately|about)\b", re.IGNORECASE)
QUANTIFIER_RE = re.compile(r"\b(?:all|every|each|any|some|few|many|none|several|most|always|never|at least|up to|no more than|more than)\b", re.IGNORECASE)
CAUSAL_RE = re.compile(r"\b(?:because|therefore|thus|hence|caus(?:e|es|ed|ing)|lead(?:s|ing)? to|led to|result(?:s|ed|ing) in|due to|as a result)\b", re.IGNORECASE)
ATTRIBUTION_RE = re.compile(r"\b(?:said|says|wrote|reported|according to|told|argued|noted)\b", re.IGNORECASE)
FIRST_PERSON_RE = re.compile(r"\b(?:I|we|my|our|me|us)\b", re.IGNORECASE)
TRAILING_URL_PUNCTUATION = ".,;:!?)]}”’"


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalize_date(value: str) -> str:
    """Normalize recognized dates without guessing ambiguous numeric formats."""
    compact = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).strip())
    formats = (
        "%Y-%m-%d",
        "%B %d, %Y",
        "%b %d, %Y",
        "%B %d %Y",
        "%b %d %Y",
    )
    for fmt in formats:
        try:
            return datetime.strptime(compact, fmt).date().isoformat()
        except ValueError:
            continue

    # A day and month without a year are safe to normalize across month names,
    # but remain distinct from any year-qualified date.
    for fmt in ("%B %d", "%b %d"):
        try:
            parsed = datetime.strptime(compact, fmt).date()
            return f"--{parsed.month:02d}-{parsed.day:02d}"
        except ValueError:
            continue

    slash_match = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", compact)
    if slash_match:
        first, second, year = (int(part) for part in slash_match.groups())
        if first > 12 and second <= 12:  # unambiguous day/month/year
            try:
                return date(year, second, first).isoformat()
            except ValueError:
                pass
        elif second > 12 and first <= 12:  # unambiguous month/day/year
            try:
                return date(year, first, second).isoformat()
            except ValueError:
                pass

    # For ambiguous or unsupported formats, retain a conservative normalized
    # surface form. A possible mismatch is safer than assuming a locale.
    return compact.casefold()


def _normalize(kind: str, value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip()
    if kind == "url":
        normalized = normalized.rstrip(TRAILING_URL_PUNCTUATION)
    if kind == "number":
        normalized = re.sub(r"(?<=\d),(?=\d)", "", normalized)
    if kind == "date":
        return _normalize_date(normalized)
    if kind in {"unit", "entity"}:
        normalized = normalized.casefold()
    return normalized


def sentence_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    start = 0
    for boundary in SENTENCE_BOUNDARY.finditer(text):
        end = boundary.start()
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            spans.append((start, end, text[start:end]))
        start = boundary.end()
    end = len(text)
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        spans.append((start, end, text[start:end]))
    return spans


def _sentence_index_for_offset(sentences: list[tuple[int, int, str]], offset: int) -> int | None:
    for index, (start, end, _) in enumerate(sentences):
        if start <= offset < end:
            return index + 1
    return None


def _proposition(sentence_index: int, start: int, end: int, sentence: str, source_hash: str) -> dict[str, Any]:
    lower = sentence.casefold()
    hedges = sorted({match.group(0).casefold() for match in HEDGE_RE.finditer(sentence)})
    quantifiers = sorted({match.group(0).casefold() for match in QUANTIFIER_RE.finditer(sentence)})
    causal_links = sorted({match.group(0).casefold() for match in CAUSAL_RE.finditer(sentence)})
    if sentence.rstrip().endswith("?"):
        modality = "unknown"
    elif re.search(r"\b(?:must|required|need to|have to|should)\b", lower):
        modality = "required"
    elif re.search(r"\b(?:permitted|allowed to)\b", lower):
        modality = "permitted"
    elif re.search(r"\b(?:likely|probably)\b", lower):
        modality = "likely"
    elif re.search(r"\b(?:may|might|could|possibly|perhaps|seems?|appears?)\b", lower):
        modality = "possible"
    else:
        modality = "asserted"
    polarity = "negative" if NEGATION_RE.search(sentence) else ("uncertain" if hedges else "positive")
    stance = "question" if sentence.rstrip().endswith("?") else ("first_person" if FIRST_PERSON_RE.search(sentence) else "unspecified")
    attribution = "attributed" if ATTRIBUTION_RE.search(sentence) else "unspecified"
    return {
        "proposition_id": f"p-{source_hash[:12]}-{sentence_index + 1:04d}",
        "text": sentence,
        "polarity": polarity,
        "modality": modality,
        "hedges": hedges,
        "quantifiers": quantifiers,
        "causal_links": causal_links,
        "stance": stance,
        "attribution": attribution,
        "sentence_index": sentence_index,
        "evidence": {
            "char_start": start,
            "char_end": end,
            "quote_sha256": _sha256(sentence),
        },
    }


def build_content_ledger(source: str, ledger_id: str | None = None) -> dict[str, Any]:
    """Create a reproducible ledger with sentence candidates and evidence spans."""
    source_hash = _sha256(source)
    sentences = sentence_spans(source)
    propositions = [
        _proposition(index, start, end, sentence, source_hash)
        for index, (start, end, sentence) in enumerate(sentences)
    ]
    protected: list[dict[str, Any]] = []

    def collect(
        pattern: re.Pattern[str],
        kind: str,
        must_preserve: bool,
        *,
        excluded: tuple[tuple[int, int], ...] | list[tuple[int, int]] = (),
    ) -> None:
        for match in pattern.finditer(source):
            start, end = match.span()
            if kind == "unit" and match.lastindex:
                start, end = match.span(1)
            if any(start < excluded_end and end > excluded_start for excluded_start, excluded_end in excluded):
                continue
            text = match.group(1) if kind == "unit" and match.lastindex else match.group(0)
            if kind == "url":
                text = text.rstrip(TRAILING_URL_PUNCTUATION)
                end = start + len(text)
            if not text:
                continue
            protected.append({
                "kind": kind,
                "text": text,
                "normalized_value": _normalize(kind, text),
                "char_start": start,
                "char_end": end,
                "must_preserve": must_preserve,
            })

    date_matches = list(DATE_RE.finditer(source))
    date_ranges = [match.span() for match in date_matches]
    collect(DATE_RE, "date", True)
    collect(URL_RE, "url", True)
    collect(CODE_RE, "code", True)
    collect(QUOTE_RE, "quote", True)
    collect(NUMBER_RE, "number", True, excluded=date_ranges)
    collect(UNIT_RE, "unit", True)
    for match in ENTITY_RE.finditer(source):
        start, end = match.span()
        text = match.group(0)
        sentence_start = max(source.rfind(".", 0, start), source.rfind("!", 0, start), source.rfind("?", 0, start), source.rfind("\n", 0, start)) + 1
        at_sentence_start = not source[sentence_start:start].strip()
        if at_sentence_start and len(text.split()) == 1:
            continue
        if any(start < date_end and end > date_start for date_start, date_end in date_ranges):
            continue
        protected.append({
            "kind": "entity",
            "text": text,
            "normalized_value": _normalize("entity", text),
            "char_start": start,
            "char_end": end,
            "must_preserve": False,
        })
    collect(MARKDOWN_RE, "markdown", True)
    protected.sort(key=lambda span: (span["char_start"], span["char_end"], span["kind"]))

    markdown_structure = []
    for match in MARKDOWN_RE.finditer(source):
        marker = match.group("marker").strip()
        if marker.startswith("#"):
            markdown_structure.append(f"heading:{marker}")
        elif marker.startswith(">"):
            markdown_structure.append("blockquote:>")
        elif marker.startswith("```"):
            markdown_structure.append("fence:" + marker)
        else:
            markdown_structure.append("list:" + marker)

    return {
        "schema_version": "1.0.0",
        "ledger_id": ledger_id or f"ledger-{source_hash[:24]}",
        "source_sha256": source_hash,
        "propositions": propositions,
        "protected_spans": protected,
        "markdown_structure": markdown_structure,
    }


def check_protected_span_preservation(ledger: dict[str, Any], rewrite: str) -> list[dict[str, Any]]:
    """Flag source spans that are absent from the rewrite; never claims semantics."""
    rewrite_spans = build_content_ledger(rewrite)["protected_spans"]
    available = Counter(
        (span["kind"], span["normalized_value"])
        for span in rewrite_spans
    )
    sentence_spans = [
        (item["evidence"]["char_start"], item["evidence"]["char_end"], item["text"])
        for item in ledger["propositions"]
    ]
    findings = []
    for span in ledger["protected_spans"]:
        if not span["must_preserve"]:
            continue
        key = (span["kind"], span["normalized_value"])
        if available[key] > 0:
            available[key] -= 1
            continue
        findings.append({
            "severity": "major",
            "category": f"Protected {span['kind']} missing or changed",
            "source_evidence": span["text"],
            "explanation": "A protected source span did not appear with the same normalized value in the rewrite. Review it manually; this check is literal, not semantic.",
            "source_sentence": _sentence_index_for_offset(sentence_spans, span["char_start"]),
            "rewrite_sentence": None,
        })
    return findings

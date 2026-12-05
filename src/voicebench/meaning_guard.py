"""Conservative, deterministic checks for high-risk literal changes.

This is a review aid, not an independent meaning verifier. A clean result must
remain UNVERIFIED until calibrated semantic verification is available.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any


URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
NUMBER_RE = re.compile(r"(?<![\w])[-+]?\d+(?:[,.]\d+)*(?:\.\d+)?%?(?![\w])")
NUMBER_UNIT_RE = re.compile(
    r"(?<![\w])([-+]?\d+(?:[,.]\d+)*(?:\.\d+)?)\s*"
    r"(%|percent(?:age)?|kilometers?|kilometres?|km|meters?|metres?|miles?|"
    r"kilograms?|kg|grams?|g|milligrams?|mg|liters?|litres?|l|ml|"
    r"seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|"
    r"degrees?\s*[CF]|°\s*[CF]|USD|dollars?)\b",
    re.IGNORECASE,
)
CODE_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`")
QUOTE_RE = re.compile(r'"[^"\n]+"|“[^”\n]+”|‘[^’\n]+’')
NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|neither|without|cannot|can't|can’t|"
    r"don't|don’t|doesn't|doesn’t|isn't|isn’t|wasn't|wasn’t|"
    r"weren't|weren’t|won't|won’t|shouldn't|shouldn’t|wouldn't|wouldn’t)\b",
    re.IGNORECASE,
)
MODALITY_RE = re.compile(
    r"\b(?:must|should|may|might|can|could|will|would|shall|"
    r"possibly|probably|likely|unlikely|perhaps)\b",
    re.IGNORECASE,
)
QUANTIFIER_RE = re.compile(
    r"\b(?:all|every|each|any|some|few|many|none|several|most|"
    r"at least|up to|no more than|more than)\b",
    re.IGNORECASE,
)
TRAILING_URL_PUNCTUATION = ".,;:!?)]}”’"


def _normalized(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold().strip()


def _counter(pattern: re.Pattern[str], text: str, normalize: bool = True) -> Counter[str]:
    values = pattern.findall(text)
    return Counter(_normalized(value) if normalize else value for value in values)


def _urls(text: str) -> Counter[str]:
    values = [match.rstrip(TRAILING_URL_PUNCTUATION) for match in URL_RE.findall(text)]
    return Counter(_normalized(value) for value in values)


def _number_units(text: str) -> Counter[str]:
    return Counter(f"{_normalized(number)}|{_normalized(unit)}" for number, unit in NUMBER_UNIT_RE.findall(text))


def _mismatch(category: str, source: str, rewrite: str, explanation: str) -> dict[str, str]:
    return {
        "severity": "major",
        "category": category,
        "source_evidence": source[:160],
        "rewrite_evidence": rewrite[:160],
        "explanation": explanation,
    }


def deterministic_meaning_checks(source: str, rewrite: str) -> list[dict[str, str]]:
    """Return conservative review findings for high-risk literals and operators."""
    findings: list[dict[str, str]] = []

    checks: tuple[tuple[str, Counter[str], Counter[str], str], ...] = (
        (
            "URL",
            _urls(source),
            _urls(rewrite),
            "A URL in the source is missing or changed in the rewrite.",
        ),
        (
            "Number",
            _counter(NUMBER_RE, source),
            _counter(NUMBER_RE, rewrite),
            "A numeric value in the source is missing or changed in the rewrite.",
        ),
        (
            "Number or unit",
            _number_units(source),
            _number_units(rewrite),
            "A number and its unit may have changed.",
        ),
        (
            "Quoted text",
            _counter(QUOTE_RE, source, normalize=False),
            _counter(QUOTE_RE, rewrite, normalize=False),
            "Quoted text in the source is missing or changed.",
        ),
        (
            "Code",
            _counter(CODE_RE, source, normalize=False),
            _counter(CODE_RE, rewrite, normalize=False),
            "A code span in the source is missing or changed.",
        ),
        (
            "Negation",
            _counter(NEGATION_RE, source),
            _counter(NEGATION_RE, rewrite),
            "Negation wording differs; check that the statement's polarity is preserved.",
        ),
        (
            "Modality",
            _counter(MODALITY_RE, source),
            _counter(MODALITY_RE, rewrite),
            "A modal or uncertainty marker differs; check the strength of the claim.",
        ),
        (
            "Quantifier",
            _counter(QUANTIFIER_RE, source),
            _counter(QUANTIFIER_RE, rewrite),
            "A quantity or scope word differs; check that the claim's scope is preserved.",
        ),
    )
    for category, source_values, output_values, explanation in checks:
        if source_values == output_values:
            continue
        source_only = list((source_values - output_values).elements())
        output_only = list((output_values - source_values).elements())
        findings.append(
            _mismatch(
                category,
                ", ".join(source_only) or "No source token",
                ", ".join(output_only) or "No rewrite token",
                explanation,
            )
        )
    return findings


def output_status_for_checks(
    same_model_status: str,
    deterministic_findings: list[dict[str, Any]],
) -> str:
    """Only a future independent verifier with a passing red-team gate may verify."""
    if same_model_status == "review" or deterministic_findings:
        return "FLAGGED"
    return "UNVERIFIED"

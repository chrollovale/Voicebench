"""Conservative deterministic and lexical checks for high-risk meaning changes.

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
ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}|[A-Z]{2,})\b")
CAUSE_RE = re.compile(
    r"(?P<cause>\b[A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,3})\s+"
    r"(?P<verb>causes?|caused|leads? to|led to|results? in|resulted in)\s+"
    r"(?P<effect>[A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,3})",
    re.IGNORECASE,
)
SENTENCE_RE = re.compile(r"(?<=[.!?])(?:[\"'’”)]*)\s+(?=[A-Z0-9])")
WORD_RE = re.compile(r"[\w'-]+", re.UNICODE)
CONTENT_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
    "from", "has", "have", "he", "her", "his", "i", "in", "into", "is", "it",
    "its", "of", "on", "or", "our", "she", "that", "the", "their", "them",
    "there", "they", "this", "to", "was", "we", "were", "when", "which", "who",
    "will", "with", "you", "your",
}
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


def _entities(text: str) -> Counter[str]:
    return Counter(_normalized(value) for value in ENTITY_RE.findall(text))


def _negations(text: str) -> Counter[str]:
    return Counter({"negation": len(NEGATION_RE.findall(text))})


def _quantifiers(text: str) -> Counter[str]:
    canonical = []
    for value in QUANTIFIER_RE.findall(text):
        normalized = _normalized(value)
        if normalized in {"few", "a few", "several", "some", "many"}:
            canonical.append("partial_quantifier")
        elif normalized in {"all", "every", "each", "most"}:
            canonical.append("broad_quantifier")
        elif normalized == "none":
            canonical.append("zero_quantifier")
        else:
            canonical.append(normalized)
    return Counter(canonical)


def _causal_relations(text: str) -> set[tuple[str, str]]:
    def normalize_argument(value: str) -> str:
        words = [word.casefold() for word in WORD_RE.findall(value)]
        return " ".join(word for word in words if word not in {"a", "an", "the"})

    return {
        (normalize_argument(match.group("cause")), normalize_argument(match.group("effect")))
        for match in CAUSE_RE.finditer(text)
    }


def _content_sentences(text: str) -> list[set[str]]:
    sentences = [part.strip() for part in SENTENCE_RE.split(text) if part.strip()]
    return [
        {word.casefold() for word in WORD_RE.findall(sentence)} - CONTENT_STOPWORDS
        for sentence in sentences
    ]


def _unmatched_claims(source: str, rewrite: str) -> tuple[bool, bool]:
    source_sentences = [tokens for tokens in _content_sentences(source) if tokens]
    rewrite_sentences = [tokens for tokens in _content_sentences(rewrite) if tokens]
    dropped = any(
        not any(source_tokens & rewrite_tokens for rewrite_tokens in rewrite_sentences)
        for source_tokens in source_sentences
    )
    added = any(
        not any(rewrite_tokens & source_tokens for source_tokens in source_sentences)
        for rewrite_tokens in rewrite_sentences
    )
    return dropped, added


def _mismatch(category: str, source: str, rewrite: str, explanation: str) -> dict[str, str]:
    return {
        "severity": "major",
        "category": category,
        "source_evidence": source[:160],
        "rewrite_evidence": rewrite[:160],
        "explanation": explanation,
    }


def deterministic_meaning_checks(source: str, rewrite: str) -> list[dict[str, str]]:
    """Return review findings from literal checks and shallow lexical heuristics."""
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
            "Entity",
            _entities(source),
            _entities(rewrite),
            "A capitalized entity span differs; verify the name or organization against the source.",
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
            _negations(source),
            _negations(rewrite),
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
            _quantifiers(source),
            _quantifiers(rewrite),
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

    source_causes = _causal_relations(source)
    rewrite_causes = _causal_relations(rewrite)
    if any((effect, cause) in rewrite_causes for cause, effect in source_causes):
        findings.append(
            _mismatch(
                "Causal relation",
                ", ".join(f"{cause} -> {effect}" for cause, effect in sorted(source_causes)),
                ", ".join(f"{cause} -> {effect}" for cause, effect in sorted(rewrite_causes)),
                "The rewrite may reverse a cause/effect relation.",
            )
        )

    dropped, added = _unmatched_claims(source, rewrite)
    if dropped:
        findings.append(
            _mismatch(
                "Proposition coverage",
                "A source sentence has no shared content words with the rewrite.",
                "No lexically overlapping sentence was found.",
                "A source proposition may have been omitted; the lexical check cannot identify paraphrased equivalents.",
            )
        )
    if added:
        findings.append(
            _mismatch(
                "Added claim",
                "No source sentence matched the added wording.",
                "A rewrite sentence has no shared content words with the source.",
                "The rewrite may contain a new claim; inspect it against the source.",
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

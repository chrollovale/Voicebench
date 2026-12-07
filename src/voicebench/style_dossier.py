"""Evidence-linked observations about writing mechanics.

The dossier intentionally avoids identity, demographic, biographical, and
topic-derived claims. Its confidence values are descriptive recurrence rates,
not calibrated probabilities. It is constructed in memory for each rewrite.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
import uuid
from datetime import datetime, timezone
from statistics import median
from typing import Any

from .content_ledger import build_content_ledger


WORD_RE = re.compile(r"\b[\w’'-]+\b", re.UNICODE)
FEATURES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("first_person_reference", "pragmatics", re.compile(r"\b(?:I|we|my|our|me|us)\b", re.IGNORECASE)),
    ("contractions", "lexical", re.compile(r"\b[\w]+['’][\w]+\b", re.UNICODE)),
    ("parenthetical_asides", "punctuation_typography", re.compile(r"\([^()\n]{1,160}\)")),
    ("direct_questions", "discourse", re.compile(r"\?")),
    ("em_dash", "punctuation_typography", re.compile(r"—")),
    ("ellipsis", "punctuation_typography", re.compile(r"(?:…|\.{3,})")),
    ("semicolons", "punctuation_typography", re.compile(r";")),
    ("opening_conjunction", "discourse", re.compile(r"^\s*(?:And|But|So|Yet)\b", re.IGNORECASE)),
    ("hedging_language", "pragmatics", re.compile(r"\b(?:may|might|perhaps|probably|likely|possibly|seems?|appears?|suggests?|usually|often)\b", re.IGNORECASE)),
    ("example_markers", "discourse", re.compile(r"\b(?:for example|for instance|e\.g\.|such as)\b", re.IGNORECASE)),
)
QUIRK_FEATURES = {
    "parenthetical_asides",
    "em_dash",
    "ellipsis",
    "semicolons",
    "opening_conjunction",
}
SCRIPT_MARKERS = {
    "LATIN": "Latin",
    "CYRILLIC": "Cyrillic",
    "GREEK": "Greek",
    "ARABIC": "Arabic",
    "DEVANAGARI": "Devanagari",
    "HEBREW": "Hebrew",
    "HIRAGANA": "Hiragana",
    "KATAKANA": "Katakana",
    "CJK UNIFIED IDEOGRAPH": "Han",
    "HANGUL": "Hangul",
}


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _words(text: str) -> list[str]:
    return [match.group(0) for match in WORD_RE.finditer(text)]


def _sample_evidence(sample_id: str, text: str, start: int, end: int) -> dict[str, Any]:
    quote = text[start:end]
    return {
        "sample_id": sample_id,
        "char_start": start,
        "char_end": end,
        "quote_sha256": _sha256(quote),
    }


def classify_rhetorical_roles(sentence: str, index: int, count: int) -> set[str]:
    """Return coarse, observable rhetorical roles without inferring topic."""
    lower = sentence.casefold()
    roles: set[str] = set()
    if index == 0:
        roles.add("opening")
    if index == count - 1:
        roles.add("closing")
    if sentence.rstrip().endswith("?"):
        roles.add("question")
    if re.search(r"\b(?:but|however|yet|although|though|whereas)\b", lower):
        roles.add("contrast")
    if re.search(r"\b(?:because|therefore|thus|hence|for example|for instance|such as)\b", lower):
        roles.add("explanation_or_example")
    if re.search(r"\b(?:I|we|my|our)\b", sentence, re.IGNORECASE) and re.search(
        r"\b(?:think|felt|feel|noticed|remember|learned|realized|believe|wonder)\b", lower
    ):
        roles.add("personal_reflection")
    return roles or {"unclassified"}


def _beta_interval(successes: float, failures: float) -> tuple[float, float, float]:
    """Approximate equal-tailed Beta(1+s, 1+f) interval by a dense grid."""
    alpha = 1 + successes
    beta = 1 + failures
    steps = 4096
    log_norm = math.lgamma(alpha + beta) - math.lgamma(alpha) - math.lgamma(beta)
    log_weights = []
    for index in range(steps + 1):
        x = (index + 0.5) / (steps + 1)
        log_weights.append(log_norm + (alpha - 1) * math.log(x) + (beta - 1) * math.log1p(-x))
    maximum = max(log_weights)
    weights = [math.exp(value - maximum) for value in log_weights]
    total = sum(weights)

    def quantile(probability: float) -> float:
        target = total * probability
        cumulative = 0.0
        for index, weight in enumerate(weights):
            cumulative += weight
            if cumulative >= target:
                return (index + 0.5) / (steps + 1)
        return steps / (steps + 1)

    return quantile(0.025), quantile(0.975), alpha / (alpha + beta)


def _sentence_chunk_ranges(sample: str, sentences: list[dict[str, Any]], chunk_size: int = 4) -> list[tuple[int, int]]:
    """Group sentence spans into bounded, non-independent pseudo-observations."""
    if not sentences:
        return [(0, len(sample))]
    spans = [
        (sentence["evidence"]["char_start"], sentence["evidence"]["char_end"])
        for sentence in sentences
    ]
    return [
        (spans[start][0], spans[min(start + chunk_size, len(spans)) - 1][1])
        for start in range(0, len(spans), chunk_size)
    ]


def _script_names(samples: list[str]) -> list[str]:
    counts: dict[str, int] = {}
    for sample in samples:
        for character in sample:
            name = unicodedata.name(character, "")
            for marker, script in SCRIPT_MARKERS.items():
                if marker in name:
                    counts[script] = counts.get(script, 0) + 1
                    break
    if not counts:
        return ["Unknown"]
    return [script for script, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def _summary(values: list[int | float]) -> dict[str, float]:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(sum(ordered) / len(ordered), 4),
        "median": round(float(median(ordered)), 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
    }


def build_style_dossier(
    samples: list[str],
    scope: str,
    *,
    profile_id: str | None = None,
) -> dict[str, Any]:
    """Build a compact, evidence-linked style profile without saving text."""
    if not samples or any(not sample.strip() for sample in samples):
        raise ValueError("A style dossier needs non-empty writing samples.")
    scope_basis = {
        "My own writing": "own_writing",
        "Explicitly consented writing": "explicit_permission",
        "Fictional voice": "fictional_voice",
    }.get(scope)
    if scope_basis is None:
        raise ValueError("The voice scope is not supported.")

    sample_ids = [f"sample-{index + 1}" for index in range(len(samples))]
    cluster_by_text: dict[str, str] = {}
    cluster_ids = []
    for sample in samples:
        canonical = re.sub(r"\s+", " ", sample).strip().casefold()
        if canonical not in cluster_by_text:
            cluster_by_text[canonical] = f"source-{len(cluster_by_text) + 1}"
        cluster_ids.append(cluster_by_text[canonical])
    independent_count = len(set(cluster_ids))
    sentence_lengths: list[int] = []
    paragraph_lengths: list[int] = []
    punctuation_rates: list[float] = []
    distribution_evidence: list[dict[str, Any]] = []
    occurrence_by_feature: dict[str, list[dict[str, Any]]] = {key: [] for key, _, _ in FEATURES}
    cluster_presence: dict[str, set[str]] = {key: set() for key, _, _ in FEATURES}
    feature_roles: dict[str, set[str]] = {key: set() for key, _, _ in FEATURES}
    quirk_observations: dict[str, list[dict[str, Any]]] = {key: [] for key in QUIRK_FEATURES}

    analyzed_clusters: set[str] = set()
    for sample_index, (sample_id, cluster_id, sample) in enumerate(zip(sample_ids, cluster_ids, samples)):
        if cluster_id in analyzed_clusters:
            continue
        analyzed_clusters.add(cluster_id)
        ledger = build_content_ledger(sample)
        sentences = ledger["propositions"]
        low_k = independent_count <= 3
        chunk_ranges = _sentence_chunk_ranges(sample, sentences) if low_k else [(0, len(sample))]
        chunk_weight = min(0.25, 0.5 / len(chunk_ranges)) if low_k else 1.0
        for chunk_index, (chunk_start, chunk_end) in enumerate(chunk_ranges):
            weight = chunk_weight
            chunk_text = sample[chunk_start:chunk_end]
            for feature_id in QUIRK_FEATURES:
                pattern = next(pattern for key, _, pattern in FEATURES if key == feature_id)
                # An opening conjunction is evidence only at the actual sample start.
                present = bool(pattern.search(chunk_text)) and (feature_id != "opening_conjunction" or chunk_start == 0)
                quirk_observations[feature_id].append({
                    "cluster_id": cluster_id,
                    "weight": weight,
                    "present": present,
                })
        for sentence in sentences:
            sentence_lengths.append(len(_words(sentence["text"])))
        paragraphs = [paragraph for paragraph in re.split(r"\n\s*\n", sample) if paragraph.strip()]
        paragraph_lengths.extend(len(_words(paragraph)) for paragraph in paragraphs)
        words = _words(sample)
        punctuation_rates.append(round(sum(unicodedata.category(char).startswith("P") for char in sample) * 1000 / max(1, len(words)), 4))
        distribution_evidence.append(_sample_evidence(sample_id, sample, 0, len(sample)))

        sentence_roles = {
            sentence["sentence_index"]: classify_rhetorical_roles(sentence["text"], index, len(sentences))
            for index, sentence in enumerate(sentences)
        }
        for feature_id, _, pattern in FEATURES:
            matches: list[tuple[int, int]] = []
            if feature_id == "direct_questions":
                matches.extend(
                    (sentence["evidence"]["char_start"], sentence["evidence"]["char_end"])
                    for sentence in sentences
                    if sentence["text"].rstrip().endswith("?")
                )
            else:
                matches.extend(match.span() for match in pattern.finditer(sample))
            if not matches:
                continue
            cluster_presence[feature_id].add(cluster_id)
            for start, end in matches[:12]:
                sentence_index = next(
                    (
                        sentence["sentence_index"]
                        for sentence in sentences
                        if sentence["evidence"]["char_start"] <= start < sentence["evidence"]["char_end"]
                    ),
                    None,
                )
                roles = sentence_roles.get(sentence_index, {"unclassified"})
                feature_roles[feature_id].update(roles)
                occurrence_by_feature[feature_id].append({
                    "sample_index": sample_index,
                    "cluster_id": cluster_id,
                    "evidence": _sample_evidence(sample_id, sample, start, end),
                    "roles": roles,
                })

    sample_count = len(samples)
    traits = []
    for feature_id, category, _ in FEATURES:
        clusters = sorted(cluster_presence[feature_id])
        if not clusters:
            continue
        rate = len(clusters) / independent_count
        supported = independent_count >= 4 and len(clusters) >= 3 and rate >= 0.25
        traits.append({
            "trait_id": feature_id,
            "category": category,
            "description": f"Observed in {len(clusters)} of {independent_count} independent source clusters ({rate:.0%}).",
            "status": "supported" if supported else "tentative",
            "confidence": round(rate, 4),
            "scope": ["observed_sentences"],
            "evidence": [
                item["evidence"]
                for item in occurrence_by_feature[feature_id]
                if item["cluster_id"] in clusters
            ][:6],
        })

    distributions = [
        {
            "feature": "sentence_length_words",
            "unit": "words per sentence",
            "summary": _summary(sentence_lengths),
            "confidence": 1.0,
            "evidence": distribution_evidence,
        },
        {
            "feature": "paragraph_length_words",
            "unit": "words per paragraph",
            "summary": _summary(paragraph_lengths),
            "confidence": 1.0,
            "evidence": distribution_evidence,
        },
        {
            "feature": "punctuation_per_1000_words",
            "unit": "punctuation marks per 1000 words, by sample",
            "summary": _summary(punctuation_rates),
            "confidence": 1.0,
            "evidence": distribution_evidence,
        },
    ]

    quirk_traits = []
    for feature_id in sorted(QUIRK_FEATURES):
        observations = quirk_observations[feature_id]
        clusters = {
            item["cluster_id"]
            for item in observations
            if item["present"]
        }
        if not clusters:
            continue
        weighted_successes = sum(item["weight"] for item in observations if item["present"])
        effective_observations = sum(item["weight"] for item in observations)
        weighted_failures = effective_observations - weighted_successes
        observed_rate = weighted_successes / max(effective_observations, 1e-9)
        successes = len(clusters)
        failures = independent_count - successes
        interval_successes = weighted_successes if independent_count <= 3 else float(successes)
        interval_failures = weighted_failures if independent_count <= 3 else float(failures)
        lower, upper, posterior_mean = _beta_interval(interval_successes, interval_failures)
        if independent_count <= 3:
            application_cap = min(posterior_mean, observed_rate) * 0.5
        elif successes >= 2:
            application_cap = posterior_mean
        else:
            application_cap = 0.0
        quirk_traits.append({
            "trait_id": feature_id,
            "observed_rate": round(observed_rate, 4),
            "interval": [round(lower, 4), round(upper, 4)],
            "effective_observations": round(effective_observations, 4),
            "source_cluster_ids": sorted(clusters),
            "application_rate_cap": round(application_cap, 4),
            "rhetorical_roles": sorted(feature_roles[feature_id]) or ["unclassified"],
        })

    return {
        "schema_version": "1.0.0",
        "profile_id": profile_id or f"profile-{uuid.uuid4().hex[:16]}",
        "consent": {
            "basis": scope_basis,
            "attested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scope": scope,
            "ui_disclosure": "Recorded attestation; ownership or permission is not independently verified.",
        },
        "language": {
            "primary": ["und"],
            "script": _script_names(samples),
            "transliteration_patterns": [],
            "code_mixing_pairs": [],
        },
        "sample_set": {
            "sample_count": sample_count,
            "sample_ids": sample_ids,
            "source_clusters": cluster_ids,
            "genre_coverage": ["unknown"],
        },
        "traits": traits,
        "distributions": distributions,
        "context_offsets": [],
        "quirk_policy": {
            "policy_id": "k_dependent",
            "k": independent_count,
            "traits": quirk_traits,
        },
    }


def compact_style_dossier_for_prompt(dossier: dict[str, Any]) -> dict[str, Any]:
    """Keep style signals and a few evidence pointers while limiting prompt size."""
    sample_set = dossier.get("sample_set", {})
    language = dossier.get("language", {})

    def prompt_evidence(refs: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        return [
            {
                "sample_id": item.get("sample_id"),
                "char_start": item.get("char_start"),
                "char_end": item.get("char_end"),
            }
            for item in refs[:limit]
        ]

    return {
        "schema_version": dossier.get("schema_version"),
        "profile_id": dossier.get("profile_id"),
        "language": {
            "primary": language.get("primary", []),
            "script": language.get("script", []),
            "transliteration_patterns": language.get("transliteration_patterns", []),
            "code_mixing_pairs": language.get("code_mixing_pairs", []),
        },
        "sample_set": {
            "sample_count": sample_set.get("sample_count", 0),
            "independent_source_cluster_count": len(set(sample_set.get("source_clusters", []))),
        },
        "traits": [
            {
                "trait_id": trait.get("trait_id"),
                "category": trait.get("category"),
                "description": trait.get("description"),
                "status": trait.get("status"),
                "confidence": trait.get("confidence"),
                "scope": trait.get("scope", []),
                "evidence": prompt_evidence(trait.get("evidence", []), 1),
            }
            for trait in dossier.get("traits", [])
        ],
        "distributions": [
            {
                "feature": distribution.get("feature"),
                "unit": distribution.get("unit"),
                "summary": distribution.get("summary", {}),
                "confidence": distribution.get("confidence"),
                "evidence": prompt_evidence(distribution.get("evidence", []), 1),
            }
            for distribution in dossier.get("distributions", [])
        ],
        "context_offsets": dossier.get("context_offsets", []),
        "quirk_policy": dossier.get("quirk_policy", {"policy_id": "k_dependent", "k": 0, "traits": []}),
    }

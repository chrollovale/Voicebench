"""Topic-blind, local retrieval of profile examples by rhetorical role.

The numeric vector contains only surface mechanics. It deliberately excludes
semantic token or topic features so topical overlap cannot dominate retrieval.
Scores are ranking signals, not calibrated probabilities.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from typing import Any

import numpy as np

from .content_ledger import build_content_ledger
from .style_dossier import classify_rhetorical_roles


WORD_RE = re.compile(r"\b[\w’'-]+\b", re.UNICODE)
FIRST_PERSON_RE = re.compile(r"\b(?:I|we|my|our|me|us)\b", re.IGNORECASE)
CONTRACTION_RE = re.compile(r"\b[\w]+['’][\w]+\b", re.UNICODE)
HEDGE_RE = re.compile(r"\b(?:may|might|perhaps|probably|likely|possibly|seems?|appears?|usually|often)\b", re.IGNORECASE)
ROLE_ORDER = (
    "question",
    "contrast",
    "explanation_or_example",
    "personal_reflection",
    "opening",
    "closing",
    "unclassified",
)


def _cluster_key(sample: str) -> str:
    canonical = re.sub(r"\s+", " ", sample).strip().casefold()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _style_vector(sentence: str) -> np.ndarray:
    words = WORD_RE.findall(sentence)
    denominator = max(1, len(words))
    punctuation = sum(1 for char in sentence if char in ",;:!?—–…()")
    comma = sentence.count(",")
    semicolon = sentence.count(";")
    dash = sentence.count("—") + sentence.count("–")
    ellipsis = sentence.count("…") + len(re.findall(r"\.{3,}", sentence))
    parentheses = int("(" in sentence and ")" in sentence)
    first_person = len(FIRST_PERSON_RE.findall(sentence))
    contractions = len(CONTRACTION_RE.findall(sentence))
    hedges = len(HEDGE_RE.findall(sentence))
    return np.asarray(
        [
            min(math.log1p(len(words)) / math.log(41), 1.0),
            min(punctuation / denominator * 4.0, 1.0),
            min(comma / denominator * 4.0, 1.0),
            min(semicolon / denominator * 8.0, 1.0),
            min(dash / denominator * 8.0, 1.0),
            min(ellipsis / denominator * 8.0, 1.0),
            float(parentheses),
            min(first_person / denominator * 4.0, 1.0),
            min(contractions / denominator * 4.0, 1.0),
            min(hedges / denominator * 4.0, 1.0),
            float(sentence.rstrip().endswith("?")),
            float(sentence.rstrip().endswith("!")),
        ],
        dtype=np.float32,
    )


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > 1e-12 else 0.0


def build_retrieval_index(samples: list[str]) -> list[dict[str, Any]]:
    """Build a transient style-mechanics index; duplicate samples share a cluster."""
    index: list[dict[str, Any]] = []
    seen_clusters: set[str] = set()
    for sample_index, sample in enumerate(samples):
        cluster_hash = _cluster_key(sample)
        if cluster_hash in seen_clusters:
            continue
        seen_clusters.add(cluster_hash)
        cluster_id = f"source-{len(seen_clusters)}"
        sample_id = f"sample-{sample_index + 1}"
        propositions = build_content_ledger(sample)["propositions"]
        sentence_count = len(propositions)
        for sentence_index, proposition in enumerate(propositions):
            sentence = proposition["text"]
            span = proposition["evidence"]
            roles = classify_rhetorical_roles(sentence, sentence_index, sentence_count)
            vector = _style_vector(sentence)
            for role in sorted(roles, key=lambda value: (ROLE_ORDER.index(value) if value in ROLE_ORDER else len(ROLE_ORDER), value)):
                retrieval_digest = hashlib.sha256(
                    f"{cluster_hash}:{span['char_start']}:{span['char_end']}:{role}".encode("utf-8")
                ).hexdigest()[:20]
                index.append(
                    {
                        "retrieval_id": f"ret-{retrieval_digest}",
                        "sample_id": sample_id,
                        "source_cluster_id": cluster_id,
                        "rhetorical_role": role,
                        "char_start": span["char_start"],
                        "char_end": span["char_end"],
                        "quote_sha256": span["quote_sha256"],
                        "text": sentence,
                        "_style_vector": vector,
                        "_sample_index": sample_index,
                    }
                )
    return index


def retrieve_role_examples(
    index: list[dict[str, Any]], source_text: str, *, max_examples: int = 4
) -> dict[str, Any]:
    """Retrieve role-matched, mechanically representative examples with cluster diversity."""
    if max_examples < 0:
        raise ValueError("max_examples cannot be negative")
    if not index or max_examples == 0:
        return {"examples": [], "retrievals": []}

    source_sentences = build_content_ledger(source_text)["propositions"]
    source_roles: list[str] = []
    for sentence_index, proposition in enumerate(source_sentences):
        roles = classify_rhetorical_roles(
            proposition["text"], sentence_index, len(source_sentences)
        )
        for role in sorted(
            roles,
            key=lambda value: (
                ROLE_ORDER.index(value) if value in ROLE_ORDER else len(ROLE_ORDER),
                value,
            ),
        ):
            if role not in source_roles:
                source_roles.append(role)

    by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in index:
        by_role[example["rhetorical_role"]].append(example)

    ranked_by_role: dict[str, list[dict[str, Any]]] = {}
    for role in source_roles:
        candidates = by_role.get(role, [])
        if not candidates:
            continue
        centroid = np.mean([candidate["_style_vector"] for candidate in candidates], axis=0)
        ranked_by_role[role] = sorted(
            candidates,
            key=lambda candidate: (
                -_cosine(candidate["_style_vector"], centroid),
                candidate["_sample_index"],
                candidate["char_start"],
            ),
        )

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    selected_clusters: set[str] = set()
    while len(selected) < max_examples:
        added = False
        for role in source_roles:
            for candidate in ranked_by_role.get(role, []):
                if candidate["retrieval_id"] in selected_ids:
                    continue
                if candidate["source_cluster_id"] in selected_clusters:
                    continue
                centroid = np.mean(
                    [item["_style_vector"] for item in ranked_by_role[role]], axis=0
                )
                score = _cosine(candidate["_style_vector"], centroid)
                selected.append({**candidate, "style_similarity": round(score, 4)})
                selected_ids.add(candidate["retrieval_id"])
                selected_clusters.add(candidate["source_cluster_id"])
                added = True
                break
            if len(selected) >= max_examples:
                break
        if not added:
            break

    examples = [
        {
            "retrieval_id": item["retrieval_id"],
            "sample_id": item["sample_id"],
            "rhetorical_role": item["rhetorical_role"],
            "char_start": item["char_start"],
            "char_end": item["char_end"],
            "quote_sha256": item["quote_sha256"],
            "style_similarity": item["style_similarity"],
            "text": item["text"],
        }
        for item in selected
    ]
    retrievals = [
        {
            "retrieval_id": item["retrieval_id"],
            "sample_id": item["sample_id"],
            "source_cluster_id": item["source_cluster_id"],
            "rhetorical_role": item["rhetorical_role"],
            "style_similarity": item["style_similarity"],
        }
        for item in selected
    ]
    return {"examples": examples, "retrievals": retrievals}

"""Independent, local NLI signals for rewrite-to-source meaning review.

This component reports review signals only. Its probabilities are not calibrated
for Voicebench, and it cannot authorize a VERIFIED result.
"""

from __future__ import annotations

import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_REPO = "cross-encoder/nli-deberta-v3-base"
MODEL_REVISION = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"
MODEL_LICENSE = "apache-2.0"
VERIFIER_VERSION = f"{MODEL_REPO}@{MODEL_REVISION}"
MAX_PAIR_TOKENS = 512
BATCH_SIZE = 16
CANDIDATES_PER_SENTENCE = 3
MAX_SENTENCE_PAIRS = 384
MAX_SENTENCES_PER_CHUNK = 64
CONTRADICTION_REVIEW_THRESHOLD = 0.5
ENTAILMENT_REVIEW_THRESHOLD = 0.5
MIN_ALIGNMENT_SCORE = 0.12
MIN_CONTRADICTION_ALIGNMENT_SCORE = 0.65

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[\w’'-]+", re.UNICODE)
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "for", "from", "had", "has", "have", "he", "her", "his", "i",
    "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "our",
    "she", "that", "the", "their", "them", "there", "they", "this", "to",
    "was", "we", "were", "with", "you", "your",
}


def split_sentences(text: str) -> list[str]:
    """Split on common sentence boundaries while keeping the original wording."""
    return [part.strip() for part in _SENTENCE_BOUNDARY.split(text.strip()) if part.strip()]


def _terms(text: str) -> set[str]:
    return {token.casefold() for token in _WORD.findall(text) if len(token) > 1 and token.casefold() not in _STOP_WORDS}


def lexical_candidate_score(left: str, right: str) -> float:
    """Cheap local retrieval score used only to bound expensive NLI pairs."""
    left_terms = _terms(left)
    right_terms = _terms(right)
    shared_terms = left_terms & right_terms
    if not shared_terms:
        return 0.0
    overlap = len(shared_terms) / max(1, (len(left_terms) * len(right_terms)) ** 0.5)
    sequence = SequenceMatcher(None, left.casefold(), right.casefold(), autojunk=False).ratio()
    return 0.8 * overlap + 0.2 * sequence


def contradiction_alignment_score(left: str, right: str) -> float:
    """Require substantial two-sided content overlap before trusting a conflict score."""
    left_terms = _terms(left)
    right_terms = _terms(right)
    if not left_terms or not right_terms:
        return 0.0
    return 2 * len(left_terms & right_terms) / (len(left_terms) + len(right_terms))


def _content_terms_covered(sentence: str, other_sentences: list[str]) -> bool:
    terms = _terms(sentence)
    if not terms:
        return False
    other_terms = set().union(*(_terms(other) for other in other_sentences)) if other_sentences else set()
    return terms.issubset(other_terms)


def retrieve_sentence_pairs(
    source_sentences: list[str],
    rewrite_sentences: list[str],
    *,
    top_k: int = CANDIDATES_PER_SENTENCE,
    max_pairs: int = MAX_SENTENCE_PAIRS,
) -> list[tuple[int, int]]:
    """Return bounded, locally ranked candidate alignments for NLI scoring."""
    if not source_sentences or not rewrite_sentences:
        return []
    scored = [
        (lexical_candidate_score(source, rewrite), source_index, rewrite_index)
        for source_index, source in enumerate(source_sentences)
        for rewrite_index, rewrite in enumerate(rewrite_sentences)
    ]
    selected: set[tuple[int, int]] = set()
    for source_index in range(len(source_sentences)):
        row = sorted(
            (item for item in scored if item[1] == source_index),
            key=lambda item: (-item[0], item[2]),
        )[:top_k]
        selected.update((source_index, item[2]) for item in row)
    for rewrite_index in range(len(rewrite_sentences)):
        column = sorted(
            (item for item in scored if item[2] == rewrite_index),
            key=lambda item: (-item[0], item[1]),
        )[:top_k]
        selected.update((item[1], rewrite_index) for item in column)
    if len(selected) > max_pairs:
        score_by_pair = {(source_index, rewrite_index): score for score, source_index, rewrite_index in scored}
        selected = set(
            sorted(selected, key=lambda pair: (-score_by_pair[pair], pair[0], pair[1]))[:max_pairs]
        )
    return sorted(selected)


class LocalNliVerifier:
    """A CPU-loaded local classifier; model output is an uncalibrated signal."""

    def __init__(
        self,
        tokenizer: Any,
        model: Any,
        *,
        device: str = "cpu",
        top_k: int = CANDIDATES_PER_SENTENCE,
        max_pairs: int = MAX_SENTENCE_PAIRS,
        contradiction_threshold: float = CONTRADICTION_REVIEW_THRESHOLD,
        entailment_threshold: float = ENTAILMENT_REVIEW_THRESHOLD,
        min_alignment_score: float = MIN_ALIGNMENT_SCORE,
        min_contradiction_alignment_score: float = MIN_CONTRADICTION_ALIGNMENT_SCORE,
        batch_size: int = BATCH_SIZE,
        pair_max_tokens: int = MAX_PAIR_TOKENS,
    ) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.top_k = top_k
        self.max_pairs = max_pairs
        self.contradiction_threshold = contradiction_threshold
        self.entailment_threshold = entailment_threshold
        self.min_alignment_score = min_alignment_score
        self.min_contradiction_alignment_score = min_contradiction_alignment_score
        self.batch_size = batch_size
        self.pair_max_tokens = pair_max_tokens
        self.model.eval()
        self.label_ids = {
            str(label).casefold(): int(index)
            for index, label in model.config.id2label.items()
        }
        required = {"contradiction", "entailment", "neutral"}
        if not required.issubset(self.label_ids):
            raise ValueError("The pinned NLI model has an unsupported label map.")

    @classmethod
    def from_pretrained(cls, cache_dir: Path, settings: dict[str, Any] | None = None) -> "LocalNliVerifier":
        settings = settings or {}
        model_path = snapshot_download(
            repo_id=settings.get("repo", MODEL_REPO),
            revision=settings.get("revision", MODEL_REVISION),
            cache_dir=str(cache_dir),
            allow_patterns=[
                "config.json", "model.safetensors", "tokenizer.json",
                "tokenizer_config.json", "spm.model", "special_tokens_map.json",
                "added_tokens.json", "README.md",
            ],
        )
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        ).to("cpu")
        torch.set_num_threads(min(4, torch.get_num_threads()))
        return cls(
            tokenizer,
            model,
            top_k=settings.get("candidate_top_k", CANDIDATES_PER_SENTENCE),
            max_pairs=settings.get("max_sentence_pairs", MAX_SENTENCE_PAIRS),
            contradiction_threshold=settings.get(
                "contradiction_review_threshold", CONTRADICTION_REVIEW_THRESHOLD
            ),
            entailment_threshold=settings.get(
                "entailment_review_threshold", ENTAILMENT_REVIEW_THRESHOLD
            ),
            min_alignment_score=settings.get("minimum_alignment_score", MIN_ALIGNMENT_SCORE),
            min_contradiction_alignment_score=settings.get(
                "minimum_contradiction_alignment_score", MIN_CONTRADICTION_ALIGNMENT_SCORE
            ),
            batch_size=settings.get("batch_size", BATCH_SIZE),
            pair_max_tokens=settings.get("pair_max_tokens", MAX_PAIR_TOKENS),
        )

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        results: list[dict[str, float]] = []
        for offset in range(0, len(pairs), self.batch_size):
            batch = pairs[offset : offset + self.batch_size]
            features = self.tokenizer(
                [premise for premise, _ in batch],
                [hypothesis for _, hypothesis in batch],
                padding=True,
                truncation=True,
                max_length=self.pair_max_tokens,
                return_tensors="pt",
            )
            with torch.inference_mode():
                probabilities = self.model(**features).logits.softmax(dim=-1).cpu().tolist()
            for row in probabilities:
                results.append({
                    label: float(row[index])
                    for label, index in self.label_ids.items()
                })
        return results

    def verify(self, source: str, rewrite: str) -> dict[str, Any]:
        started = time.perf_counter()
        source_sentences = split_sentences(source)
        rewrite_sentences = split_sentences(rewrite)
        if max(len(source_sentences), len(rewrite_sentences)) > MAX_SENTENCES_PER_CHUNK:
            return {
                "status": "unavailable",
                "summary": "The independent meaning check reached its per-section sentence limit.",
                "issues": [],
                "sentence_coverage": self._unavailable_sentence_coverage(
                    len(source_sentences), len(rewrite_sentences)
                ),
                "pair_count": 0,
                "call_count": 0,
                "latency_ms": round((time.perf_counter() - started) * 1000),
            }
        candidate_pairs = retrieve_sentence_pairs(
            source_sentences,
            rewrite_sentences,
            top_k=self.top_k,
            max_pairs=self.max_pairs,
        )
        if not candidate_pairs:
            return {
                "status": "unavailable",
                "summary": "The independent meaning check could not align source and rewrite sentences.",
                "issues": [],
                "sentence_coverage": self._unavailable_sentence_coverage(
                    len(source_sentences), len(rewrite_sentences)
                ),
                "pair_count": 0,
                "call_count": 0,
                "latency_ms": round((time.perf_counter() - started) * 1000),
            }

        directions: list[tuple[str, str]] = []
        for source_index, rewrite_index in candidate_pairs:
            source_sentence = source_sentences[source_index]
            rewrite_sentence = rewrite_sentences[rewrite_index]
            directions.extend(((source_sentence, rewrite_sentence), (rewrite_sentence, source_sentence)))
        scores = self.score_pairs(directions)
        if len(scores) != len(directions):
            return {
                "status": "unavailable",
                "summary": "The independent meaning check returned incomplete sentence scores.",
                "issues": [],
                "sentence_coverage": self._unavailable_sentence_coverage(
                    len(source_sentences), len(rewrite_sentences)
                ),
                "pair_count": len(candidate_pairs),
                "call_count": 0,
                "latency_ms": round((time.perf_counter() - started) * 1000),
            }

        by_alignment: dict[tuple[int, int], tuple[dict[str, float], dict[str, float]]] = {}
        for pair_index, alignment in enumerate(candidate_pairs):
            by_alignment[alignment] = (scores[pair_index * 2], scores[pair_index * 2 + 1])
        alignment_scores = {
            alignment: lexical_candidate_score(
                source_sentences[alignment[0]], rewrite_sentences[alignment[1]]
            )
            for alignment in candidate_pairs
        }
        plausible_alignments = {
            alignment: score
            for alignment, score in alignment_scores.items()
            if score >= self.min_alignment_score
        }

        # These are directional sentence-candidate measurements, not atomic
        # proposition precision/recall. A source candidate is counted only if
        # some plausible rewrite candidate entails it; the reverse direction
        # measures whether some source candidate supports each rewrite one.
        best_source_entailment: dict[int, float] = {}
        best_rewrite_entailment: dict[int, float] = {}
        for (source_index, rewrite_index), (forward, reverse) in by_alignment.items():
            if (source_index, rewrite_index) not in plausible_alignments:
                continue
            best_source_entailment[source_index] = max(
                best_source_entailment.get(source_index, 0.0), reverse["entailment"]
            )
            best_rewrite_entailment[rewrite_index] = max(
                best_rewrite_entailment.get(rewrite_index, 0.0), forward["entailment"]
            )
        source_covered = sum(
            score >= self.entailment_threshold for score in best_source_entailment.values()
        )
        rewrite_supported = sum(
            score >= self.entailment_threshold for score in best_rewrite_entailment.values()
        )
        sentence_coverage = {
            "status": "available",
            "method": "best bidirectional entailment over lexical sentence candidates",
            "entailment_threshold": self.entailment_threshold,
            "source_sentence_count": len(source_sentences),
            "source_covered_sentence_count": source_covered,
            "source_sentence_coverage": (
                source_covered / len(source_sentences) if source_sentences else None
            ),
            "rewrite_sentence_count": len(rewrite_sentences),
            "rewrite_supported_sentence_count": rewrite_supported,
            "rewrite_sentence_support": (
                rewrite_supported / len(rewrite_sentences) if rewrite_sentences else None
            ),
            "calibrated": False,
        }

        findings: list[dict[str, Any]] = []
        for source_index, source_sentence in enumerate(source_sentences):
            candidates = [
                (rewrite_index, directional[1])
                for (candidate_source_index, rewrite_index), directional in by_alignment.items()
                if candidate_source_index == source_index
                and (candidate_source_index, rewrite_index) in plausible_alignments
            ]
            if not candidates:
                if _content_terms_covered(source_sentence, rewrite_sentences):
                    continue
                best_rewrite_index = max(
                    range(len(rewrite_sentences)),
                    key=lambda rewrite_index: alignment_scores.get(
                        (source_index, rewrite_index), -1.0
                    ),
                )
                best_score = alignment_scores.get((source_index, best_rewrite_index), 0.0)
                findings.append(self._finding(
                    "Possible omitted or changed source claim",
                    source_sentence,
                    rewrite_sentences[best_rewrite_index],
                    f"No rewrite sentence reached the provisional alignment floor ({best_score:.2f} < {self.min_alignment_score:.2f}); review for a distant paraphrase or omission.",
                    source_sentence_index=source_index + 1,
                    rewrite_sentence_index=best_rewrite_index + 1,
                ))
                continue
            best_rewrite_index, best_reverse = max(candidates, key=lambda item: item[1]["entailment"])
            if best_reverse["entailment"] < self.entailment_threshold and not _content_terms_covered(
                source_sentence, rewrite_sentences
            ):
                findings.append(self._finding(
                    "Possible omitted or changed source claim",
                    source_sentence,
                    rewrite_sentences[best_rewrite_index],
                    f"The rewrite did not clearly entail this source sentence (uncalibrated entailment score {best_reverse['entailment']:.2f}).",
                    source_sentence_index=source_index + 1,
                    rewrite_sentence_index=best_rewrite_index + 1,
                ))

        for rewrite_index, rewrite_sentence in enumerate(rewrite_sentences):
            candidates = [
                (source_index, directional[0])
                for (source_index, candidate_rewrite_index), directional in by_alignment.items()
                if candidate_rewrite_index == rewrite_index
                and (source_index, candidate_rewrite_index) in plausible_alignments
            ]
            if not candidates:
                if _content_terms_covered(rewrite_sentence, source_sentences):
                    continue
                best_source_index = max(
                    range(len(source_sentences)),
                    key=lambda source_index: alignment_scores.get(
                        (source_index, rewrite_index), -1.0
                    ),
                )
                best_score = alignment_scores.get((best_source_index, rewrite_index), 0.0)
                findings.append(self._finding(
                    "Possible unsupported added claim",
                    source_sentences[best_source_index],
                    rewrite_sentence,
                    f"No source sentence reached the provisional alignment floor ({best_score:.2f} < {self.min_alignment_score:.2f}); review for an unsupported addition or a distant paraphrase.",
                    source_sentence_index=best_source_index + 1,
                    rewrite_sentence_index=rewrite_index + 1,
                ))
                continue
            best_source_index, best_forward = max(candidates, key=lambda item: item[1]["entailment"])
            if best_forward["entailment"] < self.entailment_threshold and not _content_terms_covered(
                rewrite_sentence, source_sentences
            ):
                findings.append(self._finding(
                    "Possible unsupported added claim",
                    source_sentences[best_source_index],
                    rewrite_sentence,
                    f"The source did not clearly support this rewrite sentence (uncalibrated entailment score {best_forward['entailment']:.2f}).",
                    source_sentence_index=best_source_index + 1,
                    rewrite_sentence_index=rewrite_index + 1,
                ))

        for (source_index, rewrite_index), (forward, reverse) in by_alignment.items():
            if (source_index, rewrite_index) not in plausible_alignments:
                continue
            if contradiction_alignment_score(
                source_sentences[source_index], rewrite_sentences[rewrite_index]
            ) < self.min_contradiction_alignment_score:
                continue
            contradiction = max(forward["contradiction"], reverse["contradiction"])
            if contradiction >= self.contradiction_threshold:
                findings.append(self._finding(
                    "Possible contradiction",
                    source_sentences[source_index],
                    rewrite_sentences[rewrite_index],
                    f"The NLI model assigned an uncalibrated contradiction score of {contradiction:.2f}.",
                    source_sentence_index=source_index + 1,
                    rewrite_sentence_index=rewrite_index + 1,
                ))

        deduplicated: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str, int | None, int | None]] = set()
        for finding in findings:
            key = (
                finding["category"],
                finding["source_evidence"],
                finding["rewrite_evidence"],
                finding.get("source_sentence"),
                finding.get("rewrite_sentence"),
            )
            if key not in seen:
                seen.add(key)
                deduplicated.append(finding)
        issues = deduplicated[:12]
        latency_ms = round((time.perf_counter() - started) * 1000)
        if issues:
            summary = (
                f"The independent NLI model raised {len(issues)} uncalibrated review signal(s) across "
                f"{len(candidate_pairs)} candidate sentence pairs. Check each against the source."
            )
            status = "review"
        else:
            summary = (
                f"The independent NLI model scored {len(candidate_pairs)} candidate sentence pairs and raised no alerts. "
                "It is uncalibrated; this is not verification."
            )
            status = "passed"
        return {
            "status": status,
            "summary": summary,
            "issues": issues,
            "sentence_coverage": sentence_coverage,
            "pair_count": len(candidate_pairs),
            "call_count": (len(directions) + self.batch_size - 1) // self.batch_size,
            "latency_ms": latency_ms,
        }

    def _unavailable_sentence_coverage(
        self, source_count: int, rewrite_count: int
    ) -> dict[str, Any]:
        return {
            "status": "unavailable",
            "method": "best bidirectional entailment over lexical sentence candidates",
            "entailment_threshold": self.entailment_threshold,
            "source_sentence_count": source_count,
            "source_covered_sentence_count": None,
            "source_sentence_coverage": None,
            "rewrite_sentence_count": rewrite_count,
            "rewrite_supported_sentence_count": None,
            "rewrite_sentence_support": None,
            "calibrated": False,
        }

    @staticmethod
    def _finding(
        category: str,
        source: str,
        rewrite: str,
        explanation: str,
        *,
        source_sentence_index: int,
        rewrite_sentence_index: int,
    ) -> dict[str, Any]:
        return {
            "severity": "major" if category == "Possible contradiction" else "minor",
            "category": category,
            "source_evidence": " ".join(source.split())[:240],
            "rewrite_evidence": " ".join(rewrite.split())[:240],
            "explanation": explanation,
            "source_sentence": source_sentence_index,
            "rewrite_sentence": rewrite_sentence_index,
        }

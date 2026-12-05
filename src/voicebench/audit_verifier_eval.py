"""Compare proposition-level NLI scores with completed human audit labels.

The audit labels are development data. This module reports descriptive
threshold curves and never selects a cutoff or opens the held-out test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .audit_summary import parse_indexes, read_csv, split_propositions
from .nli_verifier import LocalNliVerifier


ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "runs" / "tier0"
DEFAULT_THRESHOLDS = tuple(index / 100 for index in range(10, 100, 5))


def binary_metrics(scores: list[float], labels: list[bool], threshold: float) -> dict[str, Any]:
    if len(scores) != len(labels):
        raise ValueError("Scores and human labels must have the same length")
    true_positive = false_positive = false_negative = true_negative = 0
    for score, label in zip(scores, labels):
        predicted = score >= threshold
        if predicted and label:
            true_positive += 1
        elif predicted:
            false_positive += 1
        elif label:
            false_negative += 1
        else:
            true_negative += 1
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else None
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else None
    )
    return {
        "threshold": threshold,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision_vs_human_labels": precision,
        "recall_vs_human_labels": recall,
        "f1_vs_human_labels": (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall else None
        ),
    }


def proposition_score_rows(
    items: list[dict[str, str]], verifier: LocalNliVerifier
) -> dict[str, Any]:
    """Score human-listed propositions in both entailment directions."""
    work: list[dict[str, Any]] = []
    pair_inputs: list[tuple[str, str]] = []

    for row in items:
        item_id = row["audit_id"]
        exclude = row.get("exclude_from_calibration", "").strip().lower()
        if exclude == "yes":
            if not row.get("exclusion_reason", "").strip():
                raise ValueError(f"{item_id}: excluded item needs an exclusion reason")
            continue
        if exclude != "no":
            raise ValueError(f"{item_id}: exclude_from_calibration must be yes or no")

        source = split_propositions(row.get("source_propositions", ""))
        rewrite = split_propositions(row.get("rewrite_propositions", ""))
        if not source or not rewrite:
            raise ValueError(f"{item_id}: both proposition lists must be complete")
        preserved = parse_indexes(
            row.get("preserved_source_proposition_indexes", ""),
            len(source),
            "preserved_source_proposition_indexes",
            item_id,
        )
        supported = parse_indexes(
            row.get("supported_rewrite_proposition_indexes", ""),
            len(rewrite),
            "supported_rewrite_proposition_indexes",
            item_id,
        )
        start = len(pair_inputs)
        for source_prop in source:
            for rewrite_prop in rewrite:
                # Source -> rewrite estimates whether a source proposition
                # supports a rewritten proposition. The reverse direction
                # estimates whether the rewrite preserves a source claim.
                pair_inputs.extend(((source_prop, rewrite_prop), (rewrite_prop, source_prop)))
        work.append({
            "source_count": len(source),
            "rewrite_count": len(rewrite),
            "preserved": preserved,
            "supported": supported,
            "pair_start": start,
        })

    scores = verifier.score_pairs(pair_inputs)
    if len(scores) != len(pair_inputs):
        raise ValueError("The verifier returned an incomplete proposition score batch")

    source_scores: list[float] = []
    source_labels: list[bool] = []
    rewrite_scores: list[float] = []
    rewrite_labels: list[bool] = []
    source_count = rewrite_count = human_preserved = human_supported = 0

    for item in work:
        source_n = item["source_count"]
        rewrite_n = item["rewrite_count"]
        preserved = item["preserved"]
        supported = item["supported"]
        item_scores = scores[item["pair_start"] : item["pair_start"] + source_n * rewrite_n * 2]
        alignments = {
            (source_index, rewrite_index): (
                item_scores[(source_index * rewrite_n + rewrite_index) * 2],
                item_scores[(source_index * rewrite_n + rewrite_index) * 2 + 1],
            )
            for source_index in range(source_n)
            for rewrite_index in range(rewrite_n)
        }
        for source_index in range(source_n):
            best_rewrite_entailment = max(
                alignments[(source_index, rewrite_index)][1]["entailment"]
                for rewrite_index in range(rewrite_n)
            )
            source_scores.append(best_rewrite_entailment)
            source_labels.append(source_index + 1 in preserved)
        for rewrite_index in range(rewrite_n):
            best_source_entailment = max(
                alignments[(source_index, rewrite_index)][0]["entailment"]
                for source_index in range(source_n)
            )
            rewrite_scores.append(best_source_entailment)
            rewrite_labels.append(rewrite_index + 1 in supported)
        source_count += source_n
        rewrite_count += rewrite_n
        human_preserved += len(preserved)
        human_supported += len(supported)

    thresholds = sorted(set((*DEFAULT_THRESHOLDS, verifier.entailment_threshold)))
    return {
        "items_scored": len(work),
        "source_propositions": source_count,
        "human_preserved_source_propositions": human_preserved,
        "rewrite_propositions": rewrite_count,
        "human_supported_rewrite_propositions": human_supported,
        "existing_entailment_cutoff": verifier.entailment_threshold,
        "threshold_curves": {
            "source_preservation": [
                binary_metrics(source_scores, source_labels, threshold)
                for threshold in thresholds
            ],
            "rewrite_support": [
                binary_metrics(rewrite_scores, rewrite_labels, threshold)
                for threshold in thresholds
            ],
        },
        "thresholds_selected": False,
        "interpretation": (
            "Same-development-sample NLI comparison against human-enumerated proposition labels. "
            "The score is each proposition's best entailment among propositions in the opposite text. "
            "These curves do not establish generalization, proposition extraction quality, or a release gate. "
            "They do not set thresholds; review false positives and false negatives before a dated freeze."
        ),
    }


def evaluate(items_path: Path, config_path: Path, output_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    settings = config["independent_meaning_verifier"]
    verifier = LocalNliVerifier.from_pretrained(ROOT / "hf_cache", settings)
    items = read_csv(items_path)
    result = proposition_score_rows(items, verifier)
    result["model"] = f"{settings['repo']}@{settings['revision']}"
    result["configured_review_thresholds"] = {
        "entailment": verifier.entailment_threshold,
        "contradiction": verifier.contradiction_threshold,
        "minimum_alignment": verifier.min_alignment_score,
        "minimum_contradiction_alignment": verifier.min_contradiction_alignment_score,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=RUN_DIR / "human_audit_items_human.csv")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "tier0.json")
    parser.add_argument(
        "--output", type=Path, default=RUN_DIR / "human_audit_proposition_verifier.json"
    )
    args = parser.parse_args()
    result = evaluate(args.items, args.config, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

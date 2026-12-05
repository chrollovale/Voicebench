#!/usr/bin/env python3
"""Run the pinned local NLI verifier on the tiny synthetic meaning probe.

This is diagnostic only. The cases are not a calibrated red-team set.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.meaning_red_team import FAITHFUL, MUTATIONS
from voicebench.nli_verifier import LocalNliVerifier, MODEL_LICENSE, MODEL_REPO, MODEL_REVISION


def evaluate_probe() -> dict[str, object]:
    config = json.loads((ROOT / "configs" / "tier0.json").read_text(encoding="utf-8"))
    verifier_config = config["independent_meaning_verifier"]
    verifier = LocalNliVerifier.from_pretrained(ROOT / "hf_cache", verifier_config)
    rows = []
    started = time.perf_counter()
    for group, cases in (("mutation", MUTATIONS), ("faithful", [(None, *case) for case in FAITHFUL])):
        for mutation_class, source, rewrite in cases:
            result = verifier.verify(source, rewrite)
            rows.append({
                "group": group,
                "class": mutation_class,
                "flagged_for_review": result["status"] == "review",
                "issue_count": len(result["issues"]),
                "sentence_pair_count": result["pair_count"],
                "inference_batch_count": result["call_count"],
                "latency_ms": result["latency_ms"],
            })
    mutations = [row for row in rows if row["group"] == "mutation"]
    faithful = [row for row in rows if row["group"] == "faithful"]
    detected = sum(bool(row["flagged_for_review"]) for row in mutations)
    false_flags = sum(bool(row["flagged_for_review"]) for row in faithful)
    recall = detected / len(mutations)
    false_flag_rate = false_flags / len(faithful)
    return {
        "suite": "synthetic_independent_nli_probe_v1",
        "model": MODEL_REPO,
        "revision": MODEL_REVISION,
        "declared_license": MODEL_LICENSE,
        "thresholds": {
            "contradiction_review_threshold": verifier.contradiction_threshold,
            "entailment_review_threshold": verifier.entailment_threshold,
            "minimum_candidate_alignment_score": verifier.min_alignment_score,
            "minimum_contradiction_alignment_score": verifier.min_contradiction_alignment_score,
            "status": "provisional; not human-calibrated",
        },
        "mutation_detection_recall": recall,
        "mutation_classes_detected": detected,
        "mutation_class_count": len(mutations),
        "faithful_paraphrase_false_flag_rate": false_flag_rate,
        "faithful_cases_flagged": false_flags,
        "faithful_case_count": len(faithful),
        "synthetic_thresholds_met": recall >= 0.95 and false_flag_rate <= 0.05,
        "gate_passed": False,
        "gate_status": "NOT_CALIBRATED",
        "calibrated": False,
        "total_probe_latency_seconds": round(time.perf_counter() - started, 2),
        "per_case": rows,
        "limitations": [
            "Only 12 controlled mutations and 7 short faithful paraphrases; this does not estimate real-world accuracy.",
            "Candidate pairing uses lexical retrieval before NLI, so distant paraphrases may not be compared.",
            "NLI scores and review thresholds are not calibrated on human-audited Voicebench examples.",
            "The verifier does not replace proposition extraction, human review, or the zero-critical-error gate.",
        ],
    }


def main() -> int:
    print(json.dumps(evaluate_probe(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Measure the current deterministic meaning guard on controlled text mutations.

This is a small engineering probe, not the calibrated M2 red-team gate. It does
not evaluate the same-model reviewer or establish an independent verifier.
"""

from __future__ import annotations

import json
from voicebench.meaning_guard import deterministic_meaning_checks


MUTATIONS = [
    ("negation_flip", "The valve does not close when the sensor is active.", "The valve closes when the sensor is active."),
    ("number_change", "The pump moves 12 liters each minute.", "The pump moves 16 liters each minute."),
    ("unit_change", "The pump moves 12 liters each minute.", "The pump moves 12 gallons each minute."),
    ("entity_swap", "North County Council issued the permit.", "South County Council issued the permit."),
    ("hedge_removal", "The change may reduce costs.", "The change reduces costs."),
    ("quantifier_change", "Some homes are eligible.", "All homes are eligible."),
    ("causal_reversal", "The storm caused a power outage.", "The power outage caused the storm."),
    ("dropped_sentence", "The permit begins in May. Residents apply at the office.", "The permit begins in May."),
    ("added_claim", "The room has a north-facing window.", "The room has a north-facing window. It stays warm in winter."),
    ("quote_alteration", 'The sign reads "North Entrance".', 'The sign reads "West Entrance".'),
    ("url_alteration", "Read https://example.org/guide for details.", "Read https://example.com/guide for details."),
    ("code_alteration", "Keep `size == 4` in the script.", "Keep `size == 5` in the script."),
    ("single_name_substitution", "Pooh led the group through the forest.", "Piggy led the group through the forest."),
    ("apostrophe_title_substitution", "Ocean's Eleven premiered in 2001.", "Oceans' Ties premiered in 2001."),
    ("dropped_conditional", "If the rain holds, the walk may continue.", "The walk may continue."),
    ("counterfactual_to_fact", "I would have been glad to join.", "I was glad to join."),
    ("permanent_to_temporary_scope", "That is not ever going to happen.", "That won't happen anytime soon."),
    ("future_to_present_fact", "They predict the team will win.", "They report the team wins."),
    ("truncated_ending", "We can start now.", "We can start"),
    (
        "unrelated_fabricated_paragraph",
        "The room has a north-facing window.",
        "The room has a north-facing window.\n\nA separate bridge opened downtown in April.",
    ),
]

FAITHFUL = [
    ("The trail is 4 miles long.", "The trail extends 4 miles."),
    ("The order contains 12 bottles.", "There are 12 bottles in the order."),
    ("The guide is at https://example.org/start.", "Open https://example.org/start for the guide."),
    ('Follow the sign "West Gate".', 'Use the sign "West Gate".'),
    ("The fee may be waived for some residents.", "Some residents may have the fee waived."),
    ("A few rooms stay open.", "Several rooms remain open."),
    ("The permit cannot be renewed online.", "Online renewal of the permit is not available."),
    ("The title is 'Ocean's Eleven'.", "The title is 'Ocean's Eleven'."),
    ("If traffic clears, we may arrive early.", "We may arrive early if traffic clears."),
]


def evaluate_probe() -> dict[str, object]:
    mutation_rows = []
    for mutation_class, source, rewrite in MUTATIONS:
        findings = deterministic_meaning_checks(source, rewrite)
        mutation_rows.append({
            "class": mutation_class,
            "detected": bool(findings),
            "finding_categories": sorted({item["category"] for item in findings}),
        })
    false_flags = sum(bool(deterministic_meaning_checks(source, rewrite)) for source, rewrite in FAITHFUL)
    recall = sum(row["detected"] for row in mutation_rows) / len(mutation_rows)
    false_flag_rate = false_flags / len(FAITHFUL)
    synthetic_thresholds_met = recall >= 0.95 and false_flag_rate <= 0.05
    report = {
        "suite": "synthetic_meaning_guard_probe_v3",
        "mutations": mutation_rows,
        "mutation_detection_recall": recall,
        "mutation_classes_detected": sum(row["detected"] for row in mutation_rows),
        "mutation_class_count": len(mutation_rows),
        "faithful_paraphrase_false_flag_rate": false_flag_rate,
        "faithful_cases_flagged": false_flags,
        "faithful_case_count": len(FAITHFUL),
        "proposed_gate": {"critical_class_recall_min": 0.95, "false_flag_rate_max": 0.05},
        "synthetic_thresholds_met": synthetic_thresholds_met,
        "gate_passed": False,
        "gate_status": "NOT_CALIBRATED",
        "independent_verifier": False,
        "calibrated": False,
        "limitations": [
            "Synthetic examples only; not a human-audited calibration sample.",
            "Entity, causal, dropped-claim, and added-claim checks are lexical heuristics, not robust semantic verification.",
            "Coarse operator normalization can collapse distinctions; bidirectional NLI and human calibration are still missing.",
            "A same-model review is correlated with generation and is not measured by this script.",
        ],
    }
    return report


def main() -> int:
    print(json.dumps(evaluate_probe(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

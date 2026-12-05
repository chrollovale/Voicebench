from __future__ import annotations

import unittest

from voicebench.meaning_guard import deterministic_meaning_checks
from scripts.meaning_red_team import FAITHFUL, MUTATIONS, evaluate_probe


class MeaningRedTeamProbeTests(unittest.TestCase):
    def test_mutation_probe_covers_all_required_classes(self) -> None:
        classes = {item[0] for item in MUTATIONS}
        self.assertTrue({
            "negation_flip", "number_change", "unit_change", "entity_swap",
            "hedge_removal", "quantifier_change", "causal_reversal",
            "dropped_sentence", "added_claim", "quote_alteration",
            "url_alteration", "code_alteration", "single_name_substitution",
            "apostrophe_title_substitution", "dropped_conditional",
            "counterfactual_to_fact", "permanent_to_temporary_scope",
            "future_to_present_fact", "truncated_ending",
            "unrelated_fabricated_paragraph",
        }.issubset(classes))

    def test_current_guard_detects_mutations_but_remains_uncalibrated(self) -> None:
        detected = [
            bool(deterministic_meaning_checks(source, rewrite))
            for _, source, rewrite in MUTATIONS
        ]
        self.assertTrue(all(detected))
        name_swap = next(case for case in MUTATIONS if case[0] == "single_name_substitution")
        categories = {issue["category"] for issue in deterministic_meaning_checks(name_swap[1], name_swap[2])}
        self.assertIn("Sentence-initial name", categories)

    def test_faithful_examples_are_explicitly_measured(self) -> None:
        self.assertGreaterEqual(len(FAITHFUL), 5)

    def test_synthetic_threshold_pass_does_not_enable_red_team_gate(self) -> None:
        report = evaluate_probe()
        self.assertTrue(report["synthetic_thresholds_met"])
        self.assertEqual(report["mutation_classes_detected"], len(MUTATIONS))
        self.assertEqual(report["faithful_cases_flagged"], 0)
        self.assertFalse(report["gate_passed"])
        self.assertEqual(report["gate_status"], "NOT_CALIBRATED")
        self.assertFalse(report["independent_verifier"])


if __name__ == "__main__":
    unittest.main()

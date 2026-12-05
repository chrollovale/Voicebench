from __future__ import annotations

import unittest

from voicebench.meaning_guard import deterministic_meaning_checks
from scripts.meaning_red_team import FAITHFUL, MUTATIONS


class MeaningRedTeamProbeTests(unittest.TestCase):
    def test_mutation_probe_covers_all_required_classes(self) -> None:
        classes = {item[0] for item in MUTATIONS}
        self.assertTrue({
            "negation_flip", "number_change", "unit_change", "entity_swap",
            "hedge_removal", "quantifier_change", "causal_reversal",
            "dropped_sentence", "added_claim", "quote_alteration",
            "url_alteration", "code_alteration",
        }.issubset(classes))

    def test_current_guard_detects_some_but_not_all_mutation_classes(self) -> None:
        detected = [
            bool(deterministic_meaning_checks(source, rewrite))
            for _, source, rewrite in MUTATIONS
        ]
        self.assertTrue(any(detected))
        self.assertFalse(all(detected))

    def test_faithful_examples_are_explicitly_measured(self) -> None:
        self.assertGreaterEqual(len(FAITHFUL), 5)


if __name__ == "__main__":
    unittest.main()

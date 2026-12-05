from __future__ import annotations

import unittest

from voicebench.audit_verifier_eval import binary_metrics, proposition_score_rows


class FakeVerifier:
    entailment_threshold = 0.5

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        values = [0.92, 0.88, 0.10, 0.15]
        if len(pairs) != len(values):
            raise AssertionError("Unexpected fake-verifier input")
        return [{"entailment": score, "contradiction": 0.01, "neutral": 1 - score - 0.01} for score in values]


class AuditVerifierEvalTests(unittest.TestCase):
    def test_binary_metrics_reports_human_label_agreement_at_cutoff(self) -> None:
        metrics = binary_metrics([0.9, 0.7, 0.2, 0.1], [True, False, True, False], 0.5)
        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["true_negative"], 1)
        self.assertAlmostEqual(metrics["precision_vs_human_labels"], 0.5)
        self.assertAlmostEqual(metrics["recall_vs_human_labels"], 0.5)

    def test_scores_source_preservation_and_rewrite_support_separately(self) -> None:
        rows = [{
            "audit_id": "M0-001",
            "exclude_from_calibration": "no",
            "source_propositions": "Source fact",
            "preserved_source_proposition_indexes": "1",
            "rewrite_propositions": "Supported fact | Unsupported addition",
            "supported_rewrite_proposition_indexes": "1",
        }]
        result = proposition_score_rows(rows, FakeVerifier())
        self.assertEqual(result["source_propositions"], 1)
        self.assertEqual(result["rewrite_propositions"], 2)
        self.assertFalse(result["thresholds_selected"])
        source = next(
            row for row in result["threshold_curves"]["source_preservation"]
            if row["threshold"] == 0.5
        )
        rewrite = next(
            row for row in result["threshold_curves"]["rewrite_support"]
            if row["threshold"] == 0.5
        )
        self.assertEqual(source["true_positive"], 1)
        self.assertEqual(source["false_negative"], 0)
        self.assertEqual(rewrite["true_positive"], 1)
        self.assertEqual(rewrite["true_negative"], 1)

    def test_incomplete_human_proposition_labels_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "both proposition lists"):
            proposition_score_rows([{
                "audit_id": "M0-001",
                "exclude_from_calibration": "no",
                "source_propositions": "Source fact",
                "preserved_source_proposition_indexes": "1",
                "rewrite_propositions": "",
                "supported_rewrite_proposition_indexes": "",
            }], FakeVerifier())


if __name__ == "__main__":
    unittest.main()

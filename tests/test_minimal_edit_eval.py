from __future__ import annotations

import unittest

from voicebench.minimal_edit_eval import summarize_rows, summarize_task


class MinimalEditEvaluationTests(unittest.TestCase):
    def test_only_sentences_passing_both_checks_enter_unchanged_fraction(self) -> None:
        result = summarize_task({
            "task_id": "other-1",
            "source_type": "other_writer_text",
            "source_text": "The opening stays. The second claim changes. The last line remains.",
            "rewrite_text": "The opening stays. A revised second claim. The last line remains.",
            "evaluator_provenance": "human_audit",
            "sentence_checks": [
                {"source_sentence_index": 1, "voice_status": "pass", "meaning_status": "pass"},
                {"source_sentence_index": 2, "voice_status": "pass", "meaning_status": "pass"},
                {"source_sentence_index": 3, "voice_status": "fail", "meaning_status": "pass"},
            ],
        })
        self.assertEqual(result["status"], "measured")
        self.assertEqual(result["passing_source_sentence_count"], 2)
        self.assertEqual(result["unchanged_passing_source_sentence_count"], 1)
        self.assertEqual(result["unchanged_passing_fraction"], 0.5)
        self.assertEqual(result["unchanged_source_sentence_fraction"], 2 / 3)

    def test_duplicate_sentence_occurrences_are_counted_separately(self) -> None:
        result = summarize_task({
            "task_id": "ai-dup",
            "source_type": "ai_generated_text",
            "source_text": "Repeated line. Repeated line.",
            "rewrite_text": "Repeated line.",
            "sentence_checks": [
                {"source_sentence_index": 1, "voice_status": "pass", "meaning_status": "pass"},
                {"source_sentence_index": 2, "voice_status": "pass", "meaning_status": "pass"},
            ],
        })
        self.assertEqual(result["unchanged_passing_source_sentence_count"], 1)
        self.assertEqual(result["unchanged_passing_fraction"], 0.5)

    def test_missing_or_unavailable_sentence_judgments_are_not_counted_as_pass(self) -> None:
        result = summarize_task({
            "task_id": "draft-1",
            "source_type": "own_rough_draft",
            "source_text": "One. Two.",
            "rewrite_text": "One. Two revised.",
            "sentence_checks": [
                {"source_sentence_index": 1, "voice_status": "pass", "meaning_status": "pass"},
                {"source_sentence_index": 2, "voice_status": "unavailable", "meaning_status": "pass"},
            ],
        })
        self.assertEqual(result["status"], "incomplete_sentence_checks")
        self.assertEqual(result["passing_source_sentence_count"], 1)
        self.assertEqual(result["incomplete_source_sentence_indexes"], [2])

    def test_uncertain_sentence_is_reviewed_but_does_not_enter_passing_denominator(self) -> None:
        result = summarize_task({
            "task_id": "draft-uncertain",
            "source_type": "own_rough_draft",
            "source_text": "Uncertain sentence.",
            "rewrite_text": "Uncertain sentence.",
            "sentence_checks": [
                {"source_sentence_index": 1, "voice_status": "uncertain", "meaning_status": "pass"},
            ],
        })
        self.assertEqual(result["status"], "no_passing_source_sentences")
        self.assertIsNone(result["unchanged_passing_fraction"])

    def test_duplicate_and_out_of_range_checks_are_rejected(self) -> None:
        row = {
            "task_id": "bad",
            "source_type": "other_writer_text",
            "source_text": "One.",
            "rewrite_text": "One.",
        }
        row["sentence_checks"] = [
            {"source_sentence_index": 1, "voice_status": "pass", "meaning_status": "pass"},
            {"source_sentence_index": 1, "voice_status": "pass", "meaning_status": "pass"},
        ]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_task(row)
        row["sentence_checks"] = [
            {"source_sentence_index": 2, "voice_status": "pass", "meaning_status": "pass"},
        ]
        with self.assertRaisesRegex(ValueError, "out of range"):
            summarize_task(row)

    def test_source_type_reports_micro_macro_and_no_data_explicitly(self) -> None:
        rows = [
            {
                "task_id": "ow-1", "source_type": "other_writer_text",
                "source_text": "A. B.", "rewrite_text": "A. Revised B.",
                "sentence_checks": [
                    {"source_sentence_index": 1, "voice_status": "pass", "meaning_status": "pass"},
                    {"source_sentence_index": 2, "voice_status": "pass", "meaning_status": "pass"},
                ],
            },
            {
                "task_id": "ow-2", "source_type": "other_writer_text",
                "source_text": "C.", "rewrite_text": "Revised C.",
                "sentence_checks": [
                    {"source_sentence_index": 1, "voice_status": "pass", "meaning_status": "pass"},
                ],
            },
        ]
        result = summarize_rows(rows)
        other = result["metrics_by_source_type"]["other_writer_text"]
        self.assertEqual(other["passing_source_sentence_count"], 3)
        self.assertAlmostEqual(other["unchanged_passing_fraction_micro"], 1 / 3)
        self.assertAlmostEqual(other["unchanged_passing_fraction_macro"], 0.25)
        self.assertEqual(result["metrics_by_source_type"]["ai_generated_text"]["status"], "no_data")
        self.assertEqual(result["metrics_by_source_type"]["own_rough_draft"]["status"], "no_data")
        self.assertFalse(result["thresholds_set"])

    def test_source_type_group_reports_incomplete_rows(self) -> None:
        result = summarize_rows([
            {
                "task_id": "complete", "source_type": "ai_generated_text",
                "source_text": "One.", "rewrite_text": "One.",
                "sentence_checks": [
                    {"source_sentence_index": 1, "voice_status": "pass", "meaning_status": "pass"},
                ],
            },
            {
                "task_id": "incomplete", "source_type": "ai_generated_text",
                "source_text": "Two.", "rewrite_text": "Two.", "sentence_checks": [],
            },
        ])
        metrics = result["metrics_by_source_type"]["ai_generated_text"]
        self.assertEqual(metrics["status"], "incomplete_sentence_checks")
        self.assertEqual(metrics["tasks_with_complete_checks"], 1)
        self.assertEqual(metrics["tasks_with_incomplete_checks"], 1)
        self.assertEqual(metrics["unchanged_passing_fraction_micro"], 1.0)


if __name__ == "__main__":
    unittest.main()

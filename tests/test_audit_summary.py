from __future__ import annotations

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from voicebench.audit_summary import parse_indexes, summarize


class HumanAuditSummaryTests(unittest.TestCase):
    def _write_csv(self, path: Path, rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            fieldnames = sorted({name for row in rows for name in row})
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def test_reports_micro_macro_and_stratified_human_metrics_without_thresholds(self) -> None:
        items = [
            {
                "audit_id": "M0-001",
                "exclude_from_calibration": "no",
                "exclusion_reason": "",
                "source_propositions": "S1 | S2 | S3",
                "preserved_source_proposition_indexes": "1, 3",
                "rewrite_propositions": "R1 | R2",
                "supported_rewrite_proposition_indexes": "1",
                "critical_meaning_error": "yes",
                "critical_error_type": "Negation",
                "notes": "",
            },
            {
                "audit_id": "M0-002",
                "exclude_from_calibration": "no",
                "exclusion_reason": "",
                "source_propositions": "S1 | S2",
                "preserved_source_proposition_indexes": "1 2",
                "rewrite_propositions": "R1 | R2",
                "supported_rewrite_proposition_indexes": "1; 2",
                "critical_meaning_error": "no",
                "critical_error_type": "",
                "notes": "",
            },
        ]
        pairs = [{
            "pair_id": "PAIR-001",
            "voice_preference": "left",
            "meaning_preference": "tie",
        }]
        key = [
            {"opaque_id": "M0-001", "kind": "item", "arm": "B", "k": "3", "writer_id": "W1"},
            {"opaque_id": "M0-002", "kind": "item", "arm": "B", "k": "5", "writer_id": "W2"},
            {"opaque_id": "PAIR-001", "kind": "pair", "left_arm": "B", "right_arm": "A"},
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            items_path, pairs_path, key_path, output_path = [root / name for name in (
                "items.csv", "pairs.csv", "key.csv", "results.json"
            )]
            self._write_csv(items_path, items)
            self._write_csv(pairs_path, pairs)
            self._write_csv(key_path, key)
            with redirect_stdout(io.StringIO()):
                result = summarize(items_path, pairs_path, key_path, output_path)
            self.assertTrue(output_path.is_file())

        self.assertEqual(result["status"], "complete_annotations")
        self.assertAlmostEqual(result["proposition_precision"], 0.75)
        self.assertAlmostEqual(result["proposition_recall"], 0.8)
        self.assertAlmostEqual(result["proposition_precision_macro"], 0.75)
        self.assertAlmostEqual(result["proposition_recall_macro"], (2 / 3 + 1) / 2)
        self.assertEqual(result["critical_error_decided_count"], 2)
        self.assertEqual(result["critical_error_uncertain_count"], 0)
        self.assertAlmostEqual(result["critical_error_rate_excluding_uncertain"], 0.5)
        self.assertEqual(result["human_metrics_by_k"]["3"]["critical_error_labels"], {"yes": 1})
        self.assertEqual(result["human_metrics_by_k"]["5"]["critical_error_labels"], {"no": 1})
        self.assertFalse(result["thresholds_set"])

    def test_duplicate_and_out_of_range_indexes_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_indexes("1, 1", 2, "preserved", "M0-001")
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            parse_indexes("3", 2, "preserved", "M0-001")


if __name__ == "__main__":
    unittest.main()

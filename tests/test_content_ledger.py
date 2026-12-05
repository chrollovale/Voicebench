from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from voicebench.content_ledger import build_content_ledger, check_protected_span_preservation


class ContentLedgerTests(unittest.TestCase):
    def test_ledger_shape_matches_the_versioned_schema(self):
        root = Path(__file__).resolve().parents[1]
        schema = json.loads((root / "schemas/content_ledger.schema.json").read_text(encoding="utf-8"))
        ledger = build_content_ledger("Some people may qualify on May 3, 2026.")
        self.assertEqual(set(ledger), set(schema["properties"]))
        proposition_schema = schema["$defs"]["proposition"]
        self.assertEqual(set(ledger["propositions"][0]), set(proposition_schema["properties"]))
        span_schema = schema["$defs"]["protectedSpan"]
        self.assertTrue(all(set(span) == set(span_schema["properties"]) for span in ledger["protected_spans"]))

    def test_sentence_candidates_have_stable_evidence_offsets_and_hashes(self):
        source = "Some homes might not qualify. The storm caused delays because roads flooded."
        ledger = build_content_ledger(source)
        self.assertEqual(ledger["source_sha256"], hashlib.sha256(source.encode()).hexdigest())
        self.assertEqual(len(ledger["propositions"]), 2)
        first, second = ledger["propositions"]
        self.assertEqual(source[first["evidence"]["char_start"]:first["evidence"]["char_end"]], first["text"])
        self.assertEqual(first["evidence"]["quote_sha256"], hashlib.sha256(first["text"].encode()).hexdigest())
        self.assertEqual(first["polarity"], "negative")
        self.assertEqual(first["modality"], "possible")
        self.assertIn("some", first["quantifiers"])
        self.assertIn("might", first["hedges"])
        self.assertIn("caused", second["causal_links"])
        self.assertEqual(ledger, build_content_ledger(source))

    def test_protected_spans_include_dates_units_quotes_urls_code_and_markdown(self):
        source = '# Plan\n\nOn May 3, 2026, Sara moved 1,200 files in 2 GB. Keep `wait()` and "stop". Visit https://example.org/guide.'
        ledger = build_content_ledger(source)
        kinds = {span["kind"] for span in ledger["protected_spans"]}
        self.assertTrue({"date", "number", "unit", "quote", "url", "code", "markdown", "entity"}.issubset(kinds))
        for span in ledger["protected_spans"]:
            self.assertEqual(source[span["char_start"]:span["char_end"]], span["text"])
            self.assertLess(span["char_start"], span["char_end"])
        sara = next(span for span in ledger["protected_spans"] if span["kind"] == "entity" and span["text"] == "Sara")
        self.assertFalse(sara["must_preserve"], "capitalized-name extraction is evidence only, not a reliable name recognizer")

    def test_literal_guard_flags_changed_protected_spans_with_sentence_pointers(self):
        source = '# Plan\n\nThe file is 1,200 MB. Keep `wait()` and "stop". Visit https://example.org/guide.'
        rewrite = 'Other\n\nThe file is 1200 GB. Keep `sleep()` and "go". Visit https://example.net/guide.'
        ledger = build_content_ledger(source)
        findings = check_protected_span_preservation(ledger, rewrite)
        categories = {issue["category"] for issue in findings}
        self.assertTrue(any("markdown" in category for category in categories))
        self.assertTrue(any("unit" in category for category in categories))
        self.assertTrue(any("code" in category for category in categories))
        self.assertTrue(any("quote" in category for category in categories))
        self.assertTrue(any("url" in category for category in categories))
        self.assertTrue(all(issue["severity"] == "major" for issue in findings))
        self.assertTrue(all(issue["source_sentence"] is not None for issue in findings))

    def test_equivalent_number_formatting_and_exact_spans_are_not_flagged(self):
        source = 'The trip is 1,200 miles. Use https://example.org/route.'
        rewrite = 'The trip is 1200 miles. Use https://example.org/route.'
        findings = check_protected_span_preservation(build_content_ledger(source), rewrite)
        self.assertEqual(findings, [])

    def test_multiple_occurrences_must_be_preserved(self):
        source = "The fee is 5 dollars. A second fee is 5 dollars."
        rewrite = "The fee is 5 dollars. A second fee is not shown."
        findings = check_protected_span_preservation(build_content_ledger(source), rewrite)
        numbers = [issue for issue in findings if issue["category"] == "Protected number missing or changed"]
        self.assertEqual(len(numbers), 1)

    def test_date_change_has_sentence_evidence_pointer(self):
        findings = check_protected_span_preservation(
            build_content_ledger("The permit begins on May 3, 2026."),
            "The permit begins on May 4, 2026.",
        )
        date_issues = [issue for issue in findings if issue["category"] == "Protected date missing or changed"]
        self.assertEqual(len(date_issues), 1)
        self.assertEqual(date_issues[0]["source_sentence"], 1)

    def test_unambiguous_date_formatting_is_normalized_without_flagging(self):
        pairs = [
            ("The meeting is on 2026-12-05.", "The meeting is on December 5, 2026."),
            ("The deadline is 13/02/2026.", "The deadline is February 13, 2026."),
            ("The visit is on May 3.", "The visit is on May 03."),
        ]
        for source, rewrite in pairs:
            with self.subTest(source=source, rewrite=rewrite):
                self.assertEqual(
                    check_protected_span_preservation(build_content_ledger(source), rewrite),
                    [],
                )

    def test_ambiguous_numeric_date_is_not_guessed_as_a_locale(self):
        findings = check_protected_span_preservation(
            build_content_ledger("The meeting is on 03/04/2026."),
            "The meeting is on March 4, 2026.",
        )
        self.assertTrue(any(issue["category"] == "Protected date missing or changed" for issue in findings))


if __name__ == "__main__":
    unittest.main()

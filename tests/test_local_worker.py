from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from voicebench.local_worker import (
    build_meaning_check_prompt,
    build_prompt,
    parse_meaning_check,
    parse_samples,
    record_attestation,
    split_source_into_chunks,
    validate_request,
)


class WordTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "\n".join(message["content"] for message in messages)


class LocalWorkerTests(unittest.TestCase):
    def test_parses_three_sample_blocks(self) -> None:
        samples = parse_samples("one\n--- SAMPLE ---\ntwo\n--- sample ---\nthree")
        self.assertEqual(samples, ["one", "two", "three"])

    def test_validation_rejects_unattested_or_out_of_scope_profiles(self) -> None:
        request = {
            "scope": "My own writing",
            "attested": True,
            "intensity": "Standard",
            "minimal_edit": True,
            "profile_text": "one\n--- SAMPLE ---\ntwo\n--- SAMPLE ---\nthree",
            "source_text": "A short source article.",
        }
        samples, source, intensity, minimal_edit, scope = validate_request(request)
        self.assertEqual(len(samples), 3)
        self.assertEqual(source, "A short source article.")
        self.assertEqual(intensity, "Standard")
        self.assertTrue(minimal_edit)
        self.assertEqual(scope, "My own writing")

        request["attested"] = False
        with self.assertRaisesRegex(ValueError, "attestation"):
            validate_request(request)
        request["attested"] = True
        request["scope"] = "Public figure"
        with self.assertRaisesRegex(ValueError, "Choose your own writing"):
            validate_request(request)

    def test_source_chunking_keeps_paragraphs_whole_when_possible(self) -> None:
        tokenizer = WordTokenizer()
        chunks = split_source_into_chunks("one two\n\nthree four five\n\nsix", tokenizer, max_tokens=4)
        self.assertEqual(chunks, ["one two", "three four five\n\nsix"])

    def test_long_paragraph_is_split_within_token_budget(self) -> None:
        tokenizer = WordTokenizer()
        chunks = split_source_into_chunks("one two three four five six seven", tokenizer, max_tokens=3)
        self.assertEqual(chunks, ["one two three", "four five six", "seven"])

    def test_prompt_keeps_source_and_style_evidence_roles_separate(self) -> None:
        prompt = build_prompt(WordTokenizer(), ["Sample voice."], "New source.", "Light", True)
        self.assertIn("Reference samples begin below", prompt)
        self.assertIn("Rewrite only the source passage", prompt)
        self.assertIn("prompt-level minimal-edit guidance", prompt)
        self.assertIn("New source.", prompt)

    def test_meaning_check_prompt_compares_only_source_and_rewrite(self) -> None:
        prompt = build_meaning_check_prompt(
            WordTokenizer(),
            "The meeting starts at nine.",
            "The meeting starts at ten.",
        )
        self.assertIn("semantic-preservation reviewer", prompt)
        self.assertIn('"source": "The meeting starts at nine."', prompt)
        self.assertIn('"rewrite": "The meeting starts at ten."', prompt)

    def test_meaning_check_pass_requires_empty_issue_list(self) -> None:
        result = parse_meaning_check('{"status":"pass","issues":[]}')
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["issues"], [])

    def test_meaning_check_issue_forces_review_even_if_model_says_pass(self) -> None:
        result = parse_meaning_check(
            '{"status":"pass","issues":[{"severity":"critical",'
            '"category":"Time","source_evidence":"at nine",'
            '"rewrite_evidence":"at ten",'
            '"explanation":"The time changed."}]}'
        )
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["issues"][0]["severity"], "critical")

    def test_malformed_meaning_check_fails_closed(self) -> None:
        result = parse_meaning_check("not JSON")
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("manually", result["summary"])

    def test_attestation_persists_only_scope_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = record_attestation("Fictional voice", 3, Path(temp_dir))
            record = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertEqual(record["scope"], "Fictional voice")
            self.assertEqual(record["sample_count"], 3)
            self.assertFalse(record["proof_verified"])
            self.assertNotIn("samples", record)
            self.assertNotIn("source", record)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from voicebench.style_dossier import build_style_dossier, compact_style_dossier_for_prompt


class StyleDossierTests(unittest.TestCase):
    def test_dossier_matches_versioned_schema_shape_without_sample_text(self):
        root = Path(__file__).resolve().parents[1]
        schema = json.loads((root / "schemas/voice_dossier.schema.json").read_text(encoding="utf-8"))
        source = "I sometimes ask a question? But I also use an aside (when useful)."
        dossier = build_style_dossier([source] * 3, "Fictional voice", profile_id="profile-test")

        self.assertEqual(set(dossier), set(schema["properties"]))
        self.assertEqual(set(dossier["consent"]), set(schema["properties"]["consent"]["properties"]))
        self.assertEqual(set(dossier["language"]), set(schema["properties"]["language"]["properties"]))
        self.assertEqual(set(dossier["sample_set"]), set(schema["properties"]["sample_set"]["properties"]))
        trait_keys = set(schema["$defs"]["trait"]["properties"])
        evidence_keys = set(schema["$defs"]["evidenceRef"]["properties"])
        distribution_keys = set(schema["properties"]["distributions"]["items"]["properties"])
        quirk_policy_schema = schema["properties"]["quirk_policy"]["properties"]
        self.assertTrue(all(set(trait) == trait_keys for trait in dossier["traits"]))
        self.assertTrue(all(set(distribution) == distribution_keys for distribution in dossier["distributions"]))
        self.assertTrue(all(set(ref) == evidence_keys for trait in dossier["traits"] for ref in trait["evidence"]))
        self.assertEqual(set(dossier["quirk_policy"]), set(quirk_policy_schema))
        self.assertTrue(all(set(item) == set(quirk_policy_schema["traits"]["items"]["properties"]) for item in dossier["quirk_policy"]["traits"]))
        self.assertEqual(dossier["language"]["primary"], ["und"], "language is not guessed from a few tokens")
        self.assertEqual(dossier["language"]["script"], ["Latin"])
        self.assertNotIn(source, json.dumps(dossier))
        self.assertEqual(dossier["consent"]["basis"], "fictional_voice")

    def test_prompt_dossier_is_compact_and_keeps_representative_evidence(self):
        samples = [
            "I often write with a pause. However, I keep the next thought simple.",
            "I often wait before answering. However, I return to the point slowly.",
            "I often leave room for an example. Because the question matters, I take my time.",
            "I often start with a small note. But I end with a question?",
        ]
        dossier = build_style_dossier(samples, "Fictional voice", profile_id="profile-compact")
        compact = compact_style_dossier_for_prompt(dossier)

        self.assertEqual(compact["profile_id"], dossier["profile_id"])
        self.assertEqual(compact["sample_set"]["sample_count"], 4)
        self.assertNotIn("consent", compact)
        self.assertEqual(len(dossier["distributions"][0]["evidence"]), 4)
        self.assertTrue(all(len(item["evidence"]) <= 2 for item in compact["traits"]))
        self.assertNotIn(json.dumps(dossier["consent"]), json.dumps(compact))

    def test_trait_evidence_points_to_exact_sample_spans(self):
        samples = [
            "I might stay. We can decide tomorrow.",
            "But I would rather wait. Perhaps we can call later.",
            "I often take the long route. It gives me time.",
        ]
        dossier = build_style_dossier(samples, "My own writing", profile_id="profile-evidence")
        evidence_refs = [ref for trait in dossier["traits"] for ref in trait["evidence"]]
        self.assertTrue(evidence_refs)
        for ref in evidence_refs:
            sample_index = int(ref["sample_id"].split("-")[-1]) - 1
            excerpt = samples[sample_index][ref["char_start"]:ref["char_end"]]
            self.assertTrue(excerpt)
            self.assertEqual(ref["quote_sha256"], hashlib.sha256(excerpt.encode()).hexdigest())

    def test_k_dependent_quirk_rate_has_beta_interval_and_soft_cap_at_k_three(self):
        samples = [
            "The path is open—at least today.",
            "The gate is closed today.",
            "The road is quiet today.",
        ]
        dossier = build_style_dossier(samples, "Fictional voice", profile_id="profile-k3")
        quirk = next(item for item in dossier["quirk_policy"]["traits"] if item["trait_id"] == "em_dash")
        alpha = 1 + 0.25
        beta = 1 + 0.5
        posterior_mean = alpha / (alpha + beta)
        self.assertEqual(dossier["quirk_policy"]["policy_id"], "k_dependent")
        self.assertEqual(dossier["quirk_policy"]["k"], 3)
        self.assertAlmostEqual(quirk["observed_rate"], 1 / 3, places=4)
        self.assertAlmostEqual(
            quirk["application_rate_cap"], min(posterior_mean, 1 / 3) / 2, places=4
        )
        self.assertGreater(quirk["interval"][1] - quirk["interval"][0], 0.6)
        self.assertEqual(quirk["effective_observations"], 0.75)
        self.assertEqual(quirk["source_cluster_ids"], ["source-1"])
        self.assertTrue(quirk["rhetorical_roles"])

    def test_recurrence_requires_three_independent_samples_and_k_at_least_four(self):
        samples = [
            "I write a short note.",
            "We keep this brief.",
            "My next thought is simple.",
            "The last sample has no first person.",
        ]
        dossier = build_style_dossier(samples, "Explicitly consented writing", profile_id="profile-k4")
        trait = next(item for item in dossier["traits"] if item["trait_id"] == "first_person_reference")
        self.assertEqual(trait["status"], "supported")
        self.assertEqual(trait["confidence"], 0.75)
        one_off = build_style_dossier(
            ["This is quiet—today.", "A plain sentence.", "Another plain sentence.", "One more plain sentence."],
            "Fictional voice",
            profile_id="profile-one-off",
        )
        one_off_quirk = next(item for item in one_off["quirk_policy"]["traits"] if item["trait_id"] == "em_dash")
        self.assertEqual(one_off_quirk["application_rate_cap"], 0.0)

    def test_low_k_sentence_chunks_add_discounted_pseudo_independent_evidence(self):
        long_sample = " ".join([
            "The air is calm—today.",
            "The garden is still.",
            "The path is quiet.",
            "The morning feels cool.",
            "A bird calls nearby.",
            "The leaves move softly.",
            "The light stays gentle.",
            "The bench is empty.",
            "I walk home slowly.",
        ])
        dossier = build_style_dossier([long_sample], "Fictional voice", profile_id="profile-long-k1")
        quirk = next(item for item in dossier["quirk_policy"]["traits"] if item["trait_id"] == "em_dash")

        self.assertEqual(dossier["quirk_policy"]["k"], 1)
        self.assertEqual(quirk["effective_observations"], 0.5)
        self.assertAlmostEqual(quirk["observed_rate"], 1 / 3, places=4)
        self.assertEqual(quirk["source_cluster_ids"], ["source-1"])
        self.assertLessEqual(quirk["application_rate_cap"], quirk["observed_rate"] * 0.5 + 0.0001)

    def test_small_sample_trait_remains_tentative_and_profile_id_is_not_text_hash(self):
        samples = ["I start with a quiet sentence."] * 3
        dossier = build_style_dossier(samples, "My own writing")
        trait = next(item for item in dossier["traits"] if item["trait_id"] == "first_person_reference")
        self.assertEqual(trait["status"], "tentative")
        self.assertTrue(dossier["profile_id"].startswith("profile-"))
        self.assertNotEqual(dossier["profile_id"], "profile-" + hashlib.sha256(json.dumps({"samples": samples, "scope": "My own writing"}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16])

    def test_duplicate_samples_share_a_source_cluster_and_do_not_inflate_k(self):
        sample = "I keep one small aside (when it helps)."
        dossier = build_style_dossier([sample, sample, sample], "Fictional voice", profile_id="profile-duplicates")
        quirk = next(item for item in dossier["quirk_policy"]["traits"] if item["trait_id"] == "parenthetical_asides")
        self.assertEqual(dossier["sample_set"]["sample_count"], 3)
        self.assertEqual(dossier["sample_set"]["source_clusters"], ["source-1"] * 3)
        self.assertEqual(quirk["effective_observations"], 0.25)
        self.assertEqual(quirk["source_cluster_ids"], ["source-1"])
        self.assertEqual(quirk["application_rate_cap"], 0.2778)

    def test_empty_samples_and_unknown_consent_scope_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            build_style_dossier([""], "Fictional voice")
        with self.assertRaisesRegex(ValueError, "scope"):
            build_style_dossier(["A sample."], "Unverified writing")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

from voicebench.nli_verifier import (
    LocalNliVerifier,
    contradiction_alignment_score,
    lexical_candidate_score,
    retrieve_context_pairs,
    retrieve_sentence_pairs,
    split_sentences,
)


class FakeModel:
    class Config:
        id2label = {0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL"}

    config = Config()

    def eval(self):
        return self


class FakeNliVerifier(LocalNliVerifier):
    def __init__(self):
        super().__init__(tokenizer=None, model=FakeModel())

    def score_pairs(self, pairs):
        results = []
        for premise, hypothesis in pairs:
            normalized_premise = " ".join(premise.casefold().split())
            normalized_hypothesis = " ".join(hypothesis.casefold().split())
            if normalized_premise == normalized_hypothesis:
                results.append({"contradiction": 0.0, "entailment": 0.99, "neutral": 0.01})
            elif ("does not" in normalized_premise) != ("does not" in normalized_hypothesis):
                results.append({"contradiction": 0.99, "entailment": 0.0, "neutral": 0.01})
            elif len(_terms_for_test(premise) & _terms_for_test(hypothesis)) >= 2:
                results.append({"contradiction": 0.0, "entailment": 0.98, "neutral": 0.02})
            else:
                results.append({"contradiction": 0.0, "entailment": 0.01, "neutral": 0.99})
        return results


class MisalignmentTrapVerifier(FakeNliVerifier):
    def score_pairs(self, pairs):
        results = []
        for premise, hypothesis in pairs:
            normalized_pair = (premise.casefold(), hypothesis.casefold())
            if (
                "the garden opens" in normalized_pair[0] and "the gate closes" in normalized_pair[1]
            ) or (
                "the gate closes" in normalized_pair[0] and "the garden opens" in normalized_pair[1]
            ):
                results.append({"contradiction": 0.99, "entailment": 0.0, "neutral": 0.01})
            else:
                results.extend(super().score_pairs([(premise, hypothesis)]))
        return results


class SplitClaimVerifier(FakeNliVerifier):
    def score_pairs(self, pairs):
        results = []
        for premise, hypothesis in pairs:
            premise = premise.casefold()
            hypothesis = hypothesis.casefold()
            premise_has_claims = "signed form" in premise and "two photographs" in premise
            hypothesis_has_one_claim = "signed form" in hypothesis or "two photographs" in hypothesis
            if premise_has_claims and hypothesis_has_one_claim:
                entailment = 0.98
            else:
                entailment = 0.01
            results.append({"contradiction": 0.0, "entailment": entailment, "neutral": 1 - entailment})
        return results


def _terms_for_test(text: str) -> set[str]:
    return {word.casefold().strip(".,!?;:") for word in text.split() if len(word) > 2}


class NliVerifierTests(unittest.TestCase):
    def test_sentence_split_keeps_text_and_paragraph_boundaries(self):
        self.assertEqual(
            split_sentences("First sentence.\nSecond sentence! Third sentence?"),
            ["First sentence.", "Second sentence!", "Third sentence?"],
        )

    def test_retrieval_returns_bounded_candidate_alignments_for_each_side(self):
        source = ["North Hall opens in May.", "Residents apply at the office."]
        rewrite = ["Residents should apply at the office.", "North Hall opens in May."]
        pairs = retrieve_sentence_pairs(source, rewrite, top_k=1)
        self.assertEqual(set(pairs), {(0, 1), (1, 0)})

    def test_context_retrieval_is_adjacent_and_respects_pair_cap(self):
        source = ["North Hall opens in May.", "Residents apply at the office.", "The permit lasts a year."]
        rewrite = ["Residents apply at the office.", "North Hall opens in May.", "The permit lasts one year."]
        pairs = retrieve_context_pairs(
            source,
            rewrite,
            source_indexes={0, 1, 2},
            rewrite_indexes={0, 1, 2},
            top_k=3,
            max_pairs=2,
            min_alignment_score=0.0,
        )
        self.assertLessEqual(len(pairs), 2)
        for source_indexes, rewrite_indexes, _ in pairs:
            self.assertIn(len(source_indexes), {1, 2, 3})
            self.assertIn(len(rewrite_indexes), {1, 2, 3})
            self.assertTrue(len(source_indexes) > 1 or len(rewrite_indexes) > 1)
            for indexes in (source_indexes, rewrite_indexes):
                if len(indexes) > 1:
                    self.assertEqual(list(indexes), list(range(indexes[0], indexes[-1] + 1)))

    def test_context_retrieval_checks_both_source_and_rewrite_windows(self):
        source = ["A signed form is required.", "Two photographs are required."]
        rewrite = ["A signed form is needed.", "Two photographs are needed."]
        source_contexts = retrieve_context_pairs(
            source,
            rewrite,
            source_indexes={0},
            rewrite_indexes=set(),
            min_alignment_score=0.0,
        )
        rewrite_contexts = retrieve_context_pairs(
            source,
            rewrite,
            source_indexes=set(),
            rewrite_indexes={0},
            min_alignment_score=0.0,
        )
        self.assertTrue(source_contexts)
        self.assertTrue(rewrite_contexts)
        self.assertTrue(all(len(source_indexes) == 1 and len(rewrite_indexes) > 1
                            for source_indexes, rewrite_indexes, _ in source_contexts))
        self.assertTrue(all(len(source_indexes) > 1 and len(rewrite_indexes) == 1
                            for source_indexes, rewrite_indexes, _ in rewrite_contexts))

    def test_no_content_overlap_cannot_create_a_contradiction_alignment(self):
        self.assertEqual(
            lexical_candidate_score("The garden opens at nine on Saturday.", "The gate closes at noon."),
            0.0,
        )
        self.assertEqual(
            contradiction_alignment_score("The garden opens at nine on Saturday.", "The gate closes at noon."),
            0.0,
        )

    def test_split_and_merged_claims_do_not_trigger_unrelated_contradictions(self):
        source = "The garden opens at nine on Saturday. Visitors should bring water, and the gate closes at noon."
        rewrite = "The garden opens at nine on Saturday, and visitors should bring water. The gate closes at noon."
        result = MisalignmentTrapVerifier().verify(source, rewrite)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["issues"], [])

    def test_bidirectional_alignment_detects_a_dropped_sentence(self):
        result = FakeNliVerifier().verify(
            "The permit begins in May. Residents apply at the office.",
            "The permit begins in May.",
        )
        self.assertEqual(result["status"], "review")
        self.assertTrue(any("omitted" in issue["category"].lower() for issue in result["issues"]))
        coverage = result["sentence_coverage"]
        self.assertFalse(coverage["calibrated"])
        self.assertEqual(coverage["source_sentence_count"], 2)
        self.assertEqual(coverage["source_covered_sentence_count"], 1)
        self.assertEqual(coverage["source_sentence_coverage"], 0.5)
        self.assertEqual(coverage["rewrite_sentence_support"], 1.0)

    def test_adjacent_context_can_recover_a_claim_split_across_rewrite_sentences(self):
        result = SplitClaimVerifier().verify(
            "The project requires a signed form and two photographs.",
            "The project requires a signed form. The project also requires two photographs.",
        )
        self.assertEqual(result["status"], "passed")
        self.assertGreater(result["cross_sentence_pair_count"], 0)
        self.assertEqual(result["sentence_coverage"]["source_sentence_coverage"], 1.0)
        self.assertEqual(result["sentence_coverage"]["rewrite_sentence_support"], 1.0)

    def test_bidirectional_alignment_detects_an_added_claim(self):
        result = FakeNliVerifier().verify(
            "The room has a north-facing window.",
            "The room has a north-facing window. It stays warm in winter.",
        )
        self.assertEqual(result["status"], "review")
        self.assertTrue(any("added claim" in issue["category"].lower() for issue in result["issues"]))
        coverage = result["sentence_coverage"]
        self.assertEqual(coverage["source_sentence_coverage"], 1.0)
        self.assertEqual(coverage["rewrite_sentence_support"], 0.5)

    def test_contradiction_signal_is_never_marked_critical(self):
        result = FakeNliVerifier().verify(
            "The valve does not close when the sensor is active.",
            "The valve closes when the sensor is active.",
        )
        self.assertTrue(any(issue["category"] == "Possible contradiction" for issue in result["issues"]))
        self.assertTrue(all(issue["severity"] != "critical" for issue in result["issues"]))

    def test_human_calibration_is_not_implied_by_a_clean_result(self):
        result = FakeNliVerifier().verify("The trail is 4 miles long.", "The trail is 4 miles long.")
        self.assertEqual(result["status"], "passed")
        self.assertIn("uncalibrated", result["summary"])

    def test_unrelated_sentence_pairs_do_not_contradict_an_exact_multisentence_copy(self):
        source = "The garden opens at nine on Saturday. Visitors should bring water, and the gate closes at noon."
        result = FakeNliVerifier().verify(source, source)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["issues"], [])

    def test_sentence_limit_fails_closed(self):
        source = " ".join(f"Sentence {i}." for i in range(65))
        result = FakeNliVerifier().verify(source, "A short rewrite.")
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["call_count"], 0)
        self.assertEqual(result["sentence_coverage"]["status"], "unavailable")
        self.assertIsNone(result["sentence_coverage"]["source_sentence_coverage"])


if __name__ == "__main__":
    unittest.main()

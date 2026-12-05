from __future__ import annotations

import unittest

from voicebench.nli_verifier import LocalNliVerifier, retrieve_sentence_pairs, split_sentences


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

    def test_bidirectional_alignment_detects_a_dropped_sentence(self):
        result = FakeNliVerifier().verify(
            "The permit begins in May. Residents apply at the office.",
            "The permit begins in May.",
        )
        self.assertEqual(result["status"], "review")
        self.assertTrue(any("omitted" in issue["category"].lower() for issue in result["issues"]))

    def test_bidirectional_alignment_detects_an_added_claim(self):
        result = FakeNliVerifier().verify(
            "The room has a north-facing window.",
            "The room has a north-facing window. It stays warm in winter.",
        )
        self.assertEqual(result["status"], "review")
        self.assertTrue(any("added claim" in issue["category"].lower() for issue in result["issues"]))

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


if __name__ == "__main__":
    unittest.main()

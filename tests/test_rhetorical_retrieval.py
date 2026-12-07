import json
import unittest

from voicebench.rhetorical_retrieval import build_retrieval_index, retrieve_role_examples
from voicebench.tier0_retrieval_runner import make_prompt


class SimpleTokenizer:
    def encode(self, text):
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "\n".join(message["content"] for message in messages)


class RhetoricalRetrievalTests(unittest.TestCase):
    def test_retrieval_matches_rhetorical_role_and_keeps_cluster_diversity(self):
        samples = [
            "The room was quiet. However, I kept writing through the night.",
            "The street was empty. However, I stayed outside a little longer.",
            "The kettle was warm. Because the morning had settled, I wrote slowly.",
        ]
        result = retrieve_role_examples(
            build_retrieval_index(samples), "The train waited. However, the station was empty."
        )

        self.assertGreaterEqual(len(result["examples"]), 1)
        self.assertIn(
            "contrast", {item["rhetorical_role"] for item in result["examples"]}
        )
        self.assertEqual(
            len({item["sample_id"] for item in result["examples"]}),
            len(result["examples"]),
        )
        self.assertTrue(all(0.0 <= item["style_similarity"] <= 1.0 for item in result["examples"]))

    def test_duplicate_samples_do_not_appear_as_independent_examples(self):
        repeated = "However, I kept the small notebook beside me."
        result = retrieve_role_examples(
            build_retrieval_index([repeated, repeated, "However, I left the window open."]),
            "However, the train arrived later.",
        )

        self.assertEqual(len(result["examples"]), 2)
        self.assertEqual(len({item["sample_id"] for item in result["examples"]}), 2)
        self.assertEqual(len({item["retrieval_id"] for item in result["examples"]}), 2)

    def test_topic_swap_does_not_change_retrieval_ids_or_ranking(self):
        samples = [
            "I thought about the old garden, but I kept walking.",
            "I thought about the quiet station, but I kept reading.",
            "The blue cup stayed on the table.",
        ]
        index = build_retrieval_index(samples)
        original = retrieve_role_examples(index, "I remembered the mountain, but I kept moving.")
        swapped = retrieve_role_examples(index, "I remembered the harbor, but I kept waiting.")

        self.assertEqual(
            [item["retrieval_id"] for item in original["examples"]],
            [item["retrieval_id"] for item in swapped["examples"]],
        )
        self.assertEqual(
            [item["style_similarity"] for item in original["examples"]],
            [item["style_similarity"] for item in swapped["examples"]],
        )

    def test_trace_metadata_contains_no_sample_text(self):
        result = retrieve_role_examples(
            build_retrieval_index(["However, I left the small window open."]),
            "However, the train arrived.",
        )
        for row in result["retrievals"]:
            self.assertNotIn("text", row)
            self.assertIn("retrieval_id", row)
            self.assertIn("source_cluster_id", row)

    def test_dev_prompt_is_deterministic_for_restartable_cache_keys(self):
        task = {
            "task_id": "short-dev-1",
            "profile_samples": [
                "The room was quiet. However, I stayed a little longer.",
                "The walk was short. However, I kept thinking about it.",
                "The morning was cold. Because the rain stopped, I went outside.",
            ],
            "source_text": "The station was empty. However, the lights remained on.",
        }
        first = make_prompt(task, 3, SimpleTokenizer())
        second = make_prompt(task, 3, SimpleTokenizer())

        self.assertEqual(first, second)
        payload = json.loads(first[0].split("DATA_JSON:\n", 1)[1])
        self.assertNotIn("consent", payload["style_dossier"])


if __name__ == "__main__":
    unittest.main()

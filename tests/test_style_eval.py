import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

from voicebench.output_validation import evaluation_output_issue
from voicebench.style_eval import compute_metrics, embed_all, evaluate, load_embedding_cache, sha


class FakeEncoder:
    def __init__(self, fail_on_call=None):
        self.fail_on_call = fail_on_call
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("simulated encoder interruption")
        return np.asarray([[len(text), sum(map(ord, text))] for text in texts], dtype=np.float32)


class EmbeddingCacheTests(unittest.TestCase):
    def test_output_validation_rejects_prompt_echo_but_keeps_plain_rewrites(self):
        self.assertIsNone(evaluation_output_issue("A plain rewritten passage."))
        self.assertEqual(
            evaluation_output_issue('```json\n{"source_passage":"echoed input"}\n```'),
            "prompt_echo",
        )
        self.assertEqual(
            evaluation_output_issue('```json\n{"sentence":"rewritten text","polarity":"asserted"}\n```'),
            "structured_output",
        )
        self.assertEqual(
            evaluation_output_issue('{"sentence":"rewritten text","polarity":'),
            "structured_output",
        )
        self.assertEqual(
            evaluation_output_issue('```json\n{"sentence":"rewritten text"\n```'),
            "structured_output",
        )
        self.assertEqual(
            evaluation_output_issue('```json\n{"sentence":"rewritten text"'),
            "structured_output",
        )
        self.assertEqual(evaluation_output_issue("   "), "empty_output")

    def test_writes_incremental_batches_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "embeddings.jsonl"
            encoder = FakeEncoder()
            with redirect_stderr(io.StringIO()):
                vectors = embed_all(
                    encoder,
                    ["alpha", "beta", "gamma", "alpha"],
                    cache_path,
                    "fake-model",
                    "revision-1",
                    text_batch_size=2,
                )

            self.assertEqual(len(vectors), 3)
            self.assertEqual([len(batch) for batch in encoder.calls], [2, 1])
            self.assertEqual(len(cache_path.read_text(encoding="utf-8").splitlines()), 3)

            second_encoder = FakeEncoder()
            with redirect_stderr(io.StringIO()):
                cached = embed_all(
                    second_encoder,
                    ["alpha", "beta", "gamma"],
                    cache_path,
                    "fake-model",
                    "revision-1",
                    text_batch_size=2,
                )
            self.assertEqual(second_encoder.calls, [])
            for text in ["alpha", "beta", "gamma"]:
                np.testing.assert_array_equal(vectors[sha(text)], cached[sha(text)])

    def test_interrupted_run_resumes_from_completed_batches(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "embeddings.jsonl"
            interrupted_encoder = FakeEncoder(fail_on_call=2)
            with redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "simulated encoder interruption"):
                    embed_all(
                        interrupted_encoder,
                        ["alpha", "beta", "gamma", "delta"],
                        cache_path,
                        "fake-model",
                        "revision-1",
                        text_batch_size=2,
                    )

            partial = load_embedding_cache(cache_path, "fake-model", "revision-1")
            self.assertEqual(set(partial), {sha("alpha"), sha("beta")})

            resumed_encoder = FakeEncoder()
            with redirect_stderr(io.StringIO()):
                complete = embed_all(
                    resumed_encoder,
                    ["alpha", "beta", "gamma", "delta"],
                    cache_path,
                    "fake-model",
                    "revision-1",
                    text_batch_size=2,
                )
            self.assertEqual(resumed_encoder.calls, [["gamma", "delta"]])
            self.assertEqual(len(complete), 4)

    def test_discards_only_a_truncated_trailing_cache_record(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "embeddings.jsonl"
            cache_path.write_text(
                '{"model_id":"fake-model","revision":"revision-1",'
                '"text_sha256":"known","embedding":[1.0,2.0]}\n'
                '{"model_id":"fake-model"',
                encoding="utf-8",
            )
            cache = load_embedding_cache(cache_path, "fake-model", "revision-1")
            self.assertEqual(cache, {"known": [1.0, 2.0]})

    def test_rejects_zero_batch_size(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "must be positive"):
                embed_all(FakeEncoder(), ["sample"], Path(temp_dir) / "cache.jsonl", "m", "r", text_batch_size=0)

    def test_retrieval_experiment_cannot_score_locked_test_split(self):
        with self.assertRaisesRegex(ValueError, "restricted to the short-text dev split"):
            evaluate("test", "star", retrieval_experiment=True)

    def test_style_metrics_include_retrieval_arm(self):
        tasks = [
            {
                "task_id": f"task-{writer}",
                "writer_id": writer,
                "profile_samples": [f"profile-{writer}"],
                "heldout_references": [f"reference-{writer}-a", f"reference-{writer}-b"],
                "source_words": 2,
            }
            for writer in ["w1", "w2"]
        ]
        records = []
        for task in tasks:
            for arm, k in [
                ("A_zero_shot_one_line", 0),
                ("B_naive_few_shot", 1),
                ("E_rhetorical_role_retrieval", 1),
                ("F_dossier_only_control", 1),
            ]:
                records.append(
                    {
                        "task_id": task["task_id"],
                        "writer_id": task["writer_id"],
                        "voice_target_id": task["writer_id"],
                        "arm": arm,
                        "k": k,
                        "output": f"{arm}-{task['writer_id']}",
                        "latency_seconds": 1.0,
                        "output_tokens": 4,
                    }
                )
        records.append(
            {
                "task_id": tasks[0]["task_id"],
                "writer_id": tasks[0]["writer_id"],
                "voice_target_id": tasks[0]["writer_id"],
                "arm": "E_rhetorical_role_retrieval",
                "k": 1,
                "output": '```json {"source_passage":"echoed data"}```',
                "latency_seconds": 1.0,
                "output_tokens": 4,
            }
        )
        texts = [
            text
            for task in tasks
            for text in [*task["profile_samples"], *task["heldout_references"]]
        ] + [record["output"] for record in records]
        vectors = {
            sha(text): np.asarray([index + 1.0, 1.0], dtype=np.float32)
            for index, text in enumerate(dict.fromkeys(texts))
        }

        metrics = compute_metrics(tasks, records, vectors, "fake")

        self.assertIn("E_rhetorical_role_retrieval", metrics["arms"])
        self.assertIn("F_dossier_only_control", metrics["arms"])
        self.assertEqual(
            metrics["arms"]["E_rhetorical_role_retrieval"]["1"]["n_generations"], 2
        )
        self.assertEqual(
            metrics["arms"]["F_dossier_only_control"]["1"]["n_generations"], 2
        )
        paired = metrics["paired_unseen_reference_pair_accuracy_differences"]
        self.assertIn(
            "E_rhetorical_role_retrieval_minus_F_dossier_only_control", paired
        )
        self.assertEqual(
            paired[
                "E_rhetorical_role_retrieval_minus_F_dossier_only_control"
            ]["1"]["n_writers"],
            2,
        )
        self.assertEqual(metrics["excluded_invalid_outputs"]["E_rhetorical_role_retrieval"]["prompt_echo"], 1)


if __name__ == "__main__":
    unittest.main()

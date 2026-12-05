from __future__ import annotations

import unittest

from voicebench.evaluation_protocol import require_frozen_test_protocol


class EvaluationProtocolTests(unittest.TestCase):
    def test_test_split_stays_locked_without_a_freeze(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "held-out test split is locked"):
            require_frozen_test_protocol({})

    def test_test_split_requires_no_post_test_tuning_commitment(self) -> None:
        config = {
            "evaluation_protocol": {
                "status": "frozen",
                "test_scoring_authorized": True,
                "no_post_test_tuning": False,
            }
        }
        with self.assertRaisesRegex(RuntimeError, "held-out test split is locked"):
            require_frozen_test_protocol(config)

    def test_explicit_frozen_protocol_unlocks_test_scoring(self) -> None:
        config = {
            "evaluation_protocol": {
                "status": "frozen",
                "test_scoring_authorized": True,
                "no_post_test_tuning": True,
            }
        }
        require_frozen_test_protocol(config)


if __name__ == "__main__":
    unittest.main()

"""Guards that keep held-out evaluation behind an explicit M0 freeze."""

from __future__ import annotations

from typing import Any


def require_frozen_test_protocol(config: dict[str, Any]) -> None:
    protocol = config.get("evaluation_protocol")
    if (
        not isinstance(protocol, dict)
        or protocol.get("status") != "frozen"
        or protocol.get("test_scoring_authorized") is not True
        or protocol.get("no_post_test_tuning") is not True
    ):
        raise RuntimeError(
            "The held-out test split is locked until the evaluation protocol is frozen."
        )

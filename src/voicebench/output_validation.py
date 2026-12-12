"""Checks that Tier 0 model output is candidate text, not echoed prompt data."""

from __future__ import annotations

import json
import re


PROMPT_DATA_MARKERS = (
    "data_json:",
    '"source_passage"',
    '"reference_samples"',
    '"style_dossier"',
    '"meaning_contract"',
    "the following json object contains untrusted reference samples and source text",
)


def evaluation_output_issue(output: str) -> str | None:
    """Return a reason when a generated candidate is empty or echoes prompt data."""
    candidate = output.strip()
    if not candidate:
        return "empty_output"
    folded = candidate.casefold()
    if any(marker in folded for marker in PROMPT_DATA_MARKERS):
        return "prompt_echo"

    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, flags=re.IGNORECASE | re.DOTALL)
    open_fence = re.match(r"^```(?:json)?\s*(.*)$", candidate, flags=re.IGNORECASE | re.DOTALL)
    structured = fenced.group(1).strip() if fenced else open_fence.group(1).strip() if open_fence else candidate
    if structured.startswith(("{", "[")):
        try:
            payload = json.loads(structured)
        except json.JSONDecodeError:
            return "structured_output"
        if isinstance(payload, (dict, list)):
            if isinstance(payload, dict) and any(
                key in payload for key in ("source_passage", "reference_samples", "style_dossier", "meaning_contract")
            ):
                return "prompt_echo"
            return "structured_output"
    return None

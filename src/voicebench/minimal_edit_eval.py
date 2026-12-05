"""Measure unchanged source sentences among sentences passing voice and meaning checks.

This module is measurement plumbing only. It does not decide whether a source
sentence fits a target voice or preserves its meaning; callers must provide
sentence-level judgments from the evaluator they are measuring.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .content_ledger import sentence_spans


SOURCE_TYPES = ("other_writer_text", "ai_generated_text", "own_rough_draft")
JUDGMENT_STATES = {"pass", "fail", "uncertain", "unavailable"}


def _check_index(value: Any, sentence_count: int, task_id: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{task_id}: source_sentence_index must be an integer")
    if value < 1 or value > sentence_count:
        raise ValueError(f"{task_id}: source_sentence_index {value} is out of range")
    return value


def summarize_task(row: dict[str, Any]) -> dict[str, Any]:
    """Summarize one task without returning its source or rewrite text."""
    task_id = str(row.get("task_id", "")).strip()
    source_type = str(row.get("source_type", "")).strip()
    source = row.get("source_text")
    rewrite = row.get("rewrite_text")
    if not task_id:
        raise ValueError("task_id is required")
    if source_type not in SOURCE_TYPES:
        raise ValueError(f"{task_id}: source_type must be one of {', '.join(SOURCE_TYPES)}")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{task_id}: source_text must be a non-empty string")
    if not isinstance(rewrite, str) or not rewrite.strip():
        raise ValueError(f"{task_id}: rewrite_text must be a non-empty string")

    source_sentences = [text for _, _, text in sentence_spans(source)]
    rewrite_sentences = [text for _, _, text in sentence_spans(rewrite)]
    available_rewrite_sentences = Counter(rewrite_sentences)
    unchanged_indexes: list[int] = []
    for index, sentence in enumerate(source_sentences, start=1):
        if available_rewrite_sentences[sentence] > 0:
            unchanged_indexes.append(index)
            available_rewrite_sentences[sentence] -= 1

    checks = row.get("sentence_checks")
    if not isinstance(checks, list):
        checks = []
    by_index: dict[int, dict[str, str]] = {}
    for check in checks:
        if not isinstance(check, dict):
            raise ValueError(f"{task_id}: each sentence check must be an object")
        index = _check_index(check.get("source_sentence_index"), len(source_sentences), task_id)
        if index in by_index:
            raise ValueError(f"{task_id}: duplicate sentence check for index {index}")
        voice = str(check.get("voice_status", "")).strip().lower()
        meaning = str(check.get("meaning_status", "")).strip().lower()
        if voice not in JUDGMENT_STATES or meaning not in JUDGMENT_STATES:
            raise ValueError(f"{task_id}: voice_status and meaning_status must be pass, fail, uncertain, or unavailable")
        by_index[index] = {"voice_status": voice, "meaning_status": meaning}

    incomplete_indexes = [
        index
        for index in range(1, len(source_sentences) + 1)
        if index not in by_index
        or "unavailable" in by_index[index].values()
    ]
    passing_indexes = [
        index
        for index, check in sorted(by_index.items())
        if check["voice_status"] == "pass" and check["meaning_status"] == "pass"
    ]
    unchanged_set = set(unchanged_indexes)
    unchanged_passing_indexes = [index for index in passing_indexes if index in unchanged_set]
    complete_checks = not incomplete_indexes
    passing_count = len(passing_indexes)
    unchanged_passing_count = len(unchanged_passing_indexes)
    return {
        "task_id": task_id,
        "source_type": source_type,
        "evaluator_provenance": str(row.get("evaluator_provenance", "unspecified")),
        "status": (
            "incomplete_sentence_checks"
            if not complete_checks
            else ("no_passing_source_sentences" if passing_count == 0 else "measured")
        ),
        "source_sentence_count": len(source_sentences),
        "source_sentences_with_complete_checks": len(source_sentences) - len(incomplete_indexes),
        "passing_source_sentence_count": passing_count,
        "unchanged_passing_source_sentence_count": unchanged_passing_count,
        "unchanged_passing_fraction": (
            unchanged_passing_count / passing_count if passing_count else None
        ),
        "unchanged_source_sentence_count": len(unchanged_indexes),
        "unchanged_source_sentence_fraction": (
            len(unchanged_indexes) / len(source_sentences) if source_sentences else None
        ),
        "passing_source_sentence_indexes": passing_indexes,
        "unchanged_passing_source_sentence_indexes": unchanged_passing_indexes,
        "incomplete_source_sentence_indexes": incomplete_indexes,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate sentence and task-level unchanged rates by source type."""
    if not rows:
        raise ValueError("At least one minimal-edit evaluation row is required")
    task_ids: set[str] = set()
    task_summaries: list[dict[str, Any]] = []
    for row in rows:
        summary = summarize_task(row)
        if summary["task_id"] in task_ids:
            raise ValueError(f"duplicate task_id: {summary['task_id']}")
        task_ids.add(summary["task_id"])
        task_summaries.append(summary)

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for summary in task_summaries:
        groups[summary["source_type"]].append(summary)

    metrics: dict[str, dict[str, Any]] = {}
    for source_type in SOURCE_TYPES:
        group = groups.get(source_type, [])
        source_count = sum(row["source_sentence_count"] for row in group)
        unchanged_source_count = sum(row["unchanged_source_sentence_count"] for row in group)
        complete_rows = [row for row in group if row["status"] != "incomplete_sentence_checks"]
        passing_count = sum(row["passing_source_sentence_count"] for row in complete_rows)
        unchanged_passing_count = sum(
            row["unchanged_passing_source_sentence_count"] for row in complete_rows
        )
        measured_task_rates = [
            row["unchanged_passing_fraction"]
            for row in complete_rows
            if row["unchanged_passing_fraction"] is not None
        ]
        if not group:
            group_status = "no_data"
        elif len(complete_rows) != len(group):
            group_status = "incomplete_sentence_checks"
        elif not passing_count:
            group_status = "no_passing_source_sentences"
        else:
            group_status = "measured"
        metrics[source_type] = {
            "task_count": len(group),
            "tasks_with_complete_checks": len(complete_rows),
            "tasks_with_incomplete_checks": len(group) - len(complete_rows),
            "source_sentence_count": source_count,
            "unchanged_source_sentence_count": unchanged_source_count,
            "unchanged_source_sentence_fraction": (
                unchanged_source_count / source_count if source_count else None
            ),
            "passing_source_sentence_count": passing_count,
            "unchanged_passing_source_sentence_count": unchanged_passing_count,
            "unchanged_passing_fraction_micro": (
                unchanged_passing_count / passing_count if passing_count else None
            ),
            "unchanged_passing_fraction_macro": (
                sum(measured_task_rates) / len(measured_task_rates)
                if measured_task_rates else None
            ),
            "evaluator_provenance_counts": dict(Counter(
                row["evaluator_provenance"] for row in group
            )),
            "status": group_status,
        }

    return {
        "schema_version": "1.0.0",
        "tasks_total": len(task_summaries),
        "metrics_by_source_type": metrics,
        "task_results": task_summaries,
        "thresholds_set": False,
        "note": (
            "Passing requires both voice_status and meaning_status to be pass. "
            "Unchanged means exact sentence text appears as a complete rewrite sentence, "
            "with duplicate occurrences counted separately. Rates describe supplied judgments; "
            "they do not establish verifier calibration or Minimal-Edit enforcement."
        ),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON") from error
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
        rows.append(value)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL rows with text and sentence-level voice/meaning checks")
    parser.add_argument("--output", type=Path, help="Write the text-free metrics JSON to this path")
    args = parser.parse_args()
    result = summarize_rows(read_jsonl(args.input))
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

"""Development-only exact-phrase overlap checks for profile leakage."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from .style_eval import CONFIG, RUN_DIR, SELECTION, read_json, read_jsonl
from .output_validation import evaluation_output_issue


TOKEN_RE = re.compile(r"[\w]+(?:['’][\w]+)*", re.UNICODE)
MIN_PHRASE_TOKENS = 8
ARMS = (
    "B_naive_few_shot",
    "E_rhetorical_role_retrieval",
    "F_dossier_only_control",
)


def word_tokens(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_RE.findall(text)]


@lru_cache(maxsize=128)
def _profile_index(
    profile_samples: tuple[str, ...], min_tokens: int
) -> tuple[tuple[tuple[str, ...], ...], dict[tuple[str, ...], list[tuple[int, int]]]]:
    token_rows = tuple(tuple(word_tokens(sample)) for sample in profile_samples)
    positions: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for sample_index, tokens in enumerate(token_rows):
        for start in range(len(tokens) - min_tokens + 1):
            phrase = tokens[start : start + min_tokens]
            positions.setdefault(phrase, []).append((sample_index, start))
    return token_rows, positions


def _occurs_in(tokens: list[str], phrase: tuple[str, ...]) -> bool:
    size = len(phrase)
    return any(tuple(tokens[start : start + size]) == phrase for start in range(len(tokens) - size + 1))


def exact_novel_profile_match(
    output: str,
    source_text: str,
    profile_samples: list[str],
    min_tokens: int = MIN_PHRASE_TOKENS,
) -> dict[str, int | bool]:
    """Flag an exact profile phrase of at least min_tokens, absent from source.

    This is a lexical screening proxy: it normalizes case and punctuation, but
    performs no semantic matching and returns no matched text.
    """
    if min_tokens <= 0:
        raise ValueError("min_tokens must be positive")
    output_tokens = word_tokens(output)
    source_tokens = word_tokens(source_text)
    profile_token_rows, profile_positions = _profile_index(tuple(profile_samples), min_tokens)
    if not profile_positions or len(output_tokens) < min_tokens:
        return {"has_match": False, "longest_match_tokens": 0}

    longest = 0
    for start in range(len(output_tokens) - min_tokens + 1):
        key = tuple(output_tokens[start : start + min_tokens])
        for sample_index, profile_start in profile_positions.get(key, []):
            profile = profile_token_rows[sample_index]
            size = min(len(output_tokens) - start, len(profile) - profile_start)
            matched = min_tokens
            while (
                matched < size
                and output_tokens[start + matched] == profile[profile_start + matched]
            ):
                matched += 1
            for candidate_size in range(matched, min_tokens - 1, -1):
                phrase = tuple(output_tokens[start : start + candidate_size])
                if not _occurs_in(source_tokens, phrase):
                    longest = max(longest, candidate_size)
                    break
    return {"has_match": longest >= min_tokens, "longest_match_tokens": longest}


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total <= 0:
        return None
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def summarize_phrase_bleed(
    tasks: list[dict[str, Any]],
    records: list[dict[str, Any]],
    min_tokens: int = MIN_PHRASE_TOKENS,
) -> dict[str, Any]:
    valid_records: list[dict[str, Any]] = []
    excluded_invalid_outputs: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in records:
        issue = evaluation_output_issue(row.get("output", ""))
        if issue:
            excluded_invalid_outputs[row["arm"]][issue] += 1
        else:
            valid_records.append(row)
    records = valid_records
    record_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in records:
        record_map[(row["task_id"], row["arm"], int(row["k"]))] = row

    k_values = [1, 2, 3, 5, 10]
    result: dict[str, Any] = {
        "metric": "exact normalized n-token profile overlap absent from source",
        "minimum_phrase_tokens": min_tokens,
        "interval_method": "95% Wilson interval for writer-level incidence",
        "stratum": "short_text_dev",
        "excluded_invalid_outputs": {
            arm: dict(reasons) for arm, reasons in excluded_invalid_outputs.items()
        },
        "arms": {},
        "paired_rate_differences": {},
    }
    flags: dict[tuple[str, str, int], dict[str, int | bool]] = {}
    for task in tasks:
        for arm in ARMS:
            for k in k_values:
                row = record_map.get((task["task_id"], arm, k))
                if row is None:
                    continue
                flags[(task["task_id"], arm, k)] = exact_novel_profile_match(
                    row["output"], task["source_text"], task["profile_samples"][:k], min_tokens
                )

    for arm in ARMS:
        result["arms"][arm] = {}
        for k in k_values:
            by_writer: dict[str, float] = {}
            match_lengths: list[int] = []
            for task in tasks:
                flag = flags.get((task["task_id"], arm, k))
                if flag is None:
                    continue
                writer = task["writer_id"]
                by_writer[writer] = float(bool(flag["has_match"]))
                match_lengths.append(int(flag["longest_match_tokens"]))
            total = len(by_writer)
            successes = int(sum(by_writer.values()))
            summary = {
                "mean": successes / total if total else None,
                "ci95": wilson_interval(successes, total),
                "n_writers": total,
                "outputs_with_match": successes,
            }
            summary["longest_match_tokens_max"] = max(match_lengths, default=0)
            result["arms"][arm][str(k)] = summary

    for k in k_values:
        retrieval_only = 0
        control_only = 0
        n_writers = 0
        for task in tasks:
            retrieval = flags.get((task["task_id"], "E_rhetorical_role_retrieval", k))
            control = flags.get((task["task_id"], "F_dossier_only_control", k))
            if retrieval is not None and control is not None:
                n_writers += 1
                retrieval_only += int(bool(retrieval["has_match"]) and not bool(control["has_match"]))
                control_only += int(bool(control["has_match"]) and not bool(retrieval["has_match"]))
        result["paired_rate_differences"][str(k)] = {
            "mean": (retrieval_only - control_only) / n_writers if n_writers else None,
            "n_writers": n_writers,
            "retrieval_only_matches": retrieval_only,
            "control_only_matches": control_only,
            "ci95": None,
        }
    return result


def evaluate_dev() -> dict[str, Any]:
    config = read_json(CONFIG)
    tasks = [task for task in read_json(SELECTION)["short_tasks"] if task["split"] == "dev"]
    seed = config["dev_seeds"][-1]
    records = []
    for path in (
        RUN_DIR / "dev_outputs.jsonl",
        RUN_DIR / "retrieval_dev_outputs.jsonl",
        RUN_DIR / "dossier_only_dev_outputs.jsonl",
    ):
        records.extend(
            row
            for row in read_jsonl(path)
            if row.get("seed") == seed and row.get("arm") in ARMS
        )
    if not records:
        raise RuntimeError("No cached development outputs available for phrase-bleed checks.")
    metrics = summarize_phrase_bleed(tasks, records)
    metrics["seed"] = seed
    output_path = RUN_DIR / "phrase_bleed_dev_metrics.json"
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev"], default="dev")
    parser.parse_args()
    evaluate_dev()


if __name__ == "__main__":
    main()

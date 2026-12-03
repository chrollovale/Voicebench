from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download


def count_words(text: str) -> int:
    return len((text or "").split())


def dataset_path(config: dict[str, Any], cache_dir: Path) -> Path:
    snapshot = Path(
        snapshot_download(
            repo_id=config["dataset_repo"],
            repo_type="dataset",
            revision=config["dataset_revision"],
            allow_patterns=[config["dataset_file"]],
            cache_dir=str(cache_dir),
        )
    )
    return snapshot / config["dataset_file"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def iter_csv(path: Path):
    csv.field_size_limit(min(sys.maxsize, 100_000_000))
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as file:
        yield from csv.DictReader(file)


def select_tasks(path: Path, config: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    counts: dict[str, Counter[str]] = {}
    ages: dict[str, int] = {}
    for row in iter_csv(path):
        author = str(row.get("id", "")).strip()
        if not author:
            continue
        try:
            age = int(row.get("age", "0"))
        except (TypeError, ValueError):
            age = 0
        ages[author] = age
        nwords = count_words(row.get("text", ""))
        if config["short_min_words"] <= nwords <= config["short_max_words"]:
            counts.setdefault(author, Counter())["short"] += 1
            if nwords <= config["source_max_words"]:
                counts[author]["source_short"] += 1
        if config["long_min_words"] <= nwords <= config["long_max_words"]:
            counts.setdefault(author, Counter())["long"] += 1

    max_profile = config["max_k"]
    holdout = config["heldout_references"]
    eligible = [
        author
        for author, tally in counts.items()
        if ages.get(author, 0) >= config["age_minimum"]
        and tally["short"] >= max_profile + holdout
        and tally["source_short"] >= 1
    ]
    rng = random.Random(config["selection_seed"])
    rng.shuffle(eligible)
    required = config["total_authors"]
    if len(eligible) < required:
        raise RuntimeError(f"Tier 0 requires {required} eligible adult writers; found {len(eligible)}.")
    target_ids = eligible[:required]
    source_ids = eligible[required : 2 * required]
    if len(source_ids) < required:
        raise RuntimeError(f"Tier 0 requires {required} separate source writers; found {len(source_ids)}.")
    dev_ids = target_ids[: config["dev_authors"]]
    test_ids = target_ids[config["dev_authors"] :]
    if len(test_ids) != config["test_authors"]:
        raise RuntimeError(f"Expected {config['test_authors']} test authors; found {len(test_ids)}.")

    long_target_candidates = [
        author
        for author, tally in counts.items()
        if ages.get(author, 0) >= config["age_minimum"]
        and tally["short"] >= max_profile + holdout
        and tally["long"] >= 2
        and author not in target_ids
        and author not in source_ids
    ]
    rng.shuffle(long_target_candidates)
    long_target_ids = long_target_candidates[: config["long_form_authors"]]
    if len(long_target_ids) < config["long_form_authors"]:
        raise RuntimeError(
            f"Long-form stratum requires {config['long_form_authors']} adult writers; found {len(long_target_ids)}."
        )
    long_source_ids = [
        author
        for author, tally in counts.items()
        if ages.get(author, 0) >= config["age_minimum"]
        and tally["long"] >= 1
        and author not in long_target_ids
        and author not in target_ids
        and author not in source_ids
    ]
    rng.shuffle(long_source_ids)
    long_source_ids = long_source_ids[: config["long_form_authors"]]
    if len(long_source_ids) < config["long_form_authors"]:
        raise RuntimeError("Not enough separate long-form source writers.")

    selected_ids = set(target_ids) | set(source_ids) | set(long_target_ids) | set(long_source_ids)
    short_rows: dict[str, list[dict[str, Any]]] = {author: [] for author in selected_ids}
    long_rows: dict[str, list[dict[str, Any]]] = {author: [] for author in selected_ids}
    for row in iter_csv(path):
        author = str(row.get("id", "")).strip()
        if author not in selected_ids:
            continue
        text = (row.get("text") or "").strip()
        nwords = count_words(text)
        item = {"text": text, "word_count": nwords, "date": str(row.get("date", ""))}
        if config["short_min_words"] <= nwords <= config["short_max_words"]:
            if len(short_rows[author]) < 30:
                short_rows[author].append(item)
        if config["long_min_words"] <= nwords <= config["long_max_words"]:
            if len(long_rows[author]) < 6:
                long_rows[author].append(item)
    for groups in (short_rows, long_rows):
        for rows in groups.values():
            rows.sort(key=lambda item: item["date"])

    # Fix all target profiles and references first. Wrong-voice control samples then
    # come from another target in the same split, never from a test writer in dev.
    chosen_by_author: dict[str, list[dict[str, Any]]] = {}
    for index, author in enumerate(target_ids):
        profile_rng = random.Random(config["selection_seed"] + index)
        chosen_by_author[author] = profile_rng.sample(
            short_rows[author], max_profile + holdout
        )

    tasks: list[dict[str, Any]] = []
    for index, author in enumerate(target_ids):
        split = "dev" if index < config["dev_authors"] else "test"
        split_index = index if split == "dev" else index - config["dev_authors"]
        split_targets = dev_ids if split == "dev" else test_ids
        source_id = source_ids[index]
        wrong_index = (split_index + 1) % len(split_targets)
        wrong_id = split_targets[wrong_index]
        wrong_opaque_index = wrong_index + (0 if split == "dev" else config["dev_authors"])
        if source_id in target_ids or wrong_id == author or source_id == author:
            raise AssertionError("Target, source, and wrong-profile authors must be distinct.")
        profile_rng = random.Random(config["selection_seed"] + 10_000 + index)
        source_pool = [
            item for item in short_rows[source_id]
            if item["word_count"] <= config["source_max_words"]
        ]
        if not source_pool:
            raise RuntimeError(f"No short source available for opaque writer {index}.")
        source_item = profile_rng.choice(source_pool)
        chosen = chosen_by_author[author]
        wrong_profile = chosen_by_author[wrong_id][:max_profile]
        tasks.append(
            {
                "task_id": f"short_{index:03d}",
                "writer_id": f"writer_{index:03d}",
                "split": split,
                "source_type": "other_writer_text",
                "source_text": source_item["text"],
                "source_words": source_item["word_count"],
                "profile_samples": [item["text"] for item in chosen[:max_profile]],
                "heldout_references": [item["text"] for item in chosen[max_profile:]],
                "wrong_voice_samples": [item["text"] for item in wrong_profile],
                "wrong_voice_writer_id": f"writer_{wrong_opaque_index:03d}",
                "source_writer_id": f"source_{index:03d}",
                "source_text_hash": hashlib.sha256(source_item["text"].encode()).hexdigest(),
            }
        )

    long_tasks: list[dict[str, Any]] = []
    for index, (target_id, source_id) in enumerate(zip(long_target_ids, long_source_ids)):
        profiles = short_rows[target_id]
        refs = long_rows[target_id]
        sources = long_rows[source_id]
        if len(profiles) < max_profile or len(refs) < 2 or not sources:
            raise RuntimeError(f"Insufficient long-task materials for long writer {index}.")
        profile_rng = random.Random(config["selection_seed"] + 100_000 + index)
        profile = profile_rng.sample(profiles, max_profile)
        ref_pair = profile_rng.sample(refs, 2)
        source = profile_rng.choice(sources)
        long_tasks.append(
            {
                "task_id": f"long_{index:03d}",
                "writer_id": f"long_writer_{index:03d}",
                "split": "long_form",
                "source_type": "other_writer_text",
                "source_text": source["text"],
                "source_words": source["word_count"],
                "profile_samples": [item["text"] for item in profile],
                "heldout_references": [item["text"] for item in ref_pair],
                "heldout_words": [item["word_count"] for item in ref_pair],
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    selection = {
        "dataset_repo": config["dataset_repo"],
        "dataset_revision": config["dataset_revision"],
        "dataset_sha256": sha256_file(path),
        "selection_seed": config["selection_seed"],
        "eligible_adult_short_writers": len(eligible),
        "eligible_adult_long_writers": len(long_target_candidates),
        "short_tasks": tasks,
        "long_tasks": long_tasks,
    }
    (out_dir / "tier0_data_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return selection

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download


def word_count(text: str) -> int:
    return len((text or "").split())


def get_dataset_csv(config: dict[str, Any], cache_dir: Path) -> Path:
    snapshot = Path(
        snapshot_download(
            repo_id=config["dataset_repo"],
            repo_type="dataset",
            revision=config["dataset_revision"],
            allow_patterns=[config["dataset_file"]],
            cache_dir=str(cache_dir),
        )
    )
    path = snapshot / config["dataset_file"]
    if not path.exists():
        raise FileNotFoundError(f"Pinned dataset file missing: {path}")
    return path


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_rows(path: Path):
    csv.field_size_limit(min(sys.maxsize, 100_000_000))
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as file:
        yield from csv.DictReader(file)


def inspect_and_select(path: Path, config: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Two-pass, bounded-memory corpus audit and opaque author selection."""
    counts: dict[str, Counter[str]] = {}
    ages: dict[str, int] = {}
    for row in _iter_rows(path):
        author = str(row.get("id", "")).strip()
        if not author:
            continue
        try:
            age = int(row.get("age", "0"))
        except (TypeError, ValueError):
            age = 0
        ages[author] = age
        nwords = word_count(row.get("text", ""))
        bucket = "long" if nwords >= config["long_min_words"] else "short"
        if bucket == "short" and nwords < config["short_min_words"]:
            continue
        counts.setdefault(author, Counter())[bucket] += 1

    adult = [
        author
        for author, tally in counts.items()
        if ages.get(author, 0) >= config["age_minimum"]
        and tally["short"] >= config["profile_k"] + config["heldout_per_author"]
    ]
    rng = random.Random(config["selection_seed"])
    rng.shuffle(adult)
    n_authors = min(config["authors"], len(adult) // 2)
    if n_authors < 10:
        raise RuntimeError(
            f"Only {n_authors} adult target/source author pairs meet the short-text floor; "
            "do not call this a 20-author walking-skeleton run."
        )
    targets = adult[:n_authors]
    sources = adult[n_authors : 2 * n_authors]

    long_candidates = [
        author
        for author, tally in counts.items()
        if ages.get(author, 0) >= config["age_minimum"]
        and tally["short"] >= config["profile_k"]
        and tally["long"] >= 2
    ]
    rng.shuffle(long_candidates)
    long_targets = long_candidates[: min(20, len(long_candidates))]
    selected = set(targets) | set(sources) | set(long_targets)
    short_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in selected}
    long_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in selected}

    for row in _iter_rows(path):
        author = str(row.get("id", "")).strip()
        if author not in selected:
            continue
        text = (row.get("text") or "").strip()
        nwords = word_count(text)
        item = {
            "text": text,
            "word_count": nwords,
            "date": str(row.get("date", "")),
        }
        if nwords >= config["long_min_words"]:
            if len(long_rows[author]) < 6:
                long_rows[author].append(item)
        elif nwords >= config["short_min_words"] and len(short_rows[author]) < 20:
            short_rows[author].append(item)

    # Sorting within author by date gives a stable time ordering before seeded selection.
    for rows in list(short_rows.values()) + list(long_rows.values()):
        rows.sort(key=lambda item: item["date"])

    tasks: list[dict[str, Any]] = []
    for index, target_id in enumerate(targets):
        available = short_rows[target_id]
        if len(available) < config["profile_k"] + config["heldout_per_author"]:
            continue
        target_rng = random.Random(config["selection_seed"] + index)
        chosen = target_rng.sample(available, config["profile_k"] + config["heldout_per_author"])
        source_id = sources[index]
        source_available = [
            item for item in short_rows[source_id]
            if item["word_count"] <= config.get("source_max_words", config["short_max_words"])
        ]
        if not source_available:
            continue
        source_item = target_rng.choice(source_available)
        tasks.append(
            {
                "task_id": f"short_{index:03d}",
                "writer_id": f"writer_{index:03d}",
                "source_writer_id": f"source_{index:03d}",
                "source_type": "other_writer_text",
                "source_text": source_item["text"],
                "source_words": source_item["word_count"],
                "profile_samples": [item["text"] for item in chosen[: config["profile_k"]]],
                "heldout_references": [item["text"] for item in chosen[config["profile_k"] :]],
            }
        )

    long_tasks: list[dict[str, Any]] = []
    source_long_authors = [a for a in adult if long_rows.get(a)]
    for index, target_id in enumerate(long_targets):
        refs = long_rows.get(target_id, [])
        short_profiles = short_rows.get(target_id, [])
        if len(refs) < 2 or len(short_profiles) < config["profile_k"]:
            continue
        source_candidates = [a for a in source_long_authors if a != target_id]
        if not source_candidates:
            continue
        source_id = source_candidates[index % len(source_candidates)]
        source_item = long_rows[source_id][0]
        profile_rng = random.Random(config["selection_seed"] + 50_000 + index)
        profile = profile_rng.sample(short_profiles, config["profile_k"])
        long_tasks.append(
            {
                "task_id": f"long_{index:03d}",
                "writer_id": f"long_writer_{index:03d}",
                "source_writer_id": f"long_source_{index:03d}",
                "source_type": "other_writer_text",
                "source_text": source_item["text"],
                "source_words": source_item["word_count"],
                "profile_samples": [item["text"] for item in profile],
                "heldout_references": [item["text"] for item in refs[:2]],
                "heldout_words": [item["word_count"] for item in refs[:2]],
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    selection = {
        "dataset_repo": config["dataset_repo"],
        "dataset_revision": config["dataset_revision"],
        "dataset_file_sha256": sha256_file(path),
        "selection_seed": config["selection_seed"],
        "eligible_adult_authors_short": len(adult),
        "eligible_adult_authors_long": len(long_candidates),
        "short_tasks": tasks,
        "long_tasks": long_tasks,
    }
    selection_path = out_dir / "data_selection.json"
    selection_path.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    return selection

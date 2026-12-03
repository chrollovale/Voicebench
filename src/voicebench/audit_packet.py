from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "runs" / "tier0"
SELECTION = RUN_DIR / "tier0_data_selection.json"
ARMS = {
    "A_zero_shot_one_line": "dev_outputs.jsonl",
    "B_naive_few_shot": "dev_outputs.jsonl",
    "C_wrong_voice_few_shot": "control_outputs.jsonl",
    "D_neutral_paraphrase": "control_outputs.jsonl",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_packet() -> None:
    selection = read_json(SELECTION)
    tasks = [task for task in selection["short_tasks"] if task["split"] == "dev"]
    records = {name: read_jsonl(RUN_DIR / name) for name in set(ARMS.values())}
    by_key = {
        name: {(row["task_id"], row["arm"], int(row["k"]), int(row["seed"])): row for row in rows}
        for name, rows in records.items()
    }

    # Four B samples per k, covering all twenty dev authors once. All use the
    # same fixed seed so the sample composition is deterministic.
    chosen: list[tuple[dict[str, Any], str, int, int]] = []
    k_values = [1, 2, 3, 5, 10]
    for k_index, k in enumerate(k_values):
        for task in tasks[k_index * 4 : (k_index + 1) * 4]:
            chosen.append((task, "B_naive_few_shot", k, 42))

    # Add matched baseline/control outputs for the four k=3 tasks.
    for task in tasks[8:12]:
        chosen.extend([
            (task, "A_zero_shot_one_line", 0, 42),
            (task, "C_wrong_voice_few_shot", 3, 42),
            (task, "D_neutral_paraphrase", 3, 42),
        ])

    item_records: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for task, arm, k, seed in chosen:
        source_file = ARMS[arm]
        row = by_key[source_file].get((task["task_id"], arm, k, seed))
        if row is None:
            raise RuntimeError(f"Missing cached audit record: {task['task_id']} {arm} k={k} seed={seed}")
        item_records.append((task, row))

    rng = random.Random(20261203)
    rng.shuffle(item_records)
    items: list[dict[str, Any]] = []
    key: list[dict[str, Any]] = []
    item_id_by_record: dict[tuple[str, str], str] = {}
    for index, (task, row) in enumerate(item_records, start=1):
        audit_id = f"M0-{index:03d}"
        item_id_by_record[(task["task_id"], row["arm"])] = audit_id
        items.append({
            "audit_id": audit_id,
            "source_type": task["source_type"],
            "source_text": task["source_text"],
            "rewrite_text": row["output"],
            "exclude_from_calibration": "",
            "exclusion_reason": "",
            "source_propositions": "",
            "preserved_source_proposition_indexes": "",
            "rewrite_propositions": "",
            "supported_rewrite_proposition_indexes": "",
            "critical_meaning_error": "",
            "critical_error_type": "",
            "notes": "",
        })
        key.append({
            "kind": "item",
            "opaque_id": audit_id,
            "task_id": task["task_id"],
            "writer_id": task["writer_id"],
            "arm": row["arm"],
            "k": row["k"],
            "seed": row["seed"],
            "output_at_or_over_token_cap": row["output_at_or_over_token_cap"],
            "source_sha256": sha(task["source_text"]),
            "output_sha256": sha(row["output"]),
        })

    pair_rows: list[dict[str, Any]] = []
    pair_specs = [
        ("B_naive_few_shot", "A_zero_shot_one_line", 3, 0),
        ("B_naive_few_shot", "C_wrong_voice_few_shot", 3, 3),
        ("B_naive_few_shot", "D_neutral_paraphrase", 3, 3),
    ]
    pair_candidates: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for task in tasks[8:12]:
        for left_arm, right_arm, left_k, right_k in pair_specs:
            left_source = ARMS[left_arm]
            right_source = ARMS[right_arm]
            left = by_key[left_source].get((task["task_id"], left_arm, left_k, 42))
            right = by_key[right_source].get((task["task_id"], right_arm, right_k, 42))
            if left is None or right is None:
                raise RuntimeError(f"Missing cached pair record for {task['task_id']}: {left_arm} / {right_arm}")
            pair_candidates.append((task, left, right))
    rng.shuffle(pair_candidates)
    for index, (task, left, right) in enumerate(pair_candidates, start=1):
        audit_id = f"PAIR-{index:03d}"
        swapped = bool(rng.getrandbits(1))
        shown_left, shown_right = (right, left) if swapped else (left, right)
        pair_rows.append({
            "pair_id": audit_id,
            "source_text": task["source_text"],
            "target_voice_reference_samples": "\n\n--- REFERENCE SAMPLE ---\n\n".join(task["profile_samples"][:3]),
            "left_rewrite": shown_left["output"],
            "right_rewrite": shown_right["output"],
            "voice_preference": "",
            "meaning_preference": "",
            "confidence_1_to_5": "",
            "notes": "",
        })
        key.append({
            "kind": "pair",
            "opaque_id": audit_id,
            "task_id": task["task_id"],
            "writer_id": task["writer_id"],
            "left_arm": shown_left["arm"],
            "left_k": shown_left["k"],
            "right_arm": shown_right["arm"],
            "right_k": shown_right["k"],
            "source_sha256": sha(task["source_text"]),
            "left_output_sha256": sha(shown_left["output"]),
            "right_output_sha256": sha(shown_right["output"]),
        })

    write_csv(RUN_DIR / "human_audit_items.csv", items, list(items[0]))
    write_csv(RUN_DIR / "human_audit_pairs.csv", pair_rows, list(pair_rows[0]))
    write_csv(RUN_DIR / "human_audit_key.csv", key, sorted({name for row in key for name in row}))
    sampling = {
        "created_utc_date": "2026-12-03",
        "random_seed": 20261203,
        "dev_author_count": len(tasks),
        "item_count": len(items),
        "B_items_by_k": {
            str(k): sum(
                row.get("kind") == "item"
                and row.get("arm") == "B_naive_few_shot"
                and int(row.get("k", -1)) == k
                for row in key
            )
            for k in k_values
        },
        "pair_count": len(pair_rows),
        "input_cache_sha256": {
            name: sha((RUN_DIR / name).read_text(encoding="utf-8")) for name in sorted(set(ARMS.values()))
        },
        "controls_cache_sha256": sha((RUN_DIR / "control_outputs.jsonl").read_text(encoding="utf-8")),
    }
    (RUN_DIR / "human_audit_sampling.json").write_text(json.dumps(sampling, indent=2), encoding="utf-8")
    print(json.dumps(sampling, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Build the blinded dev audit packet")
    args = parser.parse_args()
    if not args.build:
        parser.error("Use --build after all dev baseline and control outputs are complete")
    make_packet()


if __name__ == "__main__":
    main()

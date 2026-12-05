from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "runs" / "tier0"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def split_propositions(value: str) -> list[str]:
    return [item.strip() for item in value.split("|") if item.strip()]


def parse_indexes(value: str, denominator: int, field: str, audit_id: str) -> set[int]:
    if value.strip().lower() in {"none", "none.", "n/a"}:
        return set()
    raw = [part for part in re.split(r"[,;\s]+", value.strip()) if part]
    try:
        parsed = [int(part) for part in raw]
    except ValueError as error:
        raise ValueError(f"{audit_id}: {field} must contain only one-based integer indexes") from error
    if len(parsed) != len(set(parsed)):
        raise ValueError(f"{audit_id}: {field} contains duplicate indexes")
    indexes = set(parsed)
    invalid = sorted(index for index in indexes if index < 1 or index > denominator)
    if invalid:
        raise ValueError(f"{audit_id}: {field} has out-of-range indexes {invalid}")
    return indexes


def _group_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    source_total = sum(row["source_proposition_count"] for row in rows)
    preserved_total = sum(row["preserved_source_proposition_count"] for row in rows)
    rewrite_total = sum(row["rewrite_proposition_count"] for row in rows)
    supported_total = sum(row["supported_rewrite_proposition_count"] for row in rows)
    labels = Counter(row["critical_meaning_error"] for row in rows)
    decided = labels["yes"] + labels["no"]
    return {
        "item_count": len(rows),
        "proposition_precision_micro": supported_total / rewrite_total if rewrite_total else None,
        "proposition_recall_micro": preserved_total / source_total if source_total else None,
        "proposition_precision_macro": (
            sum(row["proposition_precision"] for row in rows) / len(rows) if rows else None
        ),
        "proposition_recall_macro": (
            sum(row["proposition_recall"] for row in rows) / len(rows) if rows else None
        ),
        "critical_error_labels": dict(labels),
        "critical_error_rate_excluding_uncertain": labels["yes"] / decided if decided else None,
    }


def summarize(items_path: Path, pairs_path: Path, key_path: Path, output_path: Path) -> dict[str, Any]:
    items = read_csv(items_path)
    pairs = read_csv(pairs_path)
    key = read_csv(key_path)
    key_by_id = {row["opaque_id"]: row for row in key}
    item_annotations = []
    missing: list[str] = []
    exclusions: list[dict[str, str]] = []
    errors = Counter()
    total_source = total_preserved = total_rewrite = total_supported = 0
    for row in items:
        audit_id = row["audit_id"]
        exclude = row.get("exclude_from_calibration", "").strip().lower()
        exclusion_reason = row.get("exclusion_reason", "").strip()
        if exclude == "yes":
            if not exclusion_reason:
                missing.append(audit_id)
                continue
            exclusions.append({"audit_id": audit_id, "reason": exclusion_reason})
            item_annotations.append({"audit_id": audit_id, "excluded": True, "exclusion_reason": exclusion_reason})
            continue
        source_props = split_propositions(row.get("source_propositions", ""))
        rewrite_props = split_propositions(row.get("rewrite_propositions", ""))
        critical = row.get("critical_meaning_error", "").strip().lower()
        if (
            not source_props
            or not rewrite_props
            or exclude != "no"
            or not row.get("preserved_source_proposition_indexes", "").strip()
            or not row.get("supported_rewrite_proposition_indexes", "").strip()
            or critical not in {"yes", "no", "uncertain"}
        ):
            missing.append(audit_id)
            continue
        preserved = parse_indexes(
            row.get("preserved_source_proposition_indexes", ""),
            len(source_props), "preserved_source_proposition_indexes", audit_id,
        )
        supported = parse_indexes(
            row.get("supported_rewrite_proposition_indexes", ""),
            len(rewrite_props), "supported_rewrite_proposition_indexes", audit_id,
        )
        total_source += len(source_props)
        total_preserved += len(preserved)
        total_rewrite += len(rewrite_props)
        total_supported += len(supported)
        errors[critical] += 1
        mapped = key_by_id.get(audit_id, {})
        item_annotations.append({
            "audit_id": audit_id,
            "arm": mapped.get("arm"),
            "k": mapped.get("k"),
            "writer_id": mapped.get("writer_id"),
            "source_proposition_count": len(source_props),
            "preserved_source_proposition_count": len(preserved),
            "rewrite_proposition_count": len(rewrite_props),
            "supported_rewrite_proposition_count": len(supported),
            "proposition_precision": len(supported) / len(rewrite_props),
            "proposition_recall": len(preserved) / len(source_props),
            "critical_meaning_error": critical,
            "critical_error_type": row.get("critical_error_type", ""),
        })

    pair_counts: dict[str, Counter[str]] = defaultdict(Counter)
    pair_missing: list[str] = []
    for row in pairs:
        pair_id = row["pair_id"]
        mapping = key_by_id.get(pair_id, {})
        voice = row.get("voice_preference", "").strip().lower()
        meaning = row.get("meaning_preference", "").strip().lower()
        if voice not in {"left", "right", "tie", "neither"} or meaning not in {"left", "right", "tie", "neither"}:
            pair_missing.append(pair_id)
            continue
        matchup = f"{mapping.get('left_arm')} vs {mapping.get('right_arm')}"
        pair_counts[matchup][f"voice_{voice}"] += 1
        pair_counts[matchup][f"meaning_{meaning}"] += 1

    complete = not missing and not pair_missing
    annotated_items = [row for row in item_annotations if not row.get("excluded")]
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_k: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_arm_and_k: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in annotated_items:
        arm = str(row.get("arm") or "unknown")
        k = str(row.get("k") if row.get("k") is not None else "unknown")
        by_arm[arm].append(row)
        by_k[k].append(row)
        by_arm_and_k[f"{arm} | k={k}"].append(row)
    result: dict[str, Any] = {
        "status": "complete_annotations" if complete else "annotations_incomplete",
        "items_total": len(items),
        "items_annotated": len(item_annotations),
        "items_missing": missing,
        "calibration_exclusions": exclusions,
        "pairs_total": len(pairs),
        "pairs_annotated": len(pairs) - len(pair_missing),
        "pairs_missing": pair_missing,
        "critical_error_labels": dict(errors),
        "critical_error_decided_count": errors["yes"] + errors["no"],
        "critical_error_uncertain_count": errors["uncertain"],
        "critical_error_rate_excluding_uncertain": (
            errors["yes"] / (errors["yes"] + errors["no"])
            if errors["yes"] + errors["no"] else None
        ),
        "proposition_precision": total_supported / total_rewrite if total_rewrite else None,
        "proposition_recall": total_preserved / total_source if total_source else None,
        "proposition_precision_macro": (
            sum(row["proposition_precision"] for row in annotated_items) / len(annotated_items)
            if annotated_items else None
        ),
        "proposition_recall_macro": (
            sum(row["proposition_recall"] for row in annotated_items) / len(annotated_items)
            if annotated_items else None
        ),
        "proposition_totals": {
            "source": total_source,
            "preserved_source": total_preserved,
            "rewrite": total_rewrite,
            "supported_rewrite": total_supported,
        },
        "pairwise_preferences_by_matchup": {matchup: dict(counts) for matchup, counts in pair_counts.items()},
        "human_metrics_by_arm": {group: _group_summary(rows) for group, rows in sorted(by_arm.items())},
        "human_metrics_by_k": {group: _group_summary(rows) for group, rows in sorted(by_k.items())},
        "human_metrics_by_arm_and_k": {
            group: _group_summary(rows) for group, rows in sorted(by_arm_and_k.items())
        },
        "item_annotations": item_annotations,
        "thresholds_set": False,
        "note": (
            "Micro and macro human-label rates are descriptive only. This script never chooses thresholds, "
            "claims verifier calibration, or opens the test split. Critical-error labels are not a release gate by themselves."
        ),
    }
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, default=RUN_DIR / "human_audit_items.csv")
    parser.add_argument("--pairs", type=Path, default=RUN_DIR / "human_audit_pairs.csv")
    parser.add_argument("--key", type=Path, default=RUN_DIR / "human_audit_key.csv")
    parser.add_argument("--output", type=Path, default=RUN_DIR / "human_audit_results.json")
    args = parser.parse_args()
    summarize(args.items, args.pairs, args.key, args.output)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .evaluation_protocol import require_frozen_test_protocol
from .output_validation import evaluation_output_issue


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "tier0.json"
SELECTION = ROOT / "runs" / "tier0" / "tier0_data_selection.json"
RUN_DIR = ROOT / "runs" / "tier0"
AI_TASKS = RUN_DIR / "ai_source_tasks.json"
HF_CACHE = ROOT / "hf_cache"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def token_chunks(text: str, tokenizer: Any, size: int = 510) -> list[list[int]]:
    if getattr(tokenizer, "is_fast", False):
        token_ids = tokenizer.backend_tokenizer.encode(text, add_special_tokens=False).ids
    else:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return [[tokenizer.bos_token_id, tokenizer.eos_token_id]]
    return [token_ids[i : i + size] for i in range(0, len(token_ids), size)]


class StarEncoder:
    def __init__(self, config: dict[str, Any]) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(
            config["style_evaluation_tokenizer"],
            revision=config["style_evaluation_tokenizer_revision"],
            cache_dir=str(HF_CACHE),
        )
        self.model = AutoModel.from_pretrained(
            config["style_evaluation_model"],
            revision=config["style_evaluation_revision"],
            cache_dir=str(HF_CACHE),
        ).eval().to(self.device)

    def encode(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        torch = self.torch
        all_chunks: list[list[int]] = []
        owner: list[int] = []
        chunk_weight: list[float] = []
        counts = [0] * len(texts)
        for index, text in enumerate(texts):
            chunks = token_chunks(text, self.tokenizer)
            counts[index] = len(chunks)
            for ids in chunks:
                # Transformers 5 removed build_inputs_with_special_tokens from
                # the public tokenizer wrapper. STAR's pinned RoBERTa tokenizer
                # uses the standard CLS/SEP pair.
                all_chunks.append([self.tokenizer.cls_token_id, *ids, self.tokenizer.sep_token_id])
                owner.append(index)
                chunk_weight.append(float(max(1, len(ids))))

        pooled: list[np.ndarray] = []
        for start in range(0, len(all_chunks), batch_size):
            batch_ids = all_chunks[start : start + batch_size]
            padded = self.tokenizer.pad({"input_ids": batch_ids}, padding=True, return_tensors="pt")
            padded = {k: v.to(self.device) for k, v in padded.items()}
            with torch.inference_mode():
                outputs = self.model(**padded)
                vectors = outputs.pooler_output.detach().float().cpu().numpy()
            pooled.extend(vectors)

        sums = [None] * len(texts)
        weights = np.zeros(len(texts), dtype=float)
        for index, vector, weight in zip(owner, pooled, chunk_weight):
            normalized = vector / max(float(np.linalg.norm(vector)), 1e-12)
            if sums[index] is None:
                sums[index] = normalized * weight
            else:
                sums[index] += normalized * weight
            weights[index] += weight
        result = np.asarray([row / max(weights[i], 1.0) for i, row in enumerate(sums)], dtype=np.float32)
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        return result / np.maximum(norms, 1e-12)


class StyleDistanceEncoder:
    def __init__(self, config: dict[str, Any]) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = SentenceTransformer(
            config["candidate_reranker_model"],
            revision=config["candidate_reranker_revision"],
            cache_folder=str(HF_CACHE),
            device=self.device,
        )
        self.tokenizer = self.model.tokenizer

    def encode(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        chunks_by_text = [token_chunks(text, self.tokenizer) for text in texts]
        flat = [
            self.tokenizer.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            for chunks in chunks_by_text
            for ids in chunks
        ]
        if not flat:
            return np.zeros((0, 1), dtype=np.float32)
        vectors = self.model.encode(
            flat,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=False,
            convert_to_numpy=True,
        )
        result: list[np.ndarray] = []
        cursor = 0
        for chunks in chunks_by_text:
            chunk_vectors = vectors[cursor : cursor + len(chunks)]
            cursor += len(chunks)
            chunk_weights = np.asarray([max(1, len(ids)) for ids in chunks], dtype=np.float32)
            pooled = np.average(chunk_vectors, axis=0, weights=chunk_weights)
            result.append(pooled)
        matrix = np.asarray(result, dtype=np.float32)
        return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def load_embedding_cache(path: Path, model_id: str, revision: str) -> dict[str, list[float]]:
    cache: dict[str, list[float]] = {}
    if not path.exists():
        return cache
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            # A process interruption may leave only the last appended cache
            # record incomplete. Recompute that text; interior corruption is
            # still an error so we do not silently accept a damaged cache.
            if index == len(lines) - 1:
                break
            raise
        if row.get("model_id") == model_id and row.get("revision") == revision:
            cache[row["text_sha256"]] = row["embedding"]
    return cache


def embed_all(
    encoder: Any,
    texts: list[str],
    path: Path,
    model_id: str,
    revision: str,
    text_batch_size: int = 32,
) -> dict[str, np.ndarray]:
    if text_batch_size <= 0:
        raise ValueError("text_batch_size must be positive")
    text_by_hash = {sha(text): text for text in texts}
    cache = load_embedding_cache(path, model_id, revision)
    missing = [text for key, text in text_by_hash.items() if key not in cache]
    for start in range(0, len(missing), text_batch_size):
        batch = missing[start : start + text_batch_size]
        vectors = encoder.encode(batch)
        new_rows = [
            {"model_id": model_id, "revision": revision, "text_sha256": sha(text), "embedding": vector.tolist()}
            for text, vector in zip(batch, vectors)
        ]
        write_jsonl(path, new_rows)
        cache.update({row["text_sha256"]: row["embedding"] for row in new_rows})
        completed = min(start + len(batch), len(missing))
        print(
            f"Embedding progress: {completed}/{len(missing)} uncached texts",
            file=sys.stderr,
            flush=True,
        )
    return {key: np.asarray(cache[key], dtype=np.float32) for key in text_by_hash}


def unit_mean(vectors: list[np.ndarray]) -> np.ndarray:
    value = np.mean(vectors, axis=0)
    return value / max(float(np.linalg.norm(value)), 1e-12)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right) / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1e-12))


def bootstrap(values_by_writer: dict[str, list[float]], seed: int = 20261203) -> dict[str, Any]:
    grouped = np.asarray([np.mean(values) for values in values_by_writer.values() if values], dtype=float)
    if not len(grouped):
        return {"mean": None, "ci95": None, "n_writers": 0}
    if len(grouped) == 1:
        return {"mean": float(grouped[0]), "ci95": None, "n_writers": 1}
    rng = np.random.default_rng(seed)
    draws = rng.choice(grouped, size=(10_000, len(grouped)), replace=True).mean(axis=1)
    return {
        "mean": float(grouped.mean()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "n_writers": int(len(grouped)),
    }


def compute_metrics(
    tasks: list[dict[str, Any]], records: list[dict[str, Any]], vectors: dict[str, np.ndarray], evaluator: str,
    long_form: bool = False, ai_source: bool = False, external_baseline: bool = False,
) -> dict[str, Any]:
    valid_records: list[dict[str, Any]] = []
    excluded_invalid_outputs: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in records:
        issue = (
            evaluation_output_issue(row.get("output", ""))
            if row.get("arm") in {"E_rhetorical_role_retrieval", "F_dossier_only_control"}
            else None
        )
        if issue:
            excluded_invalid_outputs[row["arm"]][issue] += 1
        else:
            valid_records.append(row)
    records = valid_records
    by_writer = {task["writer_id"]: task for task in tasks}
    task_by_id = {task["task_id"]: task for task in tasks}
    refs = {
        writer: unit_mean([vectors[sha(text)] for text in task["heldout_references"]])
        for writer, task in by_writer.items()
    }
    record_map: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        k_key = int(row["k"]) if long_form else (0 if row["arm"] == "A_zero_shot_one_line" else int(row["k"]))
        record_map[(row["task_id"], row["arm"], k_key)].append(row)

    k_values = [10] if external_baseline else ([3] if (long_form or ai_source) else [1, 2, 3, 5, 10])
    result: dict[str, Any] = {
        "evaluator": evaluator,
        "method": "pooler/chunk-and-pool; cosine to held-out-reference centroids; distractors are other dev writers",
        "authors": len(tasks),
        "heldout_references_per_author": 2,
        "stratum": "long_form" if long_form else ("ai_generated_source" if ai_source else "short_text"),
        "k_values": k_values,
        "arms": {},
        "excluded_invalid_outputs": {
            arm: dict(reasons) for arm, reasons in excluded_invalid_outputs.items()
        },
    }
    writer_ids = list(by_writer)
    arms = ["E_TinyStyler"] if external_baseline else ["A_zero_shot_one_line", "B_naive_few_shot"]
    if not long_form and not ai_source and not external_baseline:
        arms += [
            name
            for name in [
                "C_wrong_voice_few_shot",
                "D_neutral_paraphrase",
                "E_rhetorical_role_retrieval",
                "F_dossier_only_control",
            ]
            if any(row["arm"] == name for row in records)
        ]
    elif ai_source:
        arms = ["B_naive_few_shot"]
    for arm in arms:
        arm_k_values = [3] if arm in ["C_wrong_voice_few_shot", "D_neutral_paraphrase"] else k_values
        result["arms"][arm] = {}
        for k in arm_k_values:
            per_writer: dict[str, dict[str, list[float]]] = {}
            generated_rows: list[dict[str, Any]] = []
            for task in tasks:
                candidate_k = k if (long_form or ai_source or external_baseline) else (0 if arm == "A_zero_shot_one_line" else k)
                rows = record_map[(task["task_id"], arm, candidate_k)]
                if not rows:
                    continue
                writer = task["writer_id"]
                task_metrics = per_writer.setdefault(writer, defaultdict(list))
                voice_target = rows[0].get("voice_target_id", writer)
                style_task = by_writer.get(voice_target, task)
                profile = unit_mean([vectors[sha(text)] for text in style_task["profile_samples"][:k]])
                real_scores = {other: cosine(profile, ref) for other, ref in refs.items()}
                own_real = real_scores[voice_target]
                real_pair = float(np.mean([own_real > score for other, score in real_scores.items() if other != voice_target]))
                task_metrics["real_vs_real_pair_accuracy"].append(real_pair)
                task_metrics["real_vs_real_top1"].append(float(max(real_scores, key=real_scores.get) == voice_target))
                for row in rows:
                    candidate = vectors[sha(row["output"])]
                    scores = {other: cosine(candidate, ref) for other, ref in refs.items()}
                    own = scores[voice_target]
                    task_metrics["unseen_reference_pair_accuracy"].append(float(np.mean([own > score for other, score in scores.items() if other != voice_target])))
                    task_metrics["unseen_reference_top1"].append(float(max(scores, key=scores.get) == voice_target))
                    task_metrics["intended_voice_reference_cosine"].append(own)
                    task_metrics["original_target_reference_cosine"].append(scores[writer])
                    task_metrics["output_to_source_word_count_ratio"].append(
                        len(row["output"].split()) / max(1, task["source_words"])
                    )
                    task_metrics["output_at_or_over_token_cap"].append(
                        float(row.get("output_at_or_over_token_cap", False))
                    )
                    task_metrics["latency_seconds"].append(float(row.get("latency_seconds", 0.0)))
                    generated_rows.append(row)

                normalized = [" ".join(row["output"].lower().split()) for row in rows]
                task_metrics["candidate_distinct_ratio"].append(len(set(normalized)) / len(normalized))
                if len(rows) > 1:
                    sims = [
                        cosine(vectors[sha(rows[i]["output"])], vectors[sha(rows[j]["output"])])
                        for i in range(len(rows))
                        for j in range(i + 1, len(rows))
                    ]
                    task_metrics["candidate_pairwise_style_distance"].append(float(np.mean([1 - s for s in sims])))
            summary: dict[str, Any] = {"n_generations": len(generated_rows)}
            if generated_rows:
                latency_values = [float(row.get("latency_seconds", 0.0)) for row in generated_rows]
                cap_hits = [bool(row.get("output_at_or_over_token_cap", False)) for row in generated_rows]
                summary["latency_p95_seconds"] = float(np.quantile(latency_values, 0.95))
                summary["output_cap_proxy_rate"] = float(np.mean(cap_hits))
                summary["mean_output_tokens"] = float(np.mean([int(row.get("output_tokens", 0)) for row in generated_rows]))
            metric_names = sorted({name for metrics in per_writer.values() for name in metrics})
            for name in metric_names:
                summary[name] = bootstrap({w: values.get(name, []) for w, values in per_writer.items()})
            result["arms"][arm][str(k)] = summary

    # M1 comparisons use the same writer in each arm. Bootstrap the per-writer
    # score differences so intervals reflect the paired dev design.
    paired_specs = [
        ("E_rhetorical_role_retrieval", "F_dossier_only_control"),
        ("E_rhetorical_role_retrieval", "B_naive_few_shot"),
        ("F_dossier_only_control", "B_naive_few_shot"),
    ]
    available_arms = {row["arm"] for row in records}
    paired_differences: dict[str, Any] = {}
    for left_arm, right_arm in paired_specs:
        if left_arm not in available_arms or right_arm not in available_arms:
            continue
        comparison_key = f"{left_arm}_minus_{right_arm}"
        paired_differences[comparison_key] = {}
        for k in k_values:
            differences_by_writer: dict[str, list[float]] = defaultdict(list)
            for task in tasks:
                left_k = 0 if left_arm == "A_zero_shot_one_line" else k
                right_k = 0 if right_arm == "A_zero_shot_one_line" else k
                left_rows = record_map[(task["task_id"], left_arm, left_k)]
                right_rows = record_map[(task["task_id"], right_arm, right_k)]
                if not left_rows or not right_rows:
                    continue

                def unseen_pair_accuracy(rows: list[dict[str, Any]]) -> float:
                    target = rows[0].get("voice_target_id", task["writer_id"])
                    candidate = vectors[sha(rows[0]["output"])]
                    scores = {writer: cosine(candidate, ref) for writer, ref in refs.items()}
                    own = scores[target]
                    return float(
                        np.mean([own > score for writer, score in scores.items() if writer != target])
                    )

                differences_by_writer[task["writer_id"]].append(
                    unseen_pair_accuracy(left_rows) - unseen_pair_accuracy(right_rows)
                )
            paired_differences[comparison_key][str(k)] = bootstrap(differences_by_writer)
    if paired_differences:
        result["paired_unseen_reference_pair_accuracy_differences"] = paired_differences
    return result


def evaluate(
    split: str,
    evaluator_name: str,
    long_form: bool = False,
    ai_source: bool = False,
    external_baseline: bool = False,
    retrieval_experiment: bool = False,
) -> dict[str, Any]:
    config = read_json(CONFIG)
    if retrieval_experiment and (split != "dev" or long_form or ai_source or external_baseline):
        raise ValueError("The retrieval experiment evaluator is restricted to the short-text dev split.")
    if split == "test" and not (long_form or ai_source or external_baseline):
        require_frozen_test_protocol(config)
    selection = read_json(SELECTION)
    if retrieval_experiment:
        tasks = [task for task in selection["short_tasks"] if task["split"] == "dev"]
        baseline_records = read_jsonl(RUN_DIR / "dev_outputs.jsonl")
        baseline_records = [
            row
            for row in baseline_records
            if row.get("arm") in {"A_zero_shot_one_line", "B_naive_few_shot"}
            and row.get("seed") == config["dev_seeds"][-1]
        ]
        retrieval_records = [
            row
            for row in read_jsonl(RUN_DIR / "retrieval_dev_outputs.jsonl")
            if row.get("seed") == config["dev_seeds"][-1]
        ]
        dossier_only_records = [
            row
            for row in read_jsonl(RUN_DIR / "dossier_only_dev_outputs.jsonl")
            if row.get("seed") == config["dev_seeds"][-1]
        ]
        records = baseline_records + retrieval_records + dossier_only_records
    elif external_baseline:
        tasks = [task for task in selection["short_tasks"] if task["split"] == "dev"]
        records = read_jsonl(RUN_DIR / "tinystyler_outputs.jsonl")
    elif long_form:
        tasks = selection["long_tasks"]
        records = read_jsonl(RUN_DIR / "long_outputs.jsonl")
    elif ai_source:
        tasks = read_json(AI_TASKS)["tasks"]
        records = read_jsonl(RUN_DIR / "ai_rewrite_outputs.jsonl")
    else:
        tasks = [task for task in selection["short_tasks"] if task["split"] == split]
        records = read_jsonl(RUN_DIR / f"{split}_outputs.jsonl")
        if split == "dev":
            records += read_jsonl(RUN_DIR / "control_outputs.jsonl")
    if not records:
        raise RuntimeError(f"No cached {split} generations available.")
    texts = [text for task in tasks for text in [*task["profile_samples"], *task["heldout_references"]]]
    texts += [task["source_text"] for task in tasks if task.get("source_text")]
    texts += [row["output"] for row in records]
    if evaluator_name == "star":
        model_id = config["style_evaluation_model"]
        revision = config["style_evaluation_revision"]
        encoder = StarEncoder(config)
        cache_path = RUN_DIR / "embeddings_star.jsonl"
    elif evaluator_name == "styledistance":
        model_id = config["candidate_reranker_model"]
        revision = config["candidate_reranker_revision"]
        encoder = StyleDistanceEncoder(config)
        cache_path = RUN_DIR / "embeddings_styledistance.jsonl"
    else:
        raise ValueError("evaluator_name must be 'star' or 'styledistance'")
    vectors = embed_all(encoder, texts, cache_path, model_id, revision)
    metrics = compute_metrics(
        tasks, records, vectors, evaluator_name,
        long_form=long_form, ai_source=ai_source, external_baseline=external_baseline,
    )
    if retrieval_experiment:
        output_path = RUN_DIR / f"m1_dev_{evaluator_name}_metrics.json"
    elif external_baseline:
        output_path = RUN_DIR / f"tinystyler_{evaluator_name}_metrics.json"
    elif long_form:
        output_path = RUN_DIR / f"long_{evaluator_name}_metrics.json"
    elif ai_source:
        output_path = RUN_DIR / f"ai_source_{evaluator_name}_metrics.json"
    else:
        output_path = RUN_DIR / f"{split}_{evaluator_name}_metrics.json"
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--evaluator", choices=["star", "styledistance"], default="star")
    parser.add_argument("--long-form", action="store_true")
    parser.add_argument("--ai-source", action="store_true")
    parser.add_argument("--external-baseline", action="store_true")
    parser.add_argument(
        "--retrieval-experiment",
        action="store_true",
        help="evaluate M1 retrieval against the matched Dossier-only control",
    )
    args = parser.parse_args()
    evaluate(
        args.split, args.evaluator, long_form=args.long_form,
        ai_source=args.ai_source, external_baseline=args.external_baseline,
        retrieval_experiment=args.retrieval_experiment,
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data import get_dataset_csv, inspect_and_select


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "walking_skeleton.json"
RUN_DIR = ROOT / "runs" / "walking_skeleton"
HF_CACHE = ROOT / "hf_cache"
PROMPT_PATHS = {
    "A_zero_shot_one_line": ROOT / "prompts" / "baseline_a_v1.txt",
    "B_naive_few_shot": ROOT / "prompts" / "baseline_b_v1.txt",
}

FUNCTION_WORDS = "a about above after again against all am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours yourself yourselves".split()
PUNCT = list(".,;:!?—–-…()[]{}\"'`“”‘’")
WORD_RE = re.compile(r"\b[\w’'-]+\b", flags=re.UNICODE)
SENT_RE = re.compile(r"(?<=[.!?])\s+")


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def truncate_tokens(text: str, tokenizer: Any, limit: int) -> str:
    ids = tokenizer.encode(text)
    if len(ids) <= limit:
        return text
    return tokenizer.decode(ids[:limit])


def format_prompt(arm: str, task: dict[str, Any], tokenizer: Any, max_profile_tokens: int) -> str:
    source = task["source_text"]
    if arm == "A_zero_shot_one_line":
        template = PROMPT_PATHS[arm].read_text(encoding="utf-8").rstrip("\n")
        user = template.replace("{source}", source)
    else:
        samples = [truncate_tokens(s, tokenizer, max_profile_tokens) for s in task["profile_samples"]]
        sample_block = "\n\n--- SAMPLE ---\n\n".join(samples)
        template = PROMPT_PATHS[arm].read_text(encoding="utf-8").rstrip("\n")
        user = template.replace("{samples}", sample_block).replace("{source}", source)
    messages = [{"role": "user", "content": user}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def output_cache_key(config: dict[str, Any], task: dict[str, Any], arm: str, seed: int, prompt: str) -> str:
    manifest = {
        "model_repo": config["model_repo"],
        "model_revision": config["model_revision"],
        "temperature": config["temperature"],
        "top_p": config["top_p"],
        "seed": seed,
        "arm": arm,
        "task_id": task["task_id"],
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    result: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        result[item["cache_key"]] = item
    return result


def append_cache(path: Path, item: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")
        file.flush()


def run_generations(config: dict[str, Any], tasks: list[dict[str, Any]], force: bool = False) -> list[dict[str, Any]]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RUN_DIR / "outputs.jsonl"
    if force and cache_path.exists():
        cache_path.unlink()
    cache = {} if force else load_cache(cache_path)

    model_path = snapshot_download(
        repo_id=config["model_repo"],
        revision=config["model_revision"],
        cache_dir=str(HF_CACHE),
    )
    model, tokenizer = load(model_path, revision=config["model_revision"], trust_remote_code=False)
    sampler = make_sampler(temp=config["temperature"], top_p=config["top_p"])
    records: list[dict[str, Any]] = []
    arms = config["prompt_arms"]

    for task in tasks:
        for arm in arms:
            prompt = format_prompt(arm, task, tokenizer, config["profile_max_tokens"])
            prompt_tokens = len(tokenizer.encode(prompt))
            if prompt_tokens > config["max_prompt_tokens"]:
                raise RuntimeError(f"Prompt over budget: {task['task_id']} {arm} {prompt_tokens}")
            for seed in config["seeds"]:
                key = output_cache_key(config, task, arm, seed, prompt)
                if key in cache:
                    records.append(cache[key])
                    continue
                mx.random.seed(seed)
                start = time.perf_counter()
                generated = generate(
                    model,
                    tokenizer,
                    prompt=prompt,
                    max_tokens=config["max_new_tokens"],
                    sampler=sampler,
                    verbose=False,
                )
                elapsed = time.perf_counter() - start
                record = {
                    "cache_key": key,
                    "task_id": task["task_id"],
                    "writer_id": task["writer_id"],
                    "source_type": task["source_type"],
                    "arm": arm,
                    "prompt_version": PROMPT_PATHS[arm].name,
                    "seed": seed,
                    "temperature": config["temperature"],
                    "top_p": config["top_p"],
                    "model_repo": config["model_repo"],
                    "model_revision": config["model_revision"],
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": len(tokenizer.encode(generated)),
                    "latency_seconds": elapsed,
                    "output": generated.strip(),
                }
                append_cache(cache_path, record)
                cache[key] = record
                records.append(record)
                print(f"{task['task_id']} {arm} seed={seed} tokens={record['output_tokens']} latency={elapsed:.2f}s")

    return records


def stylometric_vector(text: str) -> np.ndarray:
    lower = text.lower()
    words = WORD_RE.findall(lower)
    total_words = max(len(words), 1)
    counts = Counter(words)
    function = [counts[word] / total_words for word in FUNCTION_WORDS]
    punct = [text.count(char) / total_words for char in PUNCT]
    sentences = [s for s in SENT_RE.split(text.strip()) if s.strip()]
    sent_lengths = [len(WORD_RE.findall(s)) for s in sentences] or [len(words)]
    sent_mean = statistics.mean(sent_lengths)
    sent_sd = statistics.pstdev(sent_lengths) if len(sent_lengths) > 1 else 0.0
    word_lengths = [len(w) for w in words] or [0]
    vocab = len(set(words)) / total_words
    stats = [
        np.log1p(total_words),
        np.log1p(len(sentences)),
        sent_mean / 40.0,
        sent_sd / 40.0,
        statistics.mean(word_lengths) / 12.0,
        vocab,
        sum(1 for s in sentences if len(WORD_RE.findall(s)) < 5) / max(len(sentences), 1),
        text.count("\n") / max(total_words, 1),
        sum(char.isupper() for char in text) / max(len(text), 1),
        sum(char.isdigit() for char in text) / max(len(text), 1),
    ]
    return np.asarray(function + punct + stats, dtype=float)


def cluster_mean_ci(per_writer: dict[str, list[float]], seed: int = 20261203) -> dict[str, Any]:
    values = np.asarray([np.mean(v) for v in per_writer.values() if v], dtype=float)
    if not len(values):
        return {"mean": None, "sd_between_writers": None, "ci95": None, "n_writers": 0}
    if len(values) == 1:
        return {"mean": float(values[0]), "sd_between_writers": None, "ci95": None, "n_writers": 1}
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(10_000, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(np.mean(values)),
        "sd_between_writers": float(np.std(values, ddof=1)),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "n_writers": int(len(values)),
    }


def compute_metrics(tasks: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    by_task = {task["task_id"]: task for task in tasks}
    outputs: dict[str, dict[str, list[str]]] = {}
    for row in records:
        outputs.setdefault(row["task_id"], {}).setdefault(row["arm"], []).append(row["output"])

    reference_texts = [text for task in tasks for text in task["profile_samples"]]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=40_000)
    vectorizer.fit(reference_texts)
    profile_chars: dict[str, Any] = {}
    heldout_chars: dict[str, Any] = {}
    profile_surface: dict[str, np.ndarray] = {}
    heldout_surface: dict[str, np.ndarray] = {}
    for task in tasks:
        writer = task["writer_id"]
        p = vectorizer.transform(task["profile_samples"])
        h = vectorizer.transform(task["heldout_references"])
        profile_chars[writer] = np.asarray(p.mean(axis=0))
        heldout_chars[writer] = np.asarray(h.mean(axis=0))
        profile_surface[writer] = np.mean([stylometric_vector(t) for t in task["profile_samples"]], axis=0)
        heldout_surface[writer] = np.mean([stylometric_vector(t) for t in task["heldout_references"]], axis=0)

    result: dict[str, Any] = {"authors": len(tasks), "tasks": len(records), "arms": {}}
    writer_ids = [task["writer_id"] for task in tasks]
    for arm in load_config()["prompt_arms"]:
        arm_rows = [r for r in records if r["arm"] == arm]
        char_top1: list[float] = []
        surface_top1: list[float] = []
        unseen_char_auc: list[float] = []
        unseen_surface_auc: list[float] = []
        distinct_counts: list[float] = []
        char_diversity: list[float] = []
        source_token_recall: list[float] = []
        output_source_length_ratio: list[float] = []
        per_writer: dict[str, dict[str, list[float]]] = {}
        latencies = [r["latency_seconds"] for r in arm_rows]
        token_counts = [r["output_tokens"] for r in arm_rows]

        for task in tasks:
            task_rows = [r for r in arm_rows if r["task_id"] == task["task_id"]]
            generated = [r["output"] for r in task_rows]
            if not generated:
                continue
            # Three separate seeded generations are candidates for this baseline arm.
            normalized = [re.sub(r"\s+", " ", text.lower()).strip() for text in generated]
            distinct_ratio = len(set(normalized)) / len(normalized)
            distinct_counts.append(distinct_ratio)
            output_char = vectorizer.transform(generated)
            writer_metrics = per_writer.setdefault(task["writer_id"], {})
            writer_metrics.setdefault("candidate_distinct_ratio_across_seeds", []).append(distinct_ratio)
            if output_char.shape[0] > 1:
                sims = cosine_similarity(output_char)
                off_diag = sims[np.triu_indices_from(sims, k=1)]
                diversity = float(np.mean(1.0 - off_diag))
                char_diversity.append(diversity)
                writer_metrics.setdefault("candidate_mean_pairwise_char_distance", []).append(diversity)

            for row, out_vec in zip(task_rows, output_char):
                surface = stylometric_vector(row["output"])
                source_tokens = set(WORD_RE.findall(by_task[row["task_id"]]["source_text"].lower()))
                output_tokens = set(WORD_RE.findall(row["output"].lower()))
                if source_tokens:
                    retention = len(source_tokens & output_tokens) / len(source_tokens)
                    source_token_recall.append(retention)
                    writer_metrics.setdefault("mean_source_type_token_recall_proxy", []).append(retention)
                source_words = max(by_task[row["task_id"]]["source_words"], 1)
                length_ratio = len(WORD_RE.findall(row["output"])) / source_words
                output_source_length_ratio.append(length_ratio)
                writer_metrics.setdefault("mean_output_to_source_word_count_ratio", []).append(length_ratio)
                char_scores = [
                    float(cosine_similarity(out_vec, heldout_chars[writer])[0, 0])
                    for writer in writer_ids
                ]
                surface_scores = [
                    float(cosine_similarity(surface.reshape(1, -1), heldout_surface[writer].reshape(1, -1))[0, 0])
                    for writer in writer_ids
                ]
                target_index = writer_ids.index(task["writer_id"])
                char_hit = float(int(np.argmax(char_scores) == target_index))
                surface_hit = float(int(np.argmax(surface_scores) == target_index))
                char_top1.append(char_hit)
                surface_top1.append(surface_hit)
                writer_metrics.setdefault("author_top1_char_ngram", []).append(char_hit)
                writer_metrics.setdefault("author_top1_surface_stylometry", []).append(surface_hit)

                other_char = [score for idx, score in enumerate(char_scores) if idx != target_index]
                other_surface = [score for idx, score in enumerate(surface_scores) if idx != target_index]
                char_pair = float(np.mean([char_scores[target_index] > score for score in other_char]))
                surface_pair = float(np.mean([surface_scores[target_index] > score for score in other_surface]))
                unseen_char_auc.append(char_pair)
                unseen_surface_auc.append(surface_pair)
                writer_metrics.setdefault("unseen_reference_pair_accuracy_char_ngram", []).append(char_pair)
                writer_metrics.setdefault("unseen_reference_pair_accuracy_surface_stylometry", []).append(surface_pair)

        writer_bootstrap = {
            metric: cluster_mean_ci({writer: metrics.get(metric, []) for writer, metrics in per_writer.items()})
            for metric in next(iter(per_writer.values())).keys()
        } if per_writer else {}

        result["arms"][arm] = {
            "n_generations": len(arm_rows),
            "author_top1_char_ngram": float(np.mean(char_top1)) if char_top1 else None,
            "author_top1_surface_stylometry": float(np.mean(surface_top1)) if surface_top1 else None,
            "unseen_reference_pair_accuracy_char_ngram": float(np.mean(unseen_char_auc)) if unseen_char_auc else None,
            "unseen_reference_pair_accuracy_surface_stylometry": float(np.mean(unseen_surface_auc)) if unseen_surface_auc else None,
            "candidate_distinct_ratio_across_seeds": float(np.mean(distinct_counts)) if distinct_counts else None,
            "candidate_mean_pairwise_char_distance": float(np.mean(char_diversity)) if char_diversity else None,
            "mean_source_type_token_recall_proxy": float(np.mean(source_token_recall)) if source_token_recall else None,
            "mean_output_to_source_word_count_ratio": float(np.mean(output_source_length_ratio)) if output_source_length_ratio else None,
            "mean_latency_seconds": float(np.mean(latencies)) if latencies else None,
            "p95_latency_seconds": float(np.quantile(latencies, 0.95)) if latencies else None,
            "mean_output_tokens": float(np.mean(token_counts)) if token_counts else None,
            "writer_bootstrap_95ci": writer_bootstrap,
            "style_metrics_note": "Exploratory corpus stylometry only; not STEB-validated and not a final voice-fidelity result.",
        }

    # Real-vs-real sanity calibration: profile representation versus unseen same-author
    # references, ranked against all other authors' unseen references.
    calibration: list[float] = []
    for task in tasks:
        target = task["writer_id"]
        target_score = float(cosine_similarity(profile_chars[target], heldout_chars[target])[0, 0])
        distractor_scores = [
            float(cosine_similarity(profile_chars[target], heldout_chars[w])[0, 0])
            for w in writer_ids
            if w != target
        ]
        calibration.append(float(np.mean([target_score > score for score in distractor_scores])))
    result["real_vs_real_profile_to_unseen_reference_pair_accuracy_char_ngram"] = float(np.mean(calibration))
    result["metrics_caveat"] = (
        "These exploratory signals are not final acceptance metrics. The authorship corpus is short online blog text; "
        "its results do not establish performance on long nonfiction."
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Ignore cached generations and regenerate.")
    args = parser.parse_args()
    config = load_config()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    data_path = get_dataset_csv(config, HF_CACHE)
    selection = inspect_and_select(data_path, config, RUN_DIR)
    tasks = selection["short_tasks"]
    if len(tasks) < 10:
        raise RuntimeError(f"Walking skeleton selected only {len(tasks)} authors; expected at least 10.")
    records = run_generations(config, tasks, force=args.force)
    metrics = compute_metrics(tasks, records)
    summary = {
        "run_name": config["run_name"],
        "config": config,
        "data_selection_summary": {
            "short_authors": len(tasks),
            "long_form_authors_available": len(selection["long_tasks"]),
            "short_text_definition_words": [config["short_min_words"], config["short_max_words"]],
            "long_text_definition_words_min": config["long_min_words"],
            "eligible_adult_authors_short": selection["eligible_adult_authors_short"],
            "eligible_adult_authors_long": selection["eligible_adult_authors_long"],
        },
        "metrics": metrics,
        "data_sha256": selection["dataset_file_sha256"],
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (RUN_DIR / "walking_skeleton_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()

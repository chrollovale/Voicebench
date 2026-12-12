"""Development-only evaluation arm for the app's rhetorical-role retrieval."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from .local_worker import build_prompt
from .rhetorical_retrieval import build_retrieval_index, retrieve_role_examples
from .style_dossier import build_style_dossier
from .tier0_runner import append, cache_key, read_cache, read_json, truncate_tokens


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "tier0.json"
SELECTION = ROOT / "runs" / "tier0" / "tier0_data_selection.json"
OUT_DIR = ROOT / "runs" / "tier0"
HF_CACHE = ROOT / "hf_cache"
OUTPUT_PATH = OUT_DIR / "retrieval_dev_outputs.jsonl"
ARM = "E_rhetorical_role_retrieval"
DOSSIER_ONLY_ARM = "F_dossier_only_control"
DOSSIER_ONLY_OUTPUT_PATH = OUT_DIR / "dossier_only_dev_outputs.jsonl"


def make_prompt(
    task: dict[str, Any], k: int, tokenizer: Any, include_retrieval: bool = True
) -> tuple[str, list[str]]:
    samples = [
        truncate_tokens(sample, tokenizer, 250)
        for sample in task["profile_samples"][:k]
    ]
    dossier = build_style_dossier(
        samples,
        "Fictional voice",
        profile_id=f"tier0-retrieval-{task['task_id']}-k{len(samples)}",
    )
    retrieval = (
        retrieve_role_examples(build_retrieval_index(samples), task["source_text"])
        if include_retrieval
        else {"examples": [], "retrievals": []}
    )
    prompt = build_prompt(
        tokenizer,
        samples,
        task["source_text"],
        "Standard",
        False,
        dossier,
        retrieval["examples"],
        include_reference_samples_when_no_retrieval=include_retrieval,
    )
    return prompt, [item["retrieval_id"] for item in retrieval["retrievals"]]


def run_dev(arm: str = ARM) -> list[dict[str, Any]]:
    if arm not in {ARM, DOSSIER_ONLY_ARM}:
        raise ValueError(f"Unsupported M1 development arm: {arm}")
    output_path = OUTPUT_PATH if arm == ARM else DOSSIER_ONLY_OUTPUT_PATH
    config = read_json(CONFIG)
    selection = read_json(SELECTION)
    tasks = [task for task in selection["short_tasks"] if task["split"] == "dev"]
    if not tasks:
        raise RuntimeError("No development tasks are available for retrieval evaluation.")

    cache = read_cache(output_path)
    model_path = snapshot_download(
        repo_id=config["model_repo"],
        revision=config["model_revision"],
        cache_dir=str(HF_CACHE),
    )
    model, tokenizer = load(
        model_path,
        revision=config["model_revision"],
        trust_remote_code=False,
    )
    sampler = make_sampler(temp=config["temperature"], top_p=config["top_p"])
    prepared: dict[tuple[str, int], tuple[str, list[str], int]] = {}
    maxima = {k: 0 for k in config["k_values"]}
    over_budget: list[tuple[str, int, int]] = []
    for task in tasks:
        for k in config["k_values"]:
            effective_k = min(k, len(task["profile_samples"]))
            prompt, retrieval_ids = make_prompt(
                task, effective_k, tokenizer, include_retrieval=arm == ARM
            )
            prompt_tokens = len(tokenizer.encode(prompt))
            prepared[(task["task_id"], effective_k)] = (prompt, retrieval_ids, prompt_tokens)
            maxima[effective_k] = max(maxima[effective_k], prompt_tokens)
            if prompt_tokens > config["max_prompt_tokens"]:
                over_budget.append((task["task_id"], effective_k, prompt_tokens))
    if over_budget:
        task_id, k, token_count = over_budget[0]
        raise RuntimeError(
            f"Prompt preflight found {len(over_budget)} over-budget case(s); "
            f"first is {task_id} k={k}: {token_count} tokens. No generations were started."
        )
    print(f"prompt preflight max tokens by k: {maxima}", flush=True)
    schedule = [
        (task, k, config["dev_seeds"][-1])
        for task in tasks
        for k in config["k_values"]
    ]
    records: list[dict[str, Any]] = []
    for task, k, seed in schedule:
        effective_k = min(k, len(task["profile_samples"]))
        prompt, retrieval_ids, prompt_tokens = prepared[(task["task_id"], effective_k)]
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        key = cache_key(config, task, arm, effective_k, seed, prompt)
        if key in cache:
            records.append(cache[key])
            continue

        mx.random.seed(seed)
        started = time.perf_counter()
        output = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=config["max_new_tokens"],
            sampler=sampler,
            verbose=False,
        ).strip()
        latency = time.perf_counter() - started
        record = {
            "cache_key": key,
            "task_id": task["task_id"],
            "writer_id": task["writer_id"],
            "voice_target_id": task["writer_id"],
            "split": "dev",
            "source_type": task["source_type"],
            "arm": arm,
            "k": effective_k,
            "seed": seed,
            "model_repo": config["model_repo"],
            "model_revision": config["model_revision"],
            "temperature": config["temperature"],
            "top_p": config["top_p"],
            "prompt_sha256": prompt_sha,
            "prompt_tokens": prompt_tokens,
            "output_tokens": len(tokenizer.encode(output)),
            "max_new_tokens": config["max_new_tokens"],
            "output_at_or_over_token_cap": len(tokenizer.encode(output)) >= config["max_new_tokens"],
            "latency_seconds": latency,
            "retrieval_ids": retrieval_ids,
            "output": output,
        }
        append(output_path, record)
        cache[key] = record
        records.append(record)
        print(
            f"{arm} dev {task['task_id']} k={effective_k} seed={seed} "
            f"retrieved={len(retrieval_ids)} tokens={record['output_tokens']} "
            f"latency={latency:.2f}s",
            flush=True,
        )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dossier-only",
        action="store_true",
        help="run the matched Dossier-only control without rhetorical-role retrieval",
    )
    args = parser.parse_args()
    arm = DOSSIER_ONLY_ARM if args.dossier_only else ARM
    generated = run_dev(arm)
    print(f"cached-or-generated development outputs for {arm}: {len(generated)}")

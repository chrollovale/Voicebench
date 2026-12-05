from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from .evaluation_protocol import require_frozen_test_protocol


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "tier0.json"
SELECTION = ROOT / "runs" / "tier0" / "tier0_data_selection.json"
OUT_DIR = ROOT / "runs" / "tier0"
HF_CACHE = ROOT / "hf_cache"
PROMPTS = {
    "A_zero_shot_one_line": ROOT / "prompts" / "baseline_a_v1.txt",
    "B_naive_few_shot": ROOT / "prompts" / "baseline_b_v1.txt",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def truncate_tokens(text: str, tokenizer: Any, limit: int) -> str:
    ids = tokenizer.encode(text)
    return text if len(ids) <= limit else tokenizer.decode(ids[:limit])


def prompt_for(arm: str, task: dict[str, Any], k: int, tokenizer: Any) -> str:
    template = PROMPTS[arm].read_text(encoding="utf-8").rstrip("\n")
    if arm == "A_zero_shot_one_line":
        user = template.replace("{source}", task["source_text"])
    else:
        samples = [truncate_tokens(sample, tokenizer, 250) for sample in task["profile_samples"][:k]]
        user = template.replace("{samples}", "\n\n--- SAMPLE ---\n\n".join(samples))
        user = user.replace("{source}", task["source_text"])
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
    )


def cache_key(config: dict[str, Any], task: dict[str, Any], arm: str, k: int, seed: int, prompt: str) -> str:
    payload = {
        "model_repo": config["model_repo"],
        "model_revision": config["model_revision"],
        "temperature": config["temperature"],
        "top_p": config["top_p"],
        "seed": seed,
        "arm": arm,
        "k": k,
        "task_id": task["task_id"],
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def read_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            cache[record["cache_key"]] = record
    return cache


def append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()


def run(split: str, long_form: bool = False) -> list[dict[str, Any]]:
    config = read_json(CONFIG)
    if split == "test" and not long_form:
        require_frozen_test_protocol(config)
    selection = read_json(SELECTION)
    tasks = selection["long_tasks"] if long_form else [t for t in selection["short_tasks"] if t["split"] == split]
    if not tasks:
        raise RuntimeError(f"No Tier 0 tasks selected for split={split}, long_form={long_form}.")
    seeds = config["test_seeds"] if split == "test" or long_form else config["dev_seeds"]
    output_path = OUT_DIR / ("long_outputs.jsonl" if long_form else f"{split}_outputs.jsonl")
    cache = read_cache(output_path)

    model_path = snapshot_download(
        repo_id=config["model_repo"], revision=config["model_revision"], cache_dir=str(HF_CACHE)
    )
    model, tokenizer = load(model_path, revision=config["model_revision"], trust_remote_code=False)
    sampler = make_sampler(temp=config["temperature"], top_p=config["top_p"])
    records: list[dict[str, Any]] = []
    if long_form:
        schedule = [(task, arm, 3) for task in tasks for arm in config["arms"]]
        max_new_tokens = 4096
    else:
        # A is k-invariant; generate it once per task/seed and reuse the same record
        # for comparisons to each B(k), avoiding duplicate inference calls.
        schedule = [(task, "A_zero_shot_one_line", 0) for task in tasks]
        schedule += [
            (task, "B_naive_few_shot", k)
            for task in tasks
            for k in config["k_values"]
        ]
        max_new_tokens = config["max_new_tokens"]

    for task, arm, k in schedule:
        effective_k = min(k, len(task["profile_samples"]))
        for seed in seeds:
            prompt = prompt_for(arm, task, effective_k, tokenizer)
            prompt_tokens = len(tokenizer.encode(prompt))
            if prompt_tokens > config["max_prompt_tokens"]:
                raise RuntimeError(f"Prompt over budget: {task['task_id']} {arm} k={k}: {prompt_tokens}")
            key = cache_key(config, task, arm, effective_k, seed, prompt)
            if key in cache:
                records.append(cache[key])
                continue
            mx.random.seed(seed)
            start = time.perf_counter()
            output = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_new_tokens,
                sampler=sampler,
                verbose=False,
            ).strip()
            elapsed = time.perf_counter() - start
            record = {
                "cache_key": key,
                "task_id": task["task_id"],
                "writer_id": task["writer_id"],
                "voice_target_id": task["writer_id"],
                "split": task.get("split", "long_form"),
                "source_type": task["source_type"],
                "arm": arm,
                "k": effective_k,
                "seed": seed,
                "model_repo": config["model_repo"],
                "model_revision": config["model_revision"],
                "temperature": config["temperature"],
                "top_p": config["top_p"],
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "prompt_tokens": prompt_tokens,
                "output_tokens": len(tokenizer.encode(output)),
                "max_new_tokens": max_new_tokens,
                "output_at_or_over_token_cap": len(tokenizer.encode(output)) >= max_new_tokens,
                "latency_seconds": elapsed,
                "output": output,
            }
            append(output_path, record)
            cache[key] = record
            records.append(record)
            print(
                f"{task['task_id']} {arm} k={effective_k} seed={seed} "
                f"tokens={record['output_tokens']} latency={elapsed:.2f}s",
                flush=True,
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--long-form", action="store_true")
    args = parser.parse_args()
    records = run(args.split, args.long_form)
    print(f"cached-or-generated records returned: {len(records)}")


if __name__ == "__main__":
    main()

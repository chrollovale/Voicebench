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


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "tier0.json"
SELECTION_PATH = ROOT / "runs" / "tier0" / "tier0_data_selection.json"
AI_TASKS_PATH = ROOT / "runs" / "tier0" / "ai_source_tasks.json"
OUT_DIR = ROOT / "runs" / "tier0"
HF_CACHE = ROOT / "hf_cache"
PROMPTS = {
    "B_naive_few_shot": ROOT / "prompts" / "baseline_b_v1.txt",
    "C_wrong_voice_few_shot": ROOT / "prompts" / "baseline_b_v1.txt",
    "D_neutral_paraphrase": ROOT / "prompts" / "neutral_paraphrase_v1.txt",
    "AI_source_generation": ROOT / "prompts" / "ai_source_v1.txt",
}
TOPICS = [
    "how public libraries organize and lend digital books",
    "why apartment buildings need routine fire-door inspections",
    "how a household can compare electricity plans",
    "what happens to rainwater after it enters a city drain",
    "how community gardens divide shared watering duties",
    "why small businesses keep inventory records",
    "how bicycle lights improve visibility after sunset",
    "what a school bus maintenance schedule usually covers",
    "how a neighborhood can prepare for a short power outage",
    "why food labels list serving sizes and ingredients",
    "how museums protect paper documents from humidity",
    "what a basic home composting system needs",
    "how public transit agencies plan weekend service",
    "why clinics confirm appointments before a visit",
    "how reusable water bottles should be cleaned",
    "what affects the drying time of household paint",
    "how farmers markets handle unsold produce",
    "why a phone battery charges more slowly near full capacity",
    "how a city schedules street-tree maintenance",
    "what information a useful emergency contact card includes",
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["cache_key"]] = row
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def format_prompt(arm: str, task: dict[str, Any], k: int, tokenizer: Any, config: dict[str, Any]) -> str:
    template_path = ROOT / config["ai_source_prompt"] if arm == "AI_source_generation" else PROMPTS[arm]
    template = template_path.read_text(encoding="utf-8").rstrip("\n")
    if arm == "AI_source_generation":
        user = template.replace("{topic}", task["topic"])
    elif arm == "D_neutral_paraphrase":
        user = template.replace("{source}", task["source_text"])
    else:
        samples = task["wrong_voice_samples"] if arm == "C_wrong_voice_few_shot" else task["profile_samples"][:k]
        sample_text = "\n\n--- SAMPLE ---\n\n".join(samples)
        user = template.replace("{samples}", sample_text).replace("{source}", task["source_text"])
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
    )


def stable_key(config: dict[str, Any], task: dict[str, Any], arm: str, seed: int, prompt: str) -> str:
    details = {
        "model": config["model_repo"],
        "revision": config["model_revision"],
        "temperature": config["temperature"],
        "top_p": config["top_p"],
        "seed": seed,
        "task_id": task["task_id"],
        "arm": arm,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest()


def load_model(config: dict[str, Any]):
    model_path = snapshot_download(
        repo_id=config["model_repo"], revision=config["model_revision"], cache_dir=str(HF_CACHE)
    )
    model, tokenizer = load(model_path, revision=config["model_revision"], trust_remote_code=False)
    return model, tokenizer, make_sampler(temp=config["temperature"], top_p=config["top_p"])


def generate_one(model: Any, tokenizer: Any, sampler: Any, config: dict[str, Any], task: dict[str, Any], arm: str, k: int, seed: int, cache: dict[str, dict[str, Any]], path: Path, source_seed: int | None = None) -> dict[str, Any]:
    prompt = format_prompt(arm, task, k, tokenizer, config)
    prompt_tokens = len(tokenizer.encode(prompt))
    if prompt_tokens > config["max_prompt_tokens"]:
        raise RuntimeError(f"Prompt over budget: {task['task_id']} {arm}: {prompt_tokens}")
    key = stable_key(config, task, arm, seed, prompt)
    if key in cache:
        return cache[key]
    mx.random.seed(seed)
    start = time.perf_counter()
    output = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=config["max_new_tokens"],
        sampler=sampler,
        verbose=False,
    ).strip()
    elapsed = time.perf_counter() - start
    output_tokens = len(tokenizer.encode(output))
    record = {
        "cache_key": key,
        "task_id": task["task_id"],
        "writer_id": task.get("writer_id"),
        "voice_target_id": task.get("wrong_voice_writer_id") if arm == "C_wrong_voice_few_shot" else task.get("writer_id"),
        "split": task.get("split", "dev"),
        "source_type": task.get("source_type", "other_writer_text"),
        "arm": arm,
        "k": k,
        "seed": seed,
        "source_seed": source_seed,
        "model_repo": config["model_repo"],
        "model_revision": config["model_revision"],
        "temperature": config["temperature"],
        "top_p": config["top_p"],
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "max_new_tokens": config["max_new_tokens"],
        "output_at_or_over_token_cap": output_tokens >= config["max_new_tokens"],
        "latency_seconds": elapsed,
        "output": output,
    }
    append_jsonl(path, record)
    cache[key] = record
    print(f"{task['task_id']} {arm} seed={seed} tokens={output_tokens} latency={elapsed:.2f}s", flush=True)
    return record


def run_controls() -> None:
    config = read_json(CONFIG_PATH)
    selection = read_json(SELECTION_PATH)
    tasks = [task for task in selection["short_tasks"] if task["split"] == "dev"]
    path = OUT_DIR / "control_outputs.jsonl"
    cache = read_jsonl(path)
    model, tokenizer, sampler = load_model(config)
    for task in tasks:
        for arm in ["C_wrong_voice_few_shot", "D_neutral_paraphrase"]:
            for seed in config["dev_seeds"]:
                generate_one(model, tokenizer, sampler, config, task, arm, 3, seed, cache, path)


def run_ai_sources() -> None:
    config = read_json(CONFIG_PATH)
    selection = read_json(SELECTION_PATH)
    tasks = [task for task in selection["short_tasks"] if task["split"] == "dev"]
    source_path = OUT_DIR / "ai_source_generation.jsonl"
    cache = read_jsonl(source_path)
    model, tokenizer, sampler = load_model(config)
    ai_tasks: list[dict[str, Any]] = []
    generated = {row["task_id"]: row for row in cache.values()}
    for index, target_task in enumerate(tasks):
        task = {"task_id": f"ai_source_{index:03d}", "topic": TOPICS[index], "source_type": "ai_generated_text"}
        seed = config["ai_source_seed_base"] + index
        record = generate_one(model, tokenizer, sampler, config, task, "AI_source_generation", 0, seed, cache, source_path, source_seed=seed)
        ai_tasks.append({
            "task_id": f"ai_{index:03d}",
            "writer_id": target_task["writer_id"],
            "split": "dev",
            "source_type": "ai_generated_text",
            "topic": TOPICS[index],
            "source_text": record["output"],
            "source_words": len(record["output"].split()),
            "profile_samples": target_task["profile_samples"],
            "heldout_references": target_task["heldout_references"],
            "source_text_hash": hashlib.sha256(record["output"].encode()).hexdigest(),
        })
    AI_TASKS_PATH.write_text(json.dumps({"tasks": ai_tasks}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"AI-generated source tasks cached: {len(ai_tasks)}")


def run_ai_rewrites() -> None:
    config = read_json(CONFIG_PATH)
    ai_tasks = read_json(AI_TASKS_PATH)["tasks"]
    path = OUT_DIR / "ai_rewrite_outputs.jsonl"
    cache = read_jsonl(path)
    model, tokenizer, sampler = load_model(config)
    for task in ai_tasks:
        for seed in config["dev_seeds"]:
            generate_one(model, tokenizer, sampler, config, task, "B_naive_few_shot", 3, seed, cache, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["controls", "ai-sources", "ai-rewrites"], required=True)
    mode = parser.parse_args().mode
    {"controls": run_controls, "ai-sources": run_ai_sources, "ai-rewrites": run_ai_rewrites}[mode]()


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import runpy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from sentence_transformers import SentenceTransformer
from transformers import AutoConfig, AutoTokenizer, T5ForConditionalGeneration, set_seed


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "tier0.json"
SELECTION_PATH = ROOT / "runs" / "tier0" / "tier0_data_selection.json"
RUN_DIR = ROOT / "runs" / "tier0"
HF_CACHE = ROOT / "hf_cache"
OUTPUT_PATH = RUN_DIR / "tinystyler_outputs.jsonl"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {
        row["cache_key"]: row
        for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    }


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def load_official_tinystyler(config: dict[str, Any]):
    external = config["external_baseline"]
    repo_path = snapshot_download(
        repo_id=external["repo"],
        revision=external["revision"],
        cache_dir=str(HF_CACHE),
        allow_patterns=["tinystyler.py"],
    )
    weights = hf_hub_download(
        repo_id=external["repo"],
        filename="tinystyler_model_weights.pt",
        revision=external["revision"],
        cache_dir=str(HF_CACHE),
    )
    t5_path = snapshot_download(
        repo_id=external["t5_repo"],
        revision=external["t5_revision"],
        cache_dir=str(HF_CACHE),
        allow_patterns=["config.json", "generation_config.json", "spiece.model", "tokenizer_config.json", "special_tokens_map.json"],
    )
    style_path = snapshot_download(
        repo_id=external["style_embedding_repo"],
        revision=external["style_embedding_revision"],
        cache_dir=str(HF_CACHE),
    )
    official = runpy.run_path(str(Path(repo_path) / "tinystyler.py"))
    official_class = official["TinyStyler"]

    model_config = AutoConfig.from_pretrained(t5_path, local_files_only=True)
    # Instantiate the exact upstream architecture on meta tensors so the
    # 3.1 GB public checkpoint can be memory-mapped and assigned without
    # holding a second full copy of T5 weights in RAM.
    with torch.device("meta"):
        model = official_class.__new__(official_class)
        torch.nn.Module.__init__(model)
        model.model = T5ForConditionalGeneration(model_config)
        model.use_style = True
        model.ctrl_embed_dim = 768
        model.proj = torch.nn.Linear(768, model_config.d_model)

    try:
        state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
    except TypeError:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    incompat = model.load_state_dict(state, strict=True, assign=True)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError(f"TinyStyler checkpoint mismatch: {incompat}")
    del state
    gc.collect()
    model.eval().to("cpu")

    tokenizer = AutoTokenizer.from_pretrained(t5_path, local_files_only=True)
    style_model = SentenceTransformer(str(style_path), device="cpu")
    return model, tokenizer, style_model


def build_profile_vector(style_model: SentenceTransformer, profile_samples: list[str]) -> torch.Tensor:
    vectors = style_model.encode(
        profile_samples,
        batch_size=min(4, len(profile_samples)),
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    mean = np.mean(vectors, axis=0, dtype=np.float32)
    return torch.from_numpy(mean).unsqueeze(0)


def split_source(text: str, tokenizer: Any, max_tokens: int) -> list[str]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    chunks = [ids[index : index + max_tokens] for index in range(0, len(ids), max_tokens)]
    return [
        tokenizer.decode(chunk, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for chunk in chunks
        if chunk
    ] or [text]


def cache_key(config: dict[str, Any], task: dict[str, Any], seed: int) -> str:
    ext = config["external_baseline"]
    data = {
        "task_id": task["task_id"],
        "source_sha256": sha(task["source_text"]),
        "profile_sha256": sha("\n\n".join(task["profile_samples"][:10])),
        "generator": ext["repo"],
        "generator_revision": ext["revision"],
        "t5_repo": ext["t5_repo"],
        "t5_revision": ext["t5_revision"],
        "style_model": ext["style_embedding_repo"],
        "style_revision": ext["style_embedding_revision"],
        "temperature": ext["temperature"],
        "top_p": ext["top_p"],
        "max_new_tokens": 512,
        "chunk_tokens": ext["chunk_tokens"],
        "seed": seed,
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def generate_one(
    model: Any,
    tokenizer: Any,
    style_model: SentenceTransformer,
    config: dict[str, Any],
    task: dict[str, Any],
    seed: int,
    cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    key = cache_key(config, task, seed)
    if key in cache:
        return cache[key]

    ext = config["external_baseline"]
    device = "cpu"
    profile_vector = build_profile_vector(style_model, task["profile_samples"][:10])
    chunks = split_source(task["source_text"], tokenizer, ext["chunk_tokens"])
    generated: list[str] = []
    per_chunk_latency: list[float] = []
    chunk_output_tokens: list[int] = []
    for index, chunk in enumerate(chunks):
        encoded = tokenizer(chunk, return_tensors="pt", add_special_tokens=True)
        encoded = {key_: value.to(device) for key_, value in encoded.items()}
        derived_seed = seed + index * 100003
        set_seed(derived_seed)
        start = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(
                **encoded,
                style=profile_vector,
                do_sample=True,
                temperature=ext["temperature"],
                top_p=ext["top_p"],
                max_new_tokens=512,
            )
        per_chunk_latency.append(time.perf_counter() - start)
        generated.append(tokenizer.decode(output_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=False))
        chunk_output_tokens.append(max(0, int(output_ids.shape[-1]) - 1))

    output = "\n\n".join(generated).strip()
    record = {
        "cache_key": key,
        "task_id": task["task_id"],
        "writer_id": task["writer_id"],
        "voice_target_id": task["writer_id"],
        "split": "dev",
        "source_type": "other_writer_text",
        "arm": "E_TinyStyler",
        "k": 10,
        "seed": seed,
        "model_repo": ext["repo"],
        "model_revision": ext["revision"],
        "t5_repo": ext["t5_repo"],
        "t5_revision": ext["t5_revision"],
        "style_embedding_repo": ext["style_embedding_repo"],
        "style_embedding_revision": ext["style_embedding_revision"],
        "temperature": ext["temperature"],
        "top_p": ext["top_p"],
        "max_new_tokens_per_chunk": 512,
        "chunk_tokens": ext["chunk_tokens"],
        "chunk_count": len(chunks),
        "model_call_count": len(chunks),
        "chunk_latencies_seconds": per_chunk_latency,
        "chunk_output_tokens": chunk_output_tokens,
        "latency_seconds": sum(per_chunk_latency),
        "source_sha256": sha(task["source_text"]),
        "output_sha256": sha(output),
        "output_tokens": len(tokenizer.encode(output, add_special_tokens=False)),
        "output_at_or_over_token_cap": any(count >= 512 for count in chunk_output_tokens),
        "output": output,
    }
    append_jsonl(OUTPUT_PATH, record)
    cache[key] = record
    print(
        f"{task['task_id']} E_TinyStyler seed={seed} chunks={len(chunks)} "
        f"tokens={record['output_tokens']} latency={record['latency_seconds']:.2f}s",
        flush=True,
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev"], default="dev")
    args = parser.parse_args()
    del args
    config = read_json(CONFIG_PATH)
    selection = read_json(SELECTION_PATH)
    tasks = [task for task in selection["short_tasks"] if task["split"] == "dev"]
    cache = read_cache(OUTPUT_PATH)
    model, tokenizer, style_model = load_official_tinystyler(config)
    for task in tasks:
        for seed in config["external_baseline"]["seeds"]:
            generate_one(model, tokenizer, style_model, config, task, seed, cache)
    print(f"TinyStyler cached-or-generated outputs: {len(cache)}", flush=True)


if __name__ == "__main__":
    main()

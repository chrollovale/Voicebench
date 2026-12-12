# VoiceBench

Python research and evaluation harness with an experimental Rust/macOS prototype for consent-scoped writing-style transfer. The approved product scope is the user's own writing, explicitly consented voices, and fictional voices. Public dataset authors are evaluation-only, not product targets.

## Walking skeleton

The script compares (prompts are versioned files under `prompts/`):

- **A — one-line zero-shot:** `Rewrite the source text in my writing style while preserving its meaning.` No target samples are supplied. It is a deliberately simple baseline and cannot infer an unseen person's style.
- **B — naive few-shot:** one plain instruction plus the three raw profile samples and the source text; no Dossier or retrieval.

Both use one pinned local model: `mlx-community/Qwen2.5-1.5B-Instruct-4bit`, snapshot `8b403126fc14f14cfc99bb4cfa72ecbc129ea677`. Temperature `0.3`, top-p `0.9`, seeds `17, 23, 42`, and max output `384` tokens are pinned in `configs/walking_skeleton.json`. Each arm/author/seed call is cached by prompt hash and run configuration in `runs/walking_skeleton/outputs.jsonl`.

## Data and interpretation

Data source: the Blog Authorship Corpus mirror `tasksource/blog_authorship_corpus`, pinned at `8d658f137b1844d28b533f67888a6d244f6cc28a`. The source corpus contains old online blog posts; adult authors only are selected for this run, and author IDs are replaced with opaque run IDs. The Hub mirror reports Apache-2.0, while the canonical corpus has historically been distributed for non-commercial research. For this harness, use is evaluation-only: do not redistribute its text or use it for product training without a rights review.

The completed walking skeleton uses 20 writers with three short profile examples and two unseen short references each. Its cached outputs and summary are in ignored `runs/walking_skeleton/`. The expanded M0 selection is in ignored `runs/tier0/`: 20 development writers, 200 held-out writers, 10 profile samples plus two held-out references per writer, all-k short tasks, and five disjoint long-form writers with sources/references ≥800 words. Development baselines, controls, the pinned-model AI source slice, long-form runs, TinyStyler, and both embedding evaluations are cached there. The M0 human audit is complete locally. The proposition gates and test protocol were frozen on 2026-12-06; the single 200-writer test run has completed and its aggregate results are in `docs/M0_PLAN.md`. No post-test tuning was performed. The development outputs still miss the recall and zero-critical-error gates.

Short online-post results are proxy evidence only. **Reddit-style results are a proxy for long nonfiction, not evidence of long-nonfiction performance.** The selected corpus is an old web-blog corpus, not Reddit; long-form results must be reported separately. Its upstream terms are research-only/non-commercial; do not redistribute text or use it for product training without a separate rights review.

The walking-skeleton character n-gram and surface-stylometry scores are exploratory, not final voice-fidelity metrics. The Phase 3 contract, Dossier schema, and versioned prompt templates are in `docs/PHASE3_SPEC.md`, `schemas/`, and `prompts/`. M0 uses separate StyleDistance and STAR encoders, in line with STEB's finding that no one embedding wins across all style tasks. TinyStyler is pinned for short-text-only external evaluation at `tinystyler/tinystyler@2a879107b2ec342e57170b82cdc344d5179fa32b`; the 20-writer/three-seed run completed with a memory-mapped checkpoint on CPU. Its Style-Embedding dependency has no declared license in the model card, so keep its use local and research-only pending rights review.

The M0 human audit packet contains 32 blinded rewrite items, 12 randomized pair comparisons, and a separate mapping key. Annotations and answer key remain local under ignored `runs/tier0/`; aggregate results and the verifier score curve are in `docs/M0_PLAN.md`. See `docs/HUMAN_AUDIT_GUIDE.md` for the scoring commands. The held-out test run is complete; its results are descriptive and must not be used for tuning.

The M1 rhetorical retrieval pilot and matched Dossier-only comparison are documented in `docs/M1_RETRIEVAL_REPORT.md` and `docs/M1_DOSSIER_CONTROL_REPORT.md`. Corrected scores exclude prompt echoes and structured outputs; retrieval remains experimental because the 20-writer results are mixed across evaluators and have higher local latency. An exploratory audit also found many E/F outputs barely change the source wording. Exact phrase-overlap results are in `docs/M1_PHRASE_BLEED_REPORT.md`. The packet builder is `scripts/build_m1_review_packet.mjs`; its workbook and answer key remain local because they contain text from the research corpus. See [restore instructions](docs/RESTORE_AFTER_MAC_RESET.md).

## Run

Requires Apple Silicon with Python 3.12 and MLX support.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m voicebench.walking_skeleton
PYTHONPATH=src .venv/bin/python -m voicebench.tier0_runner --split dev
PYTHONPATH=src .venv/bin/python -m voicebench.tier0_runner --long-form
PYTHONPATH=src .venv/bin/python -m voicebench.tier0_aux_runner --mode controls
PYTHONPATH=src .venv/bin/python -m voicebench.tier0_aux_runner --mode ai-sources
PYTHONPATH=src .venv/bin/python -m voicebench.tier0_aux_runner --mode ai-rewrites
PYTHONPATH=src .venv/bin/python -m voicebench.style_eval --split dev --evaluator star
PYTHONPATH=src .venv/bin/python -m voicebench.style_eval --split dev --evaluator styledistance
PYTHONPATH=src .venv/bin/python -m voicebench.tier0_retrieval_runner
PYTHONPATH=src .venv/bin/python -m voicebench.tier0_retrieval_runner --dossier-only
PYTHONPATH=src .venv/bin/python -m voicebench.style_eval --split dev --evaluator star --retrieval-experiment
PYTHONPATH=src .venv/bin/python -m voicebench.style_eval --split dev --evaluator styledistance --retrieval-experiment
PYTHONPATH=src .venv/bin/python -m voicebench.phrase_bleed --split dev
PYTHONPATH=src .venv/bin/python -m voicebench.tinystyler_runner --split dev
PYTHONPATH=src .venv/bin/python -m voicebench.style_eval --external-baseline --evaluator star
PYTHONPATH=src .venv/bin/python -m voicebench.audit_packet --build
PYTHONPATH=src .venv/bin/python -m voicebench.audit_summary
```

Outputs and downloaded data stay under ignored local paths: `runs/`, `data/`, and `hf_cache/`. The script does not upload samples or outputs to a hosted inference API.

## Prebuilt downloads

The [latest GitHub Release](https://github.com/chrollovale/Voicebench/releases/latest) provides the current app shell and a checksum file. The pinned model is unchanged from `v0.1.0`:

- [Voicebench-macOS-arm64.zip](https://github.com/chrollovale/Voicebench/releases/download/v0.1.6/Voicebench-macOS-arm64.zip): the Apple Silicon macOS app shell, version 0.1.6 build 7.
- [Qwen2.5-1.5B-Instruct-4bit-8b403126.zip](https://github.com/chrollovale/Voicebench/releases/download/v0.1.0/Qwen2.5-1.5B-Instruct-4bit-8b403126.zip): the exact pinned MLX model snapshot used by the app, with its Apache-2.0 license.
- [SHA256SUMS.txt](https://github.com/chrollovale/Voicebench/releases/download/v0.1.6/SHA256SUMS.txt): checksums for the current app archive and pinned model archive.

This is an experimental development build, not a standalone installer. The app needs a Voicebench source checkout and its Python 3.12 environment. To use the release assets, clone this repository, create the environment with the commands in “Run”, then extract the app into the checkout's `dist/` folder and the model archive into `hf_cache/`. The model archive already has the Hugging Face cache directory structure. Finally, open `dist/Voicebench.app`. The app is built for Apple Silicon and ad-hoc signed; it is not notarized.

The model files are a quantized MLX conversion from [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), pinned at MLX Community revision `8b403126fc14f14cfc99bb4cfa72ecbc129ea677`. The model repository lists Apache-2.0; the license text is included in the archive and at `third_party/QWEN-LICENSE.txt`. The worker also downloads a pinned 0.2B DeBERTa NLI checkpoint on first use for local meaning-review signals; it is not bundled in the app archive. See [the model and dataset rights matrix](docs/DECISIONS_REQUIRED.md).

## Consent attestation

The product must state that consent is a recorded attestation, not verified proof. That attestation does not independently establish that the uploader owns or has permission to use the writing samples.

## What works, what is experimental, and what is not built

- **Works:** local pinned-model rewriting; separate sample and source inputs; prompt intensity; copy/save; sample scope attestation; bounded versioned local IPC; content-free run traces; a transient evidence-linked style Dossier with observable pattern counts/distributions and a k-dependent quirk cap; local rhetorical-role retrieval using topic-blind surface-style vectors, source-cluster diversity, and content-free retrieval IDs; independent local NLI review plus deterministic checks; a sentence-candidate ledger and literal protected-span checks; honest FLAGGED/UNVERIFIED output.
- **Experimental:** voice transfer quality; uncalibrated NLI review; short-blog and small long-form research results; synthetic mutation probes. The deterministic meaning probe flags 20/20 injected mutations and 0/9 faithful paraphrases on this small synthetic set only; the calibrated red-team gate remains **NOT CALIBRATED**.
- **Not built:** calibrated verifier gate, atomic semantic proposition extraction/alignment/coverage, critical-error repair, LLM-backed Dossier extraction/profile versioning, human-calibrated retrieval/topic-swap evaluation, multi-candidate reranking, calibrated Minimal-Edit voice-fit judgment and source-type measurements, long-document global coherence/resume, edit learning, encrypted storage, and a clean-Mac installer/updater.

See [Architecture](ARCHITECTURE.md), [Security](SECURITY.md), [Privacy](PRIVACY.md), [How Voicebench judges meaning and voice](docs/MEANING_AND_VOICE.md), [Evaluation report](docs/EVALUATION_REPORT.md), [Roadmap](ROADMAP.md), and [release decisions and rights matrix](docs/DECISIONS_REQUIRED.md).

## macOS application prototype

Build the Rust desktop shell and local MLX worker into `dist/Voicebench.app`:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
cd app && cargo test
cd .. && ./scripts/package_macos.sh
open dist/Voicebench.app
```

The app uses the project's `.venv` and pinned model cache, so keep the bundle inside this project folder. Samples, article text, and rewrites stay in memory. The app stores a local consent-attestation record and a content-free run trace in Application Support; the trace contains model settings, seed, counts, status, and latency, never sample, draft, rewrite, or excerpt text. First-time setup may download the pinned Qwen and DeBERTa weights; article text is not sent to a model registry or hosted inference service.

Each generated section uses a transient, locally computed style Dossier and receives two meaning reviews: a second pass from pinned Qwen and an independent local DeBERTa NLI model. The worker builds a temporary local index of profile sentences and retrieves examples by coarse rhetorical role and observable surface-style vectors; topic words are not used for ranking, and exact duplicate samples share one cluster. This heuristic retrieval is not quality-calibrated and does not use a learned semantic embedding model. Full and Minimal-Edit rewrite prompts also receive a transient, source-derived meaning contract with evidence pointers. Deterministic checks review URLs, dates, numbers/units, quotes, code, negation, modality, quantifiers, conditions, counterfactuals, time scope, likely close-context name changes, causal changes, truncation, and sentence additions/omissions. The NLI review checks a bounded set of adjacent sentence contexts when single-sentence entailment is weak. On the same 32-item M0 development labels, the v3 deterministic guard alerted on all 8 critical items and 16/23 items labeled no critical error; this remains uncalibrated and is not independent validation. If a reviewer explicitly marks a section critical or a protected literal changes, the worker restores that section's source wording, preserves the finding as evidence about the discarded candidate, and keeps the result **FLAGGED**. The worker also builds a heuristic ledger with sentence candidates, evidence offsets/hashes, and literal protected-span checks. The Dossier covers recurring surface mechanics only; it does not infer identity, biography, or topic. Its recurrence/confidence values are not calibrated, and it does not perform LLM extraction or profile versioning. Neither the ledger nor Dossier is persisted. These checks do not provide atomic proposition extraction or complete semantic coverage: they can miss meaning changes and can flag harmless rewrites. Runtime alert thresholds remain provisional. Minimal-Edit is an experimental sentence-level feature: its same-model voice-fit judge is uncalibrated, kept sentences are copied exactly, and generation failures preserve the original text. A flagged item is **FLAGGED**; a clean or unavailable review is **UNVERIFIED**. This build never reports **VERIFIED**. Review every result. Retrieval-quality calibration, profile versioning, edit learning, and saved sample evidence offsets remain unimplemented.

The local JSON Lines protocol is version `1.0.0`. Contract schemas live in `schemas/`; `scripts/generate_contract_types.py` generates the Python and Rust types. Run it after schema edits, and `cargo test` fails during build if generated types are stale. The versioned trace-store migration can be rolled back without changing consent attestations. For a portable release, the Python runtime, MLX dependencies, and model still need an installer/first-run setup rather than the current workspace-relative development bundle.

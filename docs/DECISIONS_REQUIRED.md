# Release decisions and rights matrix

**Status: preparation only. No project, product, or commercial-rights decision is made here.** This inspection records public upstream declarations as of 2026-12-05. It is an engineering inventory, not legal advice or a substitute for reviewing the full license and provenance for each artifact.

The approved product scope remains the user's own writing, explicitly consented voices, and fictional voices. Consent is a recorded attestation, not verified proof. Public research authors are evaluation-only. The small code-mixing pilot is approved for after M2; it has not been run.

## Model and dataset inventory

| Artifact and pinned source | Public declaration observed | Current use and distribution boundary |
|---|---|---|
| App generator: [MLX Community Qwen2.5-1.5B-Instruct-4bit at `8b403126`](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/tree/8b403126fc14f14cfc99bb4cfa72ecbc129ea677), converted from [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Both model cards declare Apache-2.0; the base repository publishes its license text. | The app's pinned model archive is currently distributed with an Apache-2.0 license copy at `third_party/QWEN-LICENSE.txt`. Keep the license and attribution with the archive; verify the exact converted files and notices again before changing the snapshot or packaging. |
| Tier 0 text: [Blog Authorship Corpus mirror at `8d658f1`](https://huggingface.co/datasets/tasksource/blog_authorship_corpus/tree/8d658f137b1844d28b533f67888a6d244f6cc28a); [original corpus page](https://u.cs.biu.ac.il/~koppel/BlogCorpus.htm) | The Hugging Face mirror labels the dataset Apache-2.0. The original corpus page says it may be used for non-commercial research. The mirror contains the underlying historical blog posts; its metadata does not resolve the original authors' rights. | Research/evaluation only. Do not redistribute text or cached text, put examples in the app, or train a product model on it. Treat the original non-commercial term as controlling for this project unless rights are clarified. Confirm that the specific evaluation use fits those terms before any commercial use. |
| External baseline: [TinyStyler at `2a879107`](https://huggingface.co/tinystyler/tinystyler/tree/2a879107b2ec342e57170b82cdc344d5179fa32b) | Its model card declares MIT. | Local, short-text research baseline only. Do not bundle it in the app at this stage; separately verify the checkpoint's provenance, included code, and all model dependencies before redistributing or using it commercially. |
| TinyStyler generator dependency: [Google T5 v1.1 Large at `a98b0fc`](https://huggingface.co/google/t5-v1_1-large/tree/a98b0fcd0b8137ded40cdf0c0cf0ee884e7c9726) | Model card declares Apache-2.0. | Research baseline dependency only. Preserve its notices if redistributed; currently not included in the app. |
| TinyStyler embedding dependency: [AnnaWegmann Style-Embedding at `d7d0f5c`](https://huggingface.co/AnnaWegmann/Style-Embedding/tree/d7d0f5ca829316a8f5695e49dfce80b86db5e76c) | No license declaration was visible on the pinned public model card/repository page at inspection. | Rights are unresolved. Keep local/research-only, do not bundle, redistribute, or make it a product dependency until the model and its training-data rights are clarified. |
| Final research evaluator: [AIDA-UPM STAR at `e2a08d0`](https://huggingface.co/AIDA-UPM/star/tree/e2a08d0b3cf2dc78548e131045faec351ac46b33) | No license declaration was visible on the public model card at inspection. | Evaluation-only and local. Do not redistribute or make it a product dependency until rights are clarified. Its current use does not make any output VERIFIED. |
| STAR tokenizer: [FacebookAI RoBERTa-large at `722cf37`](https://huggingface.co/FacebookAI/roberta-large/tree/722cf37b1afa9454edce342e7895e588b6ff1d59) | Model card declares MIT. | Evaluation dependency. Preserve notices if redistributed; this does not resolve STAR's separate license status. |
| Candidate reranker: [StyleDistance at `b7df5f0`](https://huggingface.co/StyleDistance/styledistance/tree/b7df5f0b0480773c097ba3121d83ca32b71015ca) | Model card declares MIT. | Research reranking only; not the final evaluator and not currently bundled with the app. Preserve notices if redistributed. |
| Independent meaning-review candidate: [Cross-Encoder NLI DeBERTa-v3-base at `6c749ce`](https://huggingface.co/cross-encoder/nli-deberta-v3-base/tree/6c749ce3425cd33b46d187e45b92bbf96ee12ec7) | Model card declares Apache-2.0 and documents SNLI/MultiNLI training. | Downloaded to the local cache for uncalibrated review signals. Not bundled in the app archive. It is distinct from Qwen generation, but it cannot yield VERIFIED until the human-audited red-team gate passes. Revisit dataset provenance and license notices before redistribution. |

The paper-and-version inventory for these experiments lives in [Tier 0 config](../configs/tier0.json) and [M0 plan](M0_PLAN.md). The dataset mirror's license label and the original corpus page are inconsistent; a mirror label alone is not treated as proof that each underlying text is available under that license. Aggregate, author-anonymized metrics may be considered for publication after a separate privacy and provenance review. Raw texts, generated text, prompt caches, and per-author records remain local and ignored by Git.

## Repository and dependency status

- `app/Cargo.toml` declares MIT for the Rust app package, but the repository has no top-level `LICENSE` file. The Python research harness has no repository-wide license declaration either. Do not infer that the whole repository is MIT from the app manifest.
- Python packages are version-pinned in `requirements-lock.txt`; Rust dependencies are pinned in `app/Cargo.lock`. A complete third-party notice inventory, license compatibility review, vulnerability review, and SBOM have not been generated.
- The public release currently includes the app shell and the pinned Qwen archive. It does not include the Tier 0 corpus, TinyStyler, T5, Style-Embedding, STAR, or StyleDistance checkpoints. Recheck actual release assets against this table for every release.

## Decisions to make before release or commercialization

These are deliberately not decided by this document.

1. **Repository license.** Choose a license for first-party source (for example MIT, Apache-2.0, or proprietary/source-available), then add a top-level license and make the package metadata, release notices, and repository scope consistent. Recommendation: make this decision only after the dependency and model rights inventory is complete.
2. **Voicebench name.** Keep the name provisional. Complete trademark/name clearance before commercialization or a major public launch.
3. **Hosted services.** The current app performs local inference. If remote inference is ever introduced, decide its scope and provider terms; the product recommendation is explicit per-use opt-in, off by default, and clear disclosure before any text leaves the Mac.
4. **Research-data rights.** Resolve the Blog Authorship Corpus mirror/original-terms conflict and confirm the permitted scope of the already-run evaluation. If unresolved, continue treating it as non-commercial research-only and do not distribute text or derived per-author records.
5. **Bundled evaluation models.** Keep TinyStyler's Style-Embedding dependency and STAR out of product bundles until their rights are clarified. Decide separately whether permissively declared evaluation models such as StyleDistance and T5 belong in a future installer.
6. **Third-party notices.** Generate an SBOM and complete code, model, tokenizer, and dataset notice/compatibility checks for the exact release artifact before signing or notarization.

None of these decisions blocks local engineering work. Phase G release readiness remains incomplete until the applicable decisions and audits are closed.

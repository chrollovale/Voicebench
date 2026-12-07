# Voicebench architecture

## Current product path

The macOS prototype has a Rust/egui shell and a Python worker. The shell starts the worker as a child process and exchanges one JSON object per line over stdin/stdout. Protocol `1.0.0` is defined under `schemas/`; `scripts/generate_contract_types.py` generates the Python and Rust structural types. The Cargo build runs the generator in check mode so stale generated types fail the build.

```mermaid
flowchart LR
  UI[macOS Rust egui app] -->|JSON Lines v1.0.0| Worker[Python local worker]
  Schemas[JSON Schemas] --> Generator[Contract type generator]
  Generator --> PyTypes[Python TypedDicts]
  Generator --> RustTypes[Rust Serde types]
  Worker --> Dossier[Transient evidence-linked Dossier]
  Worker --> Retrieval[Transient topic-blind role retrieval]
  Worker --> Ledger[Transient heuristic source ledger]
  Dossier --> Rewrite[Local Qwen rewrite]
  Retrieval --> Rewrite
  Ledger --> Rewrite
  Rewrite --> Review[Same-model second pass]
  Review --> NLI[Independent local DeBERTa NLI]
  NLI --> Guard[Deterministic and protected-span checks]
  Guard --> Result[FLAGGED or UNVERIFIED]
  Worker --> Support[Application Support metadata]
  UI --> Clipboard[macOS clipboard / save panel]
  Research[Separate Python research harness] --> Datasets[Ignored local datasets and caches]
```

The request payload contains the consent scope and attestation, intensity, samples, and source. The worker JSON-serializes samples and source as data, applies size bounds, builds a transient style Dossier, role retrieval index, and sentence-candidate content ledger, splits the source into model-sized chunks, generates each chunk, runs a same-model review and an independent local DeBERTa NLI signal, and checks protected spans plus deterministic meaning heuristics. Role retrieval matches coarse rhetorical moves and ranks excerpts with fixed surface-style vectors that do not use topic words; it diversifies across duplicate-aware source clusters and adds content-free retrieval IDs to the trace. This heuristic is not human-calibrated and is not a learned semantic embedding. The ledger normalizes common unambiguous date representations for literal comparison and leaves ambiguous slash dates as written. The Dossier, retrieval index, and ledger are heuristic and are not persisted. The NLI model is distinct from generation, but its entailment/alignment cutoffs are not calibrated on human-reviewed Voicebench rewrites. Clean output remains `UNVERIFIED`; findings yield `FLAGGED`. The native shell also rejects `VERIFIED` unless the report includes a passing independent verifier, a passing red-team suite, only passing checks, and no critical issue. The red-team/calibration gate has not passed, so this build cannot return `VERIFIED`.

## Contracts and storage

`schemas/` is the contract source of truth for Dossier, Ledger, Candidate, VerificationReport, RewriteRequest, RewriteResult, EditEvent, and RunTrace. Generated Python/Rust types describe structure; semantic bounds, cross-field rules, and the VERIFIED gate are enforced in worker/native code. Schema and API versions are currently `1.0.0`. Because the native types reject unknown fields, any contract shape change must be coordinated across the app and worker and accompanied by a versioning decision.

The app stores only consent-attestation metadata and content-free run traces in `~/Library/Application Support/Voicebench/`. Traces include counts, content-free retrieval IDs, model/configuration versions, status, and latency; they do not include samples, source, output, or text excerpts. The trace-store v1 migration preserves a pre-existing trace file as a backup and can be rolled back without modifying consent records. Filesystem permissions are best-effort, not encryption.

## Research boundary

The Python research harness is separate from the app worker. It owns the pinned public evaluation data, cached generations, frozen author splits, style evaluation, and Tier 0 reports. Its local `data/`, `runs/`, and model caches are ignored. Public authors are evaluation-only and are not product voice profiles. Research scores do not become a user-facing quality claim without the human audit and locked protocol described in `docs/M0_PLAN.md`.

The app consumes its transient Dossier, surface-vector role-retrieval, and Ledger implementations, but these remain heuristic surface features and sentence candidates rather than semantic proposition extraction. Role retrieval is now connected to product prompts, but human relevance calibration, phrase-bleed checks, and comparison with learned local embeddings remain open. Robust proposition-level alignment/coverage, profile learning, multi-candidate selection, and long-document global ledger/coherence are not built. The separate research harness has candidate scoring and held-out evaluation, but its results do not flow into product generation or selection.

## Local API errors

The worker returns stable error codes (`INVALID_REQUEST`, `UNSUPPORTED_API_VERSION`, `LIMIT_EXCEEDED`, `MODEL_UNAVAILABLE`, `GENERATION_FAILED`, `INTERNAL_ERROR`) with plain-language UI messages. Raw exception details are not shown in the app. The worker emits model-unavailable before accepting requests if its local model cannot load.

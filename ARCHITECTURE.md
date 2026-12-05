# Voicebench architecture

## Current product path

The macOS prototype has a Rust/egui shell and a Python worker. The shell starts the worker as a child process and exchanges one JSON object per line over stdin/stdout. Protocol `1.0.0` is defined under `schemas/`; `scripts/generate_contract_types.py` generates the Python and Rust structural types. The Cargo build runs the generator in check mode so stale generated types fail the build.

```mermaid
flowchart LR
  UI[macOS Rust egui app] -->|JSON Lines v1.0.0| Worker[Python local worker]
  Schemas[JSON Schemas] --> Generator[Contract type generator]
  Generator --> PyTypes[Python TypedDicts]
  Generator --> RustTypes[Rust Serde types]
  Worker --> Rewrite[Local Qwen rewrite]
  Rewrite --> Review[Same-model second pass]
  Review --> Guard[Deterministic literal checks]
  Guard --> Result[FLAGGED or UNVERIFIED]
  Worker --> Support[Application Support metadata]
  UI --> Clipboard[macOS clipboard / save panel]
  Research[Separate Python research harness] --> Datasets[Ignored local datasets and caches]
```

The request payload contains the consent scope and attestation, intensity, samples, and source. The worker JSON-serializes samples and source as data, applies size bounds, splits source paragraphs into model-sized chunks, generates each chunk, runs a same-model review, and applies deterministic checks for URLs, digit-form numbers, number/unit pairs, quoted spans, code, negation, modality, and quantifiers. A passing self-review is not independent evidence. The worker therefore emits only `FLAGGED` or `UNVERIFIED`; the native shell also rejects `VERIFIED` unless the report includes a passing independent verifier, a passing red-team suite, only passing checks, and no critical issue.

## Contracts and storage

`schemas/` is the contract source of truth for Dossier, Ledger, Candidate, VerificationReport, RewriteRequest, RewriteResult, EditEvent, and RunTrace. Generated Python/Rust types describe structure; semantic bounds, cross-field rules, and the VERIFIED gate are enforced in worker/native code. Schema and API versions are currently `1.0.0`. Because the native types reject unknown fields, any contract shape change must be coordinated across the app and worker and accompanied by a versioning decision.

The app stores only consent-attestation metadata and content-free run traces in `~/Library/Application Support/Voicebench/`. Traces include counts, IDs, model/configuration versions, status, and latency; they do not include samples, source, output, or text excerpts. The trace-store v1 migration preserves a pre-existing trace file as a backup and can be rolled back without modifying consent records. Filesystem permissions are best-effort, not encryption.

## Research boundary

The Python research harness is separate from the app worker. It owns the pinned public evaluation data, cached generations, frozen author splits, style evaluation, and Tier 0 reports. Its local `data/`, `runs/`, and model caches are ignored. Public authors are evaluation-only and are not product voice profiles. Research scores do not become a user-facing quality claim without the human audit and locked protocol described in `docs/M0_PLAN.md`.

The Dossier and Ledger schemas currently define future interfaces; the app does not extract or consume them. There is no product retrieval index, independent NLI verifier, sentence alignment, targeted repair, profile learning, multi-candidate selection, or long-document global ledger yet.

## Local API errors

The worker returns stable error codes (`INVALID_REQUEST`, `UNSUPPORTED_API_VERSION`, `LIMIT_EXCEEDED`, `MODEL_UNAVAILABLE`, `GENERATION_FAILED`, `INTERNAL_ERROR`) with plain-language UI messages. Raw exception details are not shown in the app. The worker emits model-unavailable before accepting requests if its local model cannot load.

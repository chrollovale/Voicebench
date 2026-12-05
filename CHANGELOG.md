# Changelog

## Unreleased — 2026-12-05

- Added versioned JSON Schemas for the local API, Dossier, content ledger, candidates, verification reports, edit events, run traces, and rewrite results; generated Rust and Python structural types from them.
- Added API version negotiation, typed error codes, bounded IPC/input, JSON data encoding for prompts, run IDs, and content-free reproducibility traces with a reversible trace-store migration. Failure traces retain partial call/token counts and the actual seed when available.
- Added conservative literal meaning checks and made results FLAGGED or UNVERIFIED. The native app will accept VERIFIED only with independent-verifier and passing red-team evidence, which this build does not provide.
- Hid context, edit-learning, and Minimal-Edit controls that were not connected to engine behavior.
- Added synthetic mutation diagnostics, regression tests, and architecture/security/privacy/evaluation documentation.
- Added a pinned model/dataset rights matrix and prepared release decisions without selecting a repository license, product name strategy, or hosted-service scope.
- Added an independent local DeBERTa NLI verifier with bidirectional sentence-pair checks, provisional alert thresholds, explicit unavailable handling, privacy-safe model-version tracing, and honest uncalibrated UI disclosure.
- Added a minimum lexical-alignment floor so low-overlap sentence pairs cannot be treated as contradictions; unmatched sentences still receive cautious omission/addition review signals.
- Added an in-memory, evidence-linked content ledger with heuristic sentence candidates and literal checks for protected dates, numbers, units, URLs, quotes, code, and Markdown markers. It is explicitly not atomic semantic proposition extraction.
- Validation: 8 Rust tests and 45 Python tests pass; the latest post-ledger pinned-model smoke completed one chunk with three model calls (rewrite, same-model review, one NLI batch) in 3.13 seconds and returned UNVERIFIED. Its NLI batch took 674 ms. The synthetic NLI probe flags 12/12 mutation cases and 0/7 faithful examples, but its calibrated gate remains false.

This entry is an engineering change record, not a release announcement. The app remains an experimental workspace-relative build.

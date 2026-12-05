# Changelog

## Unreleased — 2026-12-05

- Added versioned JSON Schemas for the local API, Dossier, content ledger, candidates, verification reports, edit events, run traces, and rewrite results; generated Rust and Python structural types from them.
- Added API version negotiation, typed error codes, bounded IPC/input, JSON data encoding for prompts, run IDs, and content-free reproducibility traces with a reversible trace-store migration. Failure traces retain partial call/token counts and the actual seed when available.
- Added conservative literal meaning checks and made results FLAGGED or UNVERIFIED. The native app will accept VERIFIED only with independent-verifier and passing red-team evidence, which this build does not provide.
- Hid context, edit-learning, and Minimal-Edit controls that were not connected to engine behavior.
- Added synthetic mutation diagnostics, regression tests, and architecture/security/privacy/evaluation documentation.
- Added a pinned model/dataset rights matrix and prepared release decisions without selecting a repository license, product name strategy, or hosted-service scope.
- Validation: 8 Rust tests and 29 Python tests pass; latest pinned-model smoke completed one chunk/two calls in 2.26 seconds and returned UNVERIFIED. The synthetic probe detects 12/12 mutation classes and flags 0/7 faithful examples, but its calibrated gate remains false.

This entry is an engineering change record, not a release announcement. The app remains an experimental workspace-relative build.

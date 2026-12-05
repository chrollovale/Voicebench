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
- Normalized safely parseable dates to ISO calendar dates in the protected-span check, including ISO and month-name forms plus unambiguous day/month or month/day numeric forms. Ambiguous slash dates are deliberately left unconverted and may still be flagged.
- Hardened voice-scope confirmation: the dialog snapshots its opening scope, and Cancel or dismissal restores that scope and clears any pending attestation. The header names the selected scope while showing whether it is confirmed.
- Expanded result review signals into scrollable evidence cards with source/rewrite references and sentence positions when the verifier provides them; the panel states that signals can miss errors or flag harmless rewrites.
- Added bounded, sentence-targeted repair: only uniquely mapped noncritical findings are eligible, at most three repair calls run per request, unlisted text is preserved byte-for-byte, and an edit is kept only if the same-model, independent NLI, and deterministic checks all pass on a complete re-check. Critical/ambiguous findings are not auto-repaired; rejected repairs roll back and stay flagged.
- Exposed bidirectional NLI sentence-candidate coverage and support ratios in meaning review details without adding model calls. Results label them as uncalibrated lexical sentence proxies, not atomic proposition precision/recall; human-audit summaries now include micro/macro rates and descriptive arm/k strata without choosing thresholds.
- Added a text-free Minimal-Edit evaluation CLI that aggregates exact unchanged-passing-sentence rates by source type from explicit per-sentence voice and meaning judgments. This is metric plumbing only; the app still sends `minimal_edit: false`, and no source-type rate has been measured.
- Added a transient evidence-linked surface-style Dossier to the `rewrite_v2` prompt, including duplicate-sample source clustering, tentative-trait handling, and k-dependent Beta quirk intervals/rate caps. This adds no model call and persists no Dossier or sample text.
- At k≤3, Dossier quirk evidence now uses sentence chunks of up to four sentences, with each chunk weighted at no more than 0.25 and each source sample capped at 0.5 effective observations; exact duplicates remain one source cluster.
- Tightened NLI alignment: zero content overlap cannot support a contradiction pair, split/merged claims are checked against combined source text before omission/addition flags, and contradiction alerts require ≥0.65 two-sided content overlap. These rules are provisional.
- Validation: 9 Rust tests and 65 Python tests pass. The latest one-request pinned-model smoke used three model calls, 20 output tokens, and 6.24 seconds total; its NLI batch took 1.097 seconds. The generated sample exactly matched the source, with no findings or repair attempt, and remained UNVERIFIED. Synthetic tests cover repair acceptance, critical-issue bypass, unresolved output, and rollback; the separate NLI probe flags 12/12 mutations and 0/7 faithful examples, but its calibrated gate remains false.

This entry is an engineering change record, not a release announcement. The app remains an experimental workspace-relative build.

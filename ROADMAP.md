# Roadmap

This roadmap records unfinished work from the approved specification. A schema or UI label is not evidence that an engine capability exists.

## P0 — before any trust or release claim

- Extend the heuristic sentence-candidate ledger into atomic proposition extraction and robust cross-sentence alignment. The independent verifier now reports directional sentence-candidate coverage from its existing pass; this is a lexical 1:1 proxy, not proposition precision/recall or semantic coverage.
- Calibrate the integrated independent local NLI verifier on human-audited development data; keep the locked test split untouched until thresholds are frozen.
- Expand the mutation suite beyond the current 12 mutations / 7 faithful examples, measure per-class recall and false flags on human-reviewed rewrites, and do not expose VERIFIED before that gate passes.
- Bounded sentence-targeted repair is now implemented in the app: at most three repair calls per request, no critical or ambiguous targets, byte-preserving span replacement, full re-check, and rollback on any failed check. Remaining: human-calibrated critical-error gate, zero-critical-error evaluation, and visible unresolved issue handling through long-document flows.
- Add migration atomicity, crash/recovery, malformed-frame and parser-fuzz tests.
- Incrementally checkpoint evaluator embeddings and expose encode progress; the locked 200-writer STAR/StyleDistance pass showed that the current whole-batch cache write makes long runs silent and expensive to resume.

## Core product

- Extend the current evidence-linked surface Dossier with semantic extraction, confidence states, contradictory-sample detection, version history, and rollback.
- Local rhetorical-role retrieval is implemented as a transient surface-style-vector ranker with cluster diversity and a synthetic topic-swap invariance test. Corrected dev metrics exclude malformed outputs; exact phrase screening is complete with no observed E/F overlaps and wide intervals. A post-hoc audit found many E/F responses retain the source's complete normalized token sequence, so rewrite strength needs investigation. Keep retrieval experimental. A balanced 15-pair blind packet is ready locally. Remaining: human review, stronger style transformation, retrieval and k-dependent quirk policy ablations, and interval coverage/sharpness.
- Separate rewrite candidate calls with measured diversity and distinct reranking/evaluation verifiers.
- Minimal-Edit now has an experimental local sentence-fit judgment and exact source-span preservation path. It fails closed to the exact source text when judgment/rewrite output is malformed, and meaning repair cannot alter sentences marked to keep. The fit judgment is uncalibrated; collect human-rated source-type results with `minimal_edit_eval.py` before making quality claims or treating it as a validated default. Map intensity levels to documented, evaluated parameters.
- Long-document overlap, global ledger, cross-section coherence, streaming, cancellation, and resume.
- Confirmed edit classification, explainable profile changes, and next-best-sample active learning.
- Provider interface, mock/replay mode, consent before any remote text transfer, keychain storage, timeout/retry policy, and cost/latency tracking.
- Leave-one-sample-out self-test and an observable Run Report/CLI/API.

## Hardening and distribution

- Encrypt sensitive local data with a Keychain-held key; add deletion and export/import flows with an honest secure-delete policy.
- Add macOS CI, dependency/license audits, coverage, SBOM, accessibility/keyboard/VoiceOver checks, Unicode/RTL/code/table tests, and a 5,000-word responsiveness budget.
- Bundle the runtime/model, build for clean offline install, add crash recovery, Developer ID signing, notarization, and signed updates.
- Complete the code-mixing pilot after M2 and keep its result separate from English-first measurements.

## Decisions to prepare

- Repository license, name clearance, hosted-service scope, and release inventory are prepared in [Release decisions and rights matrix](docs/DECISIONS_REQUIRED.md); none has been selected here.
- Resolve source-corpus terms and complete a third-party notices/SBOM review before redistribution or commercialization.

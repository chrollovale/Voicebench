# Phase A Audit — 2026-12-05

## Follow-up implementation note — 2026-12-06

The Phase A matrix below is a historical snapshot. M1 follow-up now adds a transient, topic-blind surface-style retrieval index, injects role-matched excerpts into full and Minimal-Edit prompts, and records retrieval IDs in the content-free trace. This closes the earlier “no retrieved-example selection” gap at the feature level only. It does not establish human-rated retrieval quality, a learned-embedding comparison, topic/phrase-bleed safety, or a product quality lift.

Scope: read the Phase 3 specification, decision log/amendments, UI brief/tokens, Python research modules, Rust application, schemas, prompts, packaging, and tests. Baseline execution was recorded before this audit: Rust tests 5/5, Python tests 10/10, pinned-model worker smoke passed, and the installed v0.1.3 bundle signature verified. No product behavior was changed during Phase A. The audit branch is `voicebench-audit-hardening-2026-12-04`.

## Current traceability matrix — 2026-12-05

| Spec feature | Current implementation / test / UI | Status | Remaining gap |
|---|---|---|---|
| #15 Quirk rate budget, interval coverage and sharpness | `style_dossier.py` reports Beta intervals and rate caps; Dossier tests check width is non-zero | PARTIAL | No held-out calibration, coverage/sharpness report, or ablation. |
| #26 K-dependent quirk policy | Low-k discounted chunk evidence, independent-sample clustering, rhetorical-role hints, and tests | PARTIAL | Prompt-only guidance; fixed/k-dependent/none comparison and measured enforcement are absent. |
| #17 Rhetorical-role retrieval | Heuristic role labels on Dossier trait evidence | PARTIAL | No local embedding index or retrieved-example selection. |
| #18 Topic-swap test | No profile-conditioned topic swap / bleed scorer | MISSING | Existing AI-source evaluation is not a topic-swap test. |
| #20 Unseen-reference scoring | `style_eval.py`, `tier0_data.py`, `audit_packet.py`, cached M0 results | REAL (research only) | Experimental data/results; not a shipped app quality signal. |
| #22 Edit classification | Hidden from the current result UI; no classifier | MISSING | User edits do not update the Dossier. |
| #23 Next-best-sample active learning | None | MISSING | No uncertainty-driven sample recommendations. |
| Candidate diversity / reranking | Research harness varies seeds and scores candidates; app emits one rewrite per chunk | PARTIAL | No product candidate set, retrieval accounting, or separate reranker. |
| Content ledger / protected spans | Transient `content_ledger.py` candidate ledger plus literal preservation guard; common unambiguous dates normalize to ISO; directional NLI coverage uses single sentences and bounded adjacent contexts | PARTIAL | Ratios remain uncalibrated sentence proxies, not atomic proposition precision/recall. Long-range/reordered alignment and proposition extraction remain open. Ambiguous slash dates remain unconverted. |
| Meaning verification | Same-model second pass, independent local NLI with bounded adjacent-context fallback, deterministic checks, evidence cards, and bounded sentence repair with rollback and full re-review | PARTIAL | The M0 audit and prototype retain all 8/8 critical alerts but still flag 11/23 noncritical items; same-sample development evidence only. A clean result is UNVERIFIED. |
| VERIFIED / FLAGGED / UNVERIFIED | Versioned result/report schemas; UI rejects inconsistent reports and cannot enable VERIFIED without independent plus red-team checks | REAL (status semantics) | The passing red-team gate is not implemented; VERIFIED stays unreachable. UNVERIFIED text remains available with an explicit manual-review status. |
| Mutation/red-team suite | 12 mutation classes and 7 faithful examples, deterministic and NLI probes | PARTIAL | Tiny synthetic set; no human calibration, zero-critical-error result, or frozen gate. |
| Evidence-linked Dossier | Deterministic surface features, offsets/hashes, source clusters, language/script fields; tests; included in prompt | PARTIAL | Not semantic extraction, full language detection, persistence/versioning, lock/unlock, or quality-calibrated. |
| Minimal-Edit Mode | Experimental local sentence-fit judgment with exact source-span preservation, app control, and a text-free source-type metric CLI. | PARTIAL | Fit judgment is uncalibrated; source-type unchanged-passing rates have not been measured. |
| Intensity dial | Three choices alter prompt instructions | PARTIAL | Not calibrated to style distance or a measured edit budget. |
| Long-article handling | Token-bounded chunking and progress; Tier 0 long-form stratum | PARTIAL | No overlap, global ledger, coherence checks, cancellation/resume, or bounded total-call policy. |
| Language/script/transliteration/code mixing | Language-agnostic schema stores script/transliteration/code-mixing fields | PARTIAL | Code-mixing is approved but pilot/engine behavior is not built. |
| Consent scope | Scope modal, metadata-only local attestation, fictional/own/consented guard; cancel restores opening scope and clears pending attestation | REAL (attestation only) | Attestation is not proof of ownership/permission. |
| Sample/source privacy | Content held in memory; traces and attestation records omit writing text; no telemetry | REAL (current app) | No encrypted profile persistence or crash-recovery review. |
| Local API / contracts / typed errors | Versioned JSONL, JSON Schemas, generated Rust/Python types, bounded frames, typed errors; contract tests | REAL (current boundary) | Research and app engines still use separate implementation paths. |
| Run IDs and trace | Content-free success/failure traces with seed/model/prompt/verifier/call metadata | REAL (current tracing) | No user-facing run report; timings are aggregate. |
| Learning loop / profile history | No profile updates or rollback | MISSING | No confirmed-style-edit gating or visible profile revisions. |
| CLI / Run Report | Research commands only | MISSING | No product CLI or candidate/check explanation surface. |
| Clipboard / sample add / save | Native text entry and per-sample Copy; manually verified on latest Low-K bundle | REAL | UI automation is not part of CI. |
| macOS distribution | Ad-hoc signed workspace-relative app in Applications | PARTIAL | Not a clean install; runtime/model cache remain checkout-relative; no notarization or updater. |

## Current integration map

```mermaid
flowchart LR
  UI[Rust egui macOS app] -->|versioned bounded JSONL| W[Python local_worker]
  SC[JSON Schemas] -->|generated types| UI
  SC -->|generated types| W
  W -->|pinned MLX Qwen| M[Local generation and self-review]
  W -->|pinned DeBERTa NLI| N[Independent local review]
  W -->|transient| L[Content ledger + protected-span check]
  W -->|transient| D[Surface style Dossier + k-dependent quirk policy]
  W -->|content-free traces / scope attestation| S[macOS Application Support]
  UI -->|Copy / Save| OS[macOS clipboard / chosen file]
  R[Separate Python research harness] --> E[Public evaluation datasets + pinned evaluators]
  R --> C[Ignored cached generations / metrics]
```

The contracts are generated from checked-in schemas and the worker serializes sample/source text as JSON data. The Dossier and ledger are rebuilt in memory for each run and are not written into traces. The research harness remains a separate evaluation pipeline; its style scores do not flow into product decisions or UI status. The main remaining architecture gap is that research retrieval/candidate/evaluation components are not callable product services.

## Current defect register

| Severity | Defect and evidence |
|---|---|
| Major | Meaning safety remains uncalibrated. The returned M0 audit provides proposition labels, and the NLI score curve and adjacent-context prototype have been compared on that same development sample. The sentence-only baseline flagged all 8 critical items and 14/23 noncritical items; adjacent context retained all 8 critical alerts and reduced noncritical alerts to 11/23. These are same-sample diagnostics. The audited outputs contain critical errors, so the zero-critical-error gate has not passed. Clean output remains UNVERIFIED. |
| Major | Long rewrites lack shared cross-section state. Each token-bounded section is rewritten/reviewed separately without overlap, global ledger, coherence repair, cancellation, or resume; call/latency budgets can grow with section count. |
| Major | Voice transfer is heuristic. Dossier traits are surface patterns and prompt guidance; role-matched example retrieval, topic-bleed checks, distinct product candidates, and calibrated voice evaluation are not present. |
| Major | Profile lifecycle is session-only. Samples and derived Dossier are not persisted; no profile version history, confirmed-edit learning, rollback, or leave-one-out self-test exists. |
| Major | Distribution is still a developer preview. The app is ad-hoc signed and depends on a project checkout, `.venv`, and local model cache; fresh-Mac offline install, notarization, updater, and recovery are absent. |
| Major | Quality controls are not automated in CI. There is no macOS CI gate, parser/property fuzzing, dependency/license automation, SBOM, or UI state automation. |
| Major | Prompt injection has boundary hardening but not outcome evidence. Samples and source are JSON-encoded and labeled as untrusted data, but adversarial end-to-end cases have not established that the model consistently ignores embedded instructions. |
| Minor | NLI alignment remains lexical and the 0.12 / 0.65 cutoffs are provisional; low-overlap relation reversals may be missed, and lexical splits can still produce noisy review alerts. |

An unavailable meaning verifier returns a successful rewrite payload with an explicit UNVERIFIED report. This is intentional three-state behavior: the UI labels it for manual review and never presents it as a passed verification. It is not the former green-pass defect. The output remains copyable by design, so users must heed the visible warning.

## Current risk register

| Area | Evidence | Remaining risk |
|---|---|---|
| Security | Pinned model snapshots, `trust_remote_code=False`, bounded frame/input sizes, JSON data encoding, typed worker errors | No fuzzing, adversarial end-to-end prompt-injection assessment, or automated dependency audit. |
| Privacy | Local inference; no sample/source/output in traces; attestation records only scope/count; no telemetry | No encrypted persistent profiles or crash-report scrub audit; ad-hoc bundle relies on checkout isolation. |
| Meaning | Independent local NLI, bounded adjacent-context fallback, deterministic checks, and sentence-targeted repair with strict rollback are wired and visible | Still uncalibrated; residual false alerts, no atomic proposition extraction, and no zero-critical-error pass. |
| Licensing | Model/dataset rights matrix prepared; public corpus and evaluator limits documented | Some research model/corpus rights remain unresolved; no complete SBOM/third-party notice package. |
| Performance | Current one-request smoke: 3 model calls, 20 output tokens, 6.24 seconds total, NLI 1,097 ms | One synthetic request is not a distribution; long-document total latency and memory are not profiled. |
| UX honesty | Scope attestation disclosure, clipboard tested, explicit UNVERIFIED state, Minimal-Edit control labeled experimental | Result can still be copied when UNVERIFIED; no automated accessibility or all-state UI test. |

## Current missing foundations and next priorities

Next in order: review the remaining human/verifier disagreements and set proposition acceptance gates from the development labels; re-run zero-critical-error and larger red-team checks after verifier/generation changes; calibrate the Minimal-Edit fit judge on sentence-level voice ratings and source-type slices; add long-range and atomic proposition alignment beyond the bounded context fallback; then add cross-section long-document state, product retrieval/candidate diversity and unseen-reference scoring, profile history/edit learning, a clean installer, privacy/security hardening, CI, license/SBOM, and notarization. Freeze the protocol before opening test authors. Research corpus runs and same-sample diagnostics do not establish user voice fidelity or long-form quality.

## Current validation and package

- Latest verification after the adjacent-context change: `cargo test --manifest-path app/Cargo.toml` passed 9 tests; `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests` passed 89 tests; `cargo fmt --manifest-path app/Cargo.toml --check`, Python compile, and `git diff --check` passed. The earlier pinned-model Minimal-Edit smoke remains execution evidence only, not voice-fit or meaning calibration.
- `cargo fmt --check`, generated contract `--check`, Python compilation, schema parsing, and `git diff --check`: passed.
- Latest pinned-model worker smoke with repair and sentence coverage loaded: 1 chunk, 3 model calls (rewrite, same-model review, one NLI batch), 2 verification calls, 20 output tokens, 6.44 seconds; NLI 769 ms. Its uncalibrated sentence proxy was 2/2 source candidates and 2/2 rewrite candidates. Output matched the synthetic input, no findings, no repair attempt, UNVERIFIED; trace held no writing text.
- Latest synthetic NLI diagnostic: 12/12 mutation classes flagged, 0/7 faithful examples flagged, 1.23 seconds after model load; gate remains NOT CALIBRATED.
- Latest `/Applications/Voicebench Preview 2026-12-05 Dates.app` launched with the on-device model ready. Its fictional-voice scope and “not verified proof” disclosure were visible. A 10-word synthetic sample was added, copied with the app’s Copy action, and pasted with Command-V into a second sample editor; the text matched exactly. The test sample was removed, leaving zero samples, and no rewrite ran. The distinct bundle signature and `Info.plist` validation passed.
- Latest `/Applications/Voicebench Preview 2026-12-05 Consent Fixed.app` has a distinct bundle ID and valid signature. In the live dialog, selecting Fictional, checking its attestation, and pressing Cancel returned to Own voice · not confirmed; the app remained at zero samples with no rewrite.
- Latest `/Applications/Voicebench Preview 2026-12-05 Meaning Review.app` uses bundle ID `local.voicebench.preview.meaningreview` and passes ad-hoc signature verification. A built-in fictional sample copied to the system clipboard and pasted with Command-V into the add-sample editor (36 words); Add sample accepted it, then the duplicate was removed. A 23-word synthetic draft completed as one local section and remained UNVERIFIED with no findings; the session was reset to zero samples afterward.
- Latest `/Applications/Voicebench Preview 2026-12-05 Minimal Edit.app` uses bundle ID `local.voicebench.preview.minimaledit`, passes ad-hoc signature verification, and launches with the pinned local model ready. The draft screen shows **Keep edits minimal** checked by default with an experimental, uncalibrated disclosure; it was left at zero samples with no user draft entered.
- Targeted-repair synthetic tests confirm exact preservation of unlisted text, refusal of ambiguous/critical targets, strict single-sentence response parsing, unresolved output preservation, acceptance only after all three check families pass again, and rollback to the original rewrite when re-check still flags it.

## Initial Phase A baseline (historical; pre-Phase B)

The baseline audit and original defect table were captured before Phase B. The subsequent implementation and the current traceability table above supersede those early findings. Baseline test counts were Rust 5 / Python 10; later implementation checkpoints and latest validation are listed below.

## Phase B implementation status — 2026-12-05 (historical checkpoint)

This table records the state at the Phase B checkpoint, before later Phase C work. The current traceability matrix above supersedes its status labels where newer implementations exist.

| Phase A finding | Phase B outcome | Current state |
|---|---|---|
| Status was not part of the response contract; unavailable self-review could look clean | Added status/report schemas, worker FLAGGED/UNVERIFIED mapping, UI status, stale-on-edit behavior, and native downgrade gate. VERIFIED requires independent verifier and red-team check IDs, passing statuses, and no critical issue. | Fixed for current app protocol; independent verifier itself remains missing. |
| Request/result fields were handwritten on both sides | Added versioned schemas, generated Python TypedDict and Rust Serde contracts, and Cargo drift check. Unknown request/result fields fail closed. | Fixed for current request/result types; semantic schema rules are enforced partly in code, not generated structural types. |
| No stable error taxonomy | Added typed error codes and plain-language UI messages; raw exceptions are not forwarded to the app. | Fixed for current worker boundary. |
| Large frames/profile/source were unbounded | Added IPC frame, profile/sample/source character and source-token limits; native UI shows/enforces profile and draft limits. | Fixed for current local worker limits. |
| Prompt delimiters could be injected by writing text | Source and samples are encoded as JSON string data and explicitly treated as untrusted content; regression test checks exact round-trip. | Boundary hardening added; model-level prompt-injection resistance is still unmeasured. |
| No app run ID or content-free reproducibility trace | Added per-run IDs, pinned model/config/seed, prompt/verifier versions, separate rewrite/review counts and token counts, status, and latency; failure traces retain partial run counters. | Fixed for current success/failure trace paths; no user-facing run report yet. |
| Nested report schema and worker issue fields could drift | RewriteResult references the standalone VerificationReport schema; generated Rust/Python share that type, issue `section` and severity fields match, and run IDs are correlated in the native shell. | Fixed for the current response shape. |
| Context, session edit labels, and Minimal-Edit appeared to be capabilities | Removed/hid these controls; the app keeps intensity because it changes live prompt wording. | Fixed in UI. Intensity is not a calibrated style-strength contract. |
| Trace storage migration had no upgrade/rollback evidence and could mix old/new records | Added atomic backup plus fresh v1 trace file, idempotent rerun check, and rollback test using a preserved pre-existing trace and consent file. | Fixed for tested local-file scenario; no crash-injection or encrypted storage. |
| Deterministic meaning review had no mutation diagnostics | Expanded the guard with entity, simple causal, and zero-overlap sentence checks. Synthetic v2 probe detects 12/12 mutation classes and flags 0/7 faithful examples. | Numeric targets hold only on a tiny synthetic set; calibrated gate remains false and no VERIFIED claim is allowed. |

At the Phase B checkpoint, open major work included independent calibrated NLI, proposition ledger and coverage, entity/date/causal checks, sentence alignment, repair, long-document global coherence/cancel/resume, actual Minimal-Edit enforcement, multi-candidate retrieval/reranking, Dossier extraction/versioning, learning loop, offline distributable install, signing/notarization/updater, CI, encryption, and a clean-Mac end-to-end release run. Later sections record progress on some of those items; the current traceability table above is authoritative.

### Validation at the Phase B checkpoint

- `cargo test --manifest-path app/Cargo.toml`: 8 passed, 0 failed.
- At that checkpoint, `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v`: 29 passed, 0 failed. The current suite has 38 tests; see the Phase C follow-up below.
- Generated contract check and `cargo fmt --check`: passed after formatting.
- At that checkpoint, the pinned-model smoke used 1 rewrite and 1 same-model review call in 2.26 seconds and returned UNVERIFIED. The current post-NLI smoke has three calls; see the Phase C follow-up below.
- Synthetic meaning-guard v2 probe: 12/12 mutation classes detected; 0/7 faithful paraphrases flagged; synthetic numeric targets met, but gate remains NOT CALIBRATED.
- Locked Tier 0 test set, threshold values, source corpus, and evaluator checkpoints were not changed or opened by this Phase B work.

## Phase C progress — independent meaning-review signal

- Added a separate local `cross-encoder/nli-deberta-v3-base` model pinned to revision `6c749ce3425cd33b46d187e45b92bbf96ee12ec7`. It is loaded as an optional verifier, distinct from Qwen generation, with bounded local sentence-pair retrieval and entailment scoring in both directions.
- The UI now discloses independent NLI availability. Run traces include its pinned model version and count its inference batches; traces still contain no user text or evidence excerpts. If the NLI checkpoint cannot be loaded, rewriting falls back to the same-model/literal review and remains UNVERIFIED.
- The standalone synthetic NLI probe reports 12/12 mutation classes flagged and 0/7 faithful examples flagged (2.26 seconds to score after model loading on the latest run). This is not a human-calibrated gate; the independent check can flag review signals but cannot produce VERIFIED.
- Remaining P0 verifier work after the repair slice: review residual same-sample disagreements, set proposition precision/recall acceptance gates, freeze retrieval/contradiction thresholds, run a larger red-team set with ≥0.95 critical-class recall and ≤0.05 false flags, obtain a zero-critical-error evaluation, and extend bounded adjacent contexts into robust long-range proposition alignment. Do not open the locked test set before the dated threshold and protocol freeze.

### 2026-12-05 follow-up — alignment false-positive regression

- A full pinned-model worker smoke found two high-confidence NLI contradiction alerts between unrelated sentences even though the rewrite exactly matched the source. The candidate retriever had sent low-overlap pairs to contradiction scoring.
- Added a provisional 0.12 lexical-alignment floor: unrelated pairs are excluded from contradiction scoring, while low-overlap source/output sentences receive cautious possible omission/addition review signals. Added a regression test for the exact multi-sentence copy and verified it against the real checkpoint.
- Current validation: 8 Rust tests and 38 Python tests pass; format, contract generation, schema JSON, and diff checks pass. The latest worker smoke used three calls (rewrite, same-model review, one independent NLI batch), took 2.75 seconds, and returned UNVERIFIED; its 165 ms NLI batch completed without flags. Trace counters matched the response and no source or output text appeared in the trace.
- The 19-case synthetic NLI probe still flags 12/12 injected mutations and 0/7 faithful rewrites (2.26 seconds for scoring after model load). This remains uncalibrated. Do not treat the alignment floor as a validated operating threshold or open the locked test set.

## Phase C progress — evidence-linked content ledger

- Added `content_ledger_v1` to the local worker. It creates one heuristic candidate for each detected source sentence with offsets, hashes, and surface labels; it also checks literal retention of dates, numbers, units, URLs, quotes, code, and Markdown markers. The ledger is transient and is not written to traces.
- This is a conservative literal-preservation layer, not atomic proposition extraction or semantic coverage. Sentence boundaries and linguistic labels are heuristic; capitalized entity candidates are not hard preservation requirements. A missing literal receives a source sentence pointer; the rewrite-side pointer is currently unavailable.
- Current validation: 8 Rust tests and 45 Python tests pass. Generated contract checks, formatting, compilation, schema parsing, and diff checks pass. The latest one-request pinned-model smoke used 3 model calls (rewrite, same-model review, one NLI batch), 2 verification calls, 20 output tokens, 3.13 seconds total, and 674 ms for NLI; it returned UNVERIFIED with no findings. This is one synthetic request, not a quality or latency distribution.
- The synthetic NLI probe remains 12/12 mutations flagged and 0/7 faithful examples flagged on its tiny set. The model and thresholds are uncalibrated; VERIFIED remains unreachable and the locked test set remains unopened.

## Phase C progress — local style Dossier

- Added `style_dossier_v1`, built once in memory from the supplied samples. It computes sentence/paragraph length and punctuation distributions; evidence-linked surface traits; script metadata; and Beta(1,1) quirk intervals/rate caps. Exact duplicate sample text shares a source cluster so it cannot inflate recurrence.
- The rewrite prompt is now versioned as `rewrite_v2.txt` and receives raw samples plus the Dossier as separate JSON fields. At k≤3, observed traits are tentative; sentence chunks contribute discounted pseudo-evidence (≤0.25 each, capped at 0.5 per independent sample), and the application cap is at most half the lower of posterior mean and weighted observed rate. At k≥4, a quirk seen in only one source cluster gets a zero cap; all application caps are prompt guidance, not hard enforcement.
- This is deterministic surface analysis, not LLM trait extraction, a complete language detector, profile persistence, or rhetorical-role retrieval. Confidence equals an observed recurrence fraction and is not a calibrated probability. Dossier data and writing samples remain in memory and are not stored in the content-free trace.
- The k=4, one-off quirk cap and duplicate-cluster handling have unit tests.

### NLI follow-up — split/merged sentence alignment

- A real smoke after Dossier prompting regrouped two supported claims across sentence boundaries. The NLI model then compared partial, unrelated sentence pairs and raised four false review signals.
- Added zero-score retrieval for pairs with no shared content words, cross-output content coverage to avoid omission/addition alerts when a claim is split or merged across adjacent sentences, and a separate 0.65 two-sided content-overlap floor before contradiction alerts. All new cutoffs remain provisional; a contrast/role reversal with low lexical overlap can now be missed and should remain a human review risk.
- The latest synthetic 19-case NLI probe flags 12/12 mutations and 0/7 faithful examples; it took 1.23 seconds after model load. Latest full validation passes: 8 Rust tests, 56 Python tests, contract generation, formatting, compilation, and diff checks.
- The latest one-request pinned-model smoke used 3 model calls (rewrite, same-model review, one NLI batch), 2 verification calls, and 20 output tokens; total 5.86 seconds, NLI batch 841 ms. The generated text matched the synthetic source exactly, no findings were raised, and the result stayed UNVERIFIED. This is one request, not calibration or a latency distribution.

### Meaning-ledger follow-up — conservative date normalization

- Bumped the heuristic ledger implementation to `content_ledger_v2` without changing the JSON schema. ISO and month-name dates, plus unambiguous slash dates with four-digit years, normalize to ISO calendar values. Ambiguous slash dates such as `03/04/2026` are not assigned a locale and remain eligible for a review alert.
- Added regression coverage for equivalent date formatting and for refusing to guess ambiguous numeric dates. The complete suite passes: 58 Python tests and 8 Rust tests; generated contracts, formatting, compilation, and diff checks pass.
- The current pinned-model smoke completed in 6.31 seconds, with an NLI batch of 752 ms. The new `/Applications/Voicebench Preview 2026-12-05 Dates.app` launches with the on-device model ready and a valid ad-hoc signature. This smoke remains a single synthetic request and does not calibrate meaning safety.

### 2026-12-05 follow-up — source-derived meaning contract

- Bumped the full rewrite prompt to `rewrite_v3`, the Minimal-Edit rewrite prompt to `minimal_edit_rewrite_v2`, the deterministic guard to v3, and the heuristic content-ledger implementation to v3. Added a strict JSON Schema for a transient meaning contract containing source sentence candidates, protected literal evidence pointers, and tentative entity candidates. Both rewrite paths receive the contract; no model call or trace content was added.
- Added generation instructions covering sentence-level facts, polarity, tense/time, future prediction versus fact, conditions, counterfactuality, modality, qualifications, actors, attribution, identity/spelling, and completeness. Added deterministic signals for conditional/counterfactual changes, permanent/temporary scope changes, close-context sentence-initial name substitutions, and incomplete endings.
- On the supplied 32-item M0 development labels, the current deterministic guard raised alerts on all 8/8 critical items and 16/23 items labeled no critical error, compared with 15/23 for the previous deterministic guard snapshot. The additional name signal caught close-context substitutions but added one noncritical item alert overall. This is a same-sample development diagnostic, not calibration.
- The synthetic suite now contains 20 mutations and 9 faithful rewrites; it flags 20/20 and 0/9 respectively. It remains small, hand-authored and uncalibrated. No thresholds changed, no VERIFIED gate opened, and the locked test split remains untouched.
- Validation after this change: 91 Python tests and 9 Rust tests pass; generated-contract drift, Python compilation, Rust formatting, and `git diff --check` pass. A pinned-model worker smoke passed with one chunk, three model calls, two review calls, 20 output tokens, and 7.10 seconds; the rewrite matched the synthetic source, no findings were raised, trace counters matched, and the content-free trace did not contain writing text. Result status remains UNVERIFIED. This one short smoke does not establish quality or long-document latency.

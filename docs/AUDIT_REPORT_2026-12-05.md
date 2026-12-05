# Phase A Audit — 2026-12-05

Scope: read the Phase 3 specification, decision log/amendments, UI brief/tokens, Python research modules, Rust application, schemas, prompts, packaging, and tests. Baseline execution was recorded before this audit: Rust tests 5/5, Python tests 10/10, pinned-model worker smoke passed, and the installed v0.1.3 bundle signature verified. No product behavior was changed during Phase A. The audit branch is `voicebench-audit-hardening-2026-12-04`.

## 1. Traceability matrix

| Spec feature | Implementation / test / UI slot | Status | Finding |
|---|---|---|---|
| #15 Quirk rate budget, coverage and sharpness | Dossier schema has rate fields; no estimator or evaluation slice | MISSING | No rate intervals, coverage, sharpness, or calibration. |
| #26 K-dependent quirk policy | Schema enumerates policy IDs; no engine or ablation | MISSING | Fixed/k-dependent/none policy is not run. |
| #17 Rhetorical-role retrieval | `content_ledger_v1.txt` / rewrite prompt mention retrieval; neither is called by app | MISSING | No role labels, local embedding index, or retrieval. |
| #18 Topic-swap test | `tier0_aux_runner.py` has unrelated AI-source topic prompts; no profile/topic swap or leakage score | MISSING | Existing AI-source slice is not a topic-swap test. |
| #20 Unseen-reference scoring | `style_eval.py`, `tier0_data.py`, `audit_packet.py`; tests are not automated for the frozen split | REAL (research only) | Held-out references and writer-clustered scoring exist in Tier 0. |
| #22 Edit classification | `EditReason` buttons in result UI; state is session-only; no engine/profile update | STUB | UI accepts a label that has no downstream effect. |
| #23 Next-best-sample learning | No implementation or UI | MISSING | No uncertainty-driven sample suggestion. |
| Candidate strategy/intensity/seed and diversity | M0 harness varies seeds; app generates one strategy per section | PARTIAL | Candidate diversity is measured for baselines, not a product candidate set. |
| Content ledger and protected spans | `content_ledger_v1.txt` exists but is not called; no Ledger schema | MISSING | No proposition extraction, alignment, or coverage/addition check. |
| Meaning verifier | `local_worker.py` second pass; same Qwen model; UI result card; parser tests | PARTIAL | It can flag issues; it is correlated with generation and has no hard output gate. |
| Three-state VERIFIED / FLAGGED / UNVERIFIED output | No response field or typed status; UI uses `passed/review/unavailable` | MISSING | `ok: true` and a green “No likely changes flagged” state do not encode verification assurance. |
| Independent NLI + deterministic checks + repair | No implementation; `targeted_repair_v1.txt` is unused | MISSING | No calibrated NLI, protected-span guard, repair, or critical-error gate. |
| Verifier mutation/red-team suite | Parser tests only | MISSING | No mutation recall or faithful-paraphrase false-flag rate. |
| Dossier evidence extraction | Schema and prompt exist; app sends raw samples | PARTIAL | No extraction, evidence resolution, profile versioning, or lock/unlock UI. |
| Minimal-Edit Mode | Prompt guidance and visible checkbox; no classifier, measured budget, or unchanged-passing fraction | STUB | Tooltip discloses this is guidance only. |
| Intensity Dial | UI values map to three prompt instructions | PARTIAL | Real prompt variation, but not measured style-distance contracts or protected-span behavior. |
| Long-article handling | `local_worker.py` chunks at 512 tokens; progress UI; Tier 0 has separate ≥800-word cohort | PARTIAL | No overlap, global ledger, cross-section coherence, partial result, cancellation, or resume. Calls can exceed the Phase 3 budget. |
| Language/script/transliteration/code mixing | Language-agnostic Dossier schema | PARTIAL | Post-M2 pilot is not present. |
| Consent scope / attestation | Scope modal; metadata-only local attestation; worker tests | REAL (attestation only) | UI correctly says this is not verified proof; no real-person presets. |
| Samples/source privacy | App keeps content in memory; attestation stores count/scope only | REAL (current app) | No sample persistence; raw worker stderr is inherited and errors are forwarded without a stable taxonomy. |
| Sample context offsets | Context selector and card labels; `profile_payload()` sends text only | STUB | Context never reaches the engine. |
| Local API, semver, typed errors | Raw JSON Lines / `serde_json::Value`; duplicated Python/Rust keys | MISSING | No protocol version or shared generated types. |
| Run ID, structured trace, reproducibility | M0 cache records exist; app has request ID only and no run trace | PARTIAL (research) / MISSING (app) | App seed is random and not returned; app prompt/verifier versions and call details are not persisted. |
| User edit learning loop | Session-only edit reason, no profile changes | STUB | No confirmed-style-edit gating, explanation, or rollback. |
| CLI / Run Report viewer | Research commands only; no product CLI or report viewer | MISSING | Product candidate/check selection is not observable. |
| Clipboard / save / sample add | Rust actions and native clipboard; earlier smoke/UI regression coverage | REAL | Copy/save are wired; clipboard is native integration, not directly exercised by unit tests. |

## 2. Integration map

```mermaid
flowchart LR
  UI[egui macOS app\nraw serde_json::Value] -->|unversioned JSON Lines\nrequest_id + raw samples/source| W[Python local_worker]
  W -->|MLX Qwen pinned snapshot| M[Local model]
  W -->|consent_attestations.jsonl\nmetadata only| S[Application Support]
  UI -->|copy / save| OS[macOS clipboard / chosen file]
  R[Python M0 harness] --> D[Public evaluation corpus\nignored local data]
  R --> C[ignored cached outputs / metrics]
  SE[voice_dossier.schema.json] -. not loaded .-> W
  P[versioned prompts] -->|meaning_check only| W
  P -. ledger / dossier / repair unused .-> R
```

Duplicated/mismatched contracts: request and response fields are handwritten JSON in Rust and Python; there is no semver handshake, validation schema for IPC, typed error enum, or cross-language generation. The app and research harness share prompt files and model identifiers by convention only. The app does not call the research Dossier, ledger, embeddings, or evaluation package. The Dossier schema is the only schema.

## 3. Defect register

| Severity | Defect and reproduction |
|---|---|
| Critical | A failed/unavailable meaning check does not prevent a successful rewrite response. Reproduce by making `verify_chunk_meaning()` return `unavailable`; `generate_rewrite()` still returns `ok: true` and non-empty `output`, which Rust displays with Copy/Save actions. A same-model “passed” response can also be shown in green. |
| Major | No versioned IPC contracts or generated UI/engine types. Reproduce by renaming a response field in one side: no schema or compatibility test detects the drift; Rust silently defaults missing values. |
| Major | Prompt-injection delimiters are not escaped in rewrite input. Put `</source_passage>` or `</reference_samples>` plus instruction-like text in a sample/source; it appears literally inside the prompt. No adversarial integration test checks whether the model follows it. |
| Major | Very large profile payload is accepted before per-sample truncation. Source is bounded, but the combined sample string has no byte/character limit and the JSON Lines reader has no frame limit. A large pasted profile can cause high memory use or stall the local worker. |
| Major | Long input is rewritten and checked independently in 512-token sections, without overlap or a shared ledger. The model can lose cross-section references/consistency; each section costs two model calls, so a 1,000-word input commonly exceeds the stated 4-call normal / 5-call maximum budget. |
| Major | Context labels and edit-reason controls are visible but do not affect generation or update a profile. Reproduce by changing sample context or choosing an edit reason; the worker payload/profile remains unchanged and state is lost at session end. |
| Major | Minimal-Edit is exposed as a control although only prompt guidance exists. It is disclosed in a tooltip, but does not measure a budget or unchanged passing sentences. |
| Major | No app run ID, local structured trace, or complete reproducibility record. The random seed is not returned; prompt/verifier versions, timings per call, and check outcomes are not persisted. |
| Major | No independent meaning verifier, deterministic entity/number/negation checks, alignment, repair, or mutation suite. The visible self-check is not calibrated and is correlated with generation. |
| Major | Release bundle depends on a project-relative `.venv`, checkout, and model cache; the script only creates an ad-hoc signed bundle. Fresh-Mac offline install, notarization, update, recovery, and provider setup are absent. |
| Minor | Runtime/model errors are passed through as exception text, Python stderr is inherited, and the UI has no stable user-facing error taxonomy. |
| Minor | The reference/UI redesign verification counts are stale/inconsistent with the current 5 Rust / 10 Python suite totals. |

## 4. Risk register

| Area | Current evidence | Risk |
|---|---|---|
| Security | Pinned model revision, `trust_remote_code=False`; no frame limit, prompt-boundary escaping, fuzzing, or dependency audit CI | Oversized IPC and hostile text; model can follow embedded instructions. |
| Privacy | Samples/drafts remain in memory; local attestation stores scope/count only; no telemetry | Good default; inherited stderr/raw error propagation and absent trace policy need review before adding observability. |
| Licensing | Blog corpus marked research-only/non-commercial upstream; TinyStyler embedding checkpoint has no declared license; STAR license is unresolved; model license recorded | Distribution and research use need an explicit license matrix. |
| Supply chain | Python packages exact-version pinned; Cargo.lock checksums; model revisions pinned | No hash-locked Python environment, SBOM, automated vulnerability/license check, CI, or notarization. |
| Performance | 512-token chunks, 768-token output cap, two calls per chunk; one smoke chunk used 2 calls | Large drafts can exceed call and latency targets and truncate output; no memory/p95 app budget. |
| UX honesty | Self-check has same-model disclosure; exact text diff says it is not meaning; edit/context/minimal controls are partly unwired | Green “no flags” styling and success response can be mistaken for a real verification gate. |

## 5. Missing product foundations

The product still needs versioned schemas and typed shared IPC; a source ledger and evidence-linked Dossier engine; independent calibrated meaning verification with deterministic checks, sentence alignment, repair, and red-team gates; candidate generation/reranking with separate verifier; actual minimal-edit enforcement; long-document coherence and cancellation/resume; context-aware retrieval; profile versioning and edit learning; run traces/reports; mock provider/replay; and clean-install/update/privacy/security/CI systems. Research M0 contains held-out scoring, controls, a long-form stratum, and TinyStyler, but it does not constitute app functionality.

## 6. Upgrade candidates (impact / risk / effort)

| Candidate | Impact | Risk | Effort | Evidence / recommendation |
|---|---:|---:|---:|---|
| Honest three-state result and fail-closed checks | 5 | 1 | 2 | Current `ok: true` ignores verifier availability; fix first. |
| Versioned contracts, typed errors, run trace | 5 | 2 | 4 | Removes silent protocol drift and gives reproducibility without storing content. |
| Input bounds and prompt data encoding | 5 | 2 | 2 | Direct security/resilience gap with low implementation cost. |
| Deterministic protected-span checks + red-team harness | 5 | 3 | 4 | Addresses names/numbers/quotes/URLs; cannot claim VERIFIED until independent calibrated NLI meets frozen targets. |
| Remove/hide nonfunctional context/edit controls | 3 | 1 | 1 | Aligns UI to code until engine capabilities exist. |
| Long-document global ledger, alignment, cancel/resume | 5 | 4 | 5 | Required to support articles; scope is substantial and should follow contracts/verifier. |
| Product Dossier/retrieval/candidate loop | 5 | 4 | 5 | Core voice capability; research signals are mixed and should remain experimental. |
| Distribution, signing, updater, fresh-Mac install | 4 | 4 | 5 | Required before public release; current app is a workspace development build. |

## 7. Baseline evidence and Phase B order

Baseline: `cargo test` 5 passed; Python unit tests 10 passed; pinned-model worker smoke passed (one chunk, two calls); installed v0.1.3 signature verified. No text from that smoke run was saved. Continue without opening the locked Tier 0 test split or changing evaluation inputs, evaluators, or thresholds.

Phase B order: (1) output status and error semantics; (2) versioned contracts and generated types; (3) bounded input and injection-safe serialization; (4) content-free run trace with run ID/reproducibility metadata; (5) regression tests and UI disclosure. VERIFIED remains unreachable until the independent verifier and its frozen red-team suite meet the approved gates.

## Phase B implementation status — 2026-12-05

The matrix above and defect register are the Phase A starting state. Phase B changes are now present on the audit branch; this section records the current state rather than rewriting the historical findings.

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

Open major work remains: independent calibrated NLI, proposition ledger and coverage, entity/date/causal checks, sentence alignment, critical-error repair, long-document global coherence/cancel/resume, actual Minimal-Edit enforcement, multi-candidate retrieval/reranking, Dossier extraction/versioning, learning loop, offline distributable install, signing/notarization/updater, CI, encryption, and a clean-Mac end-to-end release run. Phase B therefore improves honesty and boundaries but does not meet the full definition of done.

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
- Remaining P0 verifier work: human audit, proposition-level coverage/precision and recall calibration, larger red-team set with ≥0.95 critical-class recall and ≤0.05 false flags, zero-critical-error evaluation, robust cross-sentence alignment, and targeted repair. Do not open the locked test set before the human audit and dated threshold freeze.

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

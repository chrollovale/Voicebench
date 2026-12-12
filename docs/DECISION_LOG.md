# Decision log

## 2026-12-03 — Amendment 001: M0 approval

- M0 is approved. Start with the ≤3-day walking skeleton: A/B end-to-end on about 20 authors, one pinned model, pinned sampling settings/seeds, separate calls, and cached outputs.
- Code-mixing is a real use case. Keep language-agnostic schema support and include the small post-M2 pilot.
- Replace the fixed quirk recurrence policy with a k-dependent policy and three-way ablation: fixed rule, k-dependent policy, no quirks. At k≤3, tentative traits are soft, reduced-rate, and role-matched. Chunks from one sample count only as discounted pseudo-independent evidence.
- Report interval width (sharpness) and coverage for quirk calibration.
- Add a separate ≥800-word long-form stratum. Short online/Reddit-style results are only a proxy for long nonfiction; report strata separately.
- Add TinyStyler public weights as a chunked external reference on short texts only.
- Add named Minimal-Edit Mode and Intensity Dial; include other-writer, AI-generated, and genuine author-rough-draft source slices. Do not fabricate a public proxy for the author-rough-draft slice; collect it from consenting Tier 1/2 writers.
- Generate candidates through separate calls that vary strategy, intensity, and seed; report diversity. Do local embedding retrieval where feasible. Revised per-rewrite budget: 4 normal model calls, 5 maximum; local role retrieval adds no model call.
- Treat all numerical thresholds as provisional. Re-baseline on dev, log dated amendments, human-audit a sample before setting proposition precision/recall gates, then freeze before test. Zero critical meaning errors is a hard gate.
- Code-mixing pilot: included by user confirmation.
- Consent is a recorded attestation, not verified proof. UI wording must state that plainly.
- Reference IDs are recorded in `REFERENCES.md`; SeenRef remains an unverified venue lead and does not drive design.

## 2026-12-03 — Amendment 002: M0 implementation choices

- The approved code-mixing pilot is included after M2; the Dossier schema records language, script, transliteration, and code-mixing pairs without tying the schema to English.
- Use the pinned MLX Qwen2.5-1.5B-Instruct 4-bit snapshot for the local baseline harness, with exact revision, temperature 0.3, top-p 0.9, and seeds 17/23/42. Cache every individual output. Baseline B is only modestly above chance in the first 20-writer skeleton; it is a weak floor, not evidence of successful personal-voice transfer.
- Use the pinned Blog Authorship Corpus mirror for evaluation only. It is an old web-blog proxy, not the product's consented profile pool. Its upstream distribution has non-commercial research terms; do not redistribute or train a product model from it without rights review.
- Keep a fixed author split and held-out references across k. Short and ≥800-word strata stay separate. Long-form target writers are disjoint from the short Tier 0 target split; long-form source writers are also separate.
- STEB reports no universal style-embedding winner. Pin StyleDistance for candidate reranking and STAR for final evaluation as distinct models; evaluate against unseen references and topic-swap slices. STAR's model card has no declared license, so it remains local evaluation-only pending rights clarification.
- TinyStyler remains a short-text-only external baseline. Its runtime feasibility on an 8 GB unified-memory machine must be assessed before downloading/loading its full checkpoints.
- Thresholds remain provisional. Do not score the locked test set until M0 development thresholds are rebased from human audit and frozen.
- Research/evaluation remains Python through M0–M3; plan a Rust/macOS shell around a local API after research signal is established.

## 2026-12-03 — M0 development run record (no threshold amendment)

- Corrected-split dev generation, paired controls, pinned-model AI sources, five-writer long-form stratum, STAR/StyleDistance scoring, and the TinyStyler short-text reference run are cached. Detailed counts and confidence intervals are in `M0_PLAN.md`.
- Results are mixed and development-only: STAR shows a modest prompt-only k=1 lift with overlapping intervals; StyleDistance does not confirm it; wrong-voice outputs are near chance. Long-form outputs sometimes collapse. TinyStyler has a stronger style score but much shorter outputs.
- No proposition precision/recall thresholds are set or changed here. The 32-item blinded rewrite audit and 12 pair comparisons must be annotated first; only then may a dated threshold amendment be written and the locked 200-writer test split opened.
- TinyStyler ran from its pinned public checkpoint using CPU memory mapping. Style-Embedding has no declared model-card license; use remains local research evaluation pending rights review.

## 2026-12-05 — Amendment 003: Phase B contract and result honesty

- Version the local JSON Lines API as semver `1.0.0`; generate Python and Rust structural types from the checked-in contract schemas. Rust rejects unknown fields and the Cargo build checks generated files for drift.
- Add schemas for the Dossier, ContentLedger, Candidate, VerificationReport, RewriteRequest/Result, EditEvent, and RunTrace. This defines contracts; it does not claim that Dossier, ledger, retrieval, candidate, edit-learning, or independent-verifier engines are implemented.
- The same-model review and deterministic literal guard can produce FLAGGED or UNVERIFIED. The native app accepts VERIFIED only when an independent verifier, passing red-team gate, non-empty passing checks, and no critical issue are present. This build supplies none of that independent/red-team evidence, so VERIFIED is unreachable.
- The synthetic literal-guard probe is diagnostic only. It detected 8 of 12 controlled mutation classes and flagged 2 of 7 faithful paraphrases (Phase B run); it does not satisfy the proposed ≥0.95 critical-class recall and ≤0.05 false-flag targets and is not human calibration.
- Add a versioned metadata-only trace store. It records run ID, seed, model/revision, prompt/check IDs, counts, outcome, and latency; no sample, source, output, or issue excerpts are stored. Its reversible migration backs up a pre-existing trace file and leaves consent attestations untouched.
- Hide the sample-context selector, session-only edit-reason controls, and Minimal-Edit toggle until their engine capabilities are implemented. Continue to expose intensity because it changes the live prompt; it is not a measured style-strength guarantee.
- Phase B has not changed evaluation data, frozen evaluator checkpoints, split selection, or thresholds. `serde` was added as a direct dependency for generated Serde types; version 1.0.229 was already locked transitively and its license is dual MIT/Apache-2.0.

## 2026-12-05 — Amendment 004: single verification-report contract

- The rewrite-result schema now references the standalone VerificationReport schema by `$id`; it no longer carries a second, divergent copy of that object shape.
- The shared report carries run/candidate IDs, schema version, status, verifier identity/version, section count, checks, and issues. The generator resolves this shared schema into a cross-module Rust type and the same Python type.
- The schema and native result gate both require a passing `independent_meaning_verifier` check and `red_team_suite` check, plus no critical issues. This structural change does not enable VERIFIED: the current worker supplies neither required check.
- The report issue schema now matches the worker's `section` evidence pointer and critical/major/minor severities. The model's provisional `possible` label maps to `major` for review; this severity mapping is not calibrated.

## 2026-12-05 — Amendment 005: partial-run trace accounting

- Run traces record rewrite and verifier call counts separately, prompt/output/verifier token counts, nullable seed when generation never started, and elapsed time for failed attempts.
- Failure traces receive in-memory run counters so a mid-generation failure records attempted calls and the selected seed instead of a fabricated zero-call run. Text remains excluded.

## 2026-12-05 — Amendment 006: deterministic meaning guard v2

- Extend the review guard with capitalized entity spans, simple causal-relation reversal patterns, zero-overlap sentence omission/addition signals, and coarse normalization for negation/quantifier operators.
- Keep the controlled 12-mutation / 7-faithful example set unchanged. v2 detects 12/12 mutations and flags 0/7 faithful examples. The synthetic numeric thresholds are met, but this is not a calibrated red-team gate: examples are tiny and synthetic, checks are lexical heuristics, and the semantic reviewer is still the same model. VERIFIED remains unreachable.
- Version the check as `deterministic_meaning_guard_v2` and disclose that operator normalization can collapse distinctions.

## 2026-12-05 — Amendment 007: release rights inventory prepared

- Added `DECISIONS_REQUIRED.md` with the exact pinned model/dataset inventory, upstream public license declarations, distribution boundaries, and decisions still open. This is preparation, not a license or product decision.
- The Blog Authorship Corpus mirror declares Apache-2.0, while the original corpus page states non-commercial research use. Keep the corpus evaluation-only, do not redistribute text or train product models on it, and resolve the rights conflict before commercial use.
- Keep Style-Embedding and STAR local/research-only because no license declaration was visible on their model cards at inspection. The app's Rust package declares MIT, but there is no top-level repository license; do not infer a repository-wide license.
- The code-mixing pilot remains approved for after M2. No Phase G distribution or commercialization gate is closed by this inventory; a full dependency/SBOM review remains outstanding.

## 2026-12-05 — Amendment 008: independent local NLI review

- Add `cross-encoder/nli-deberta-v3-base@6c749ce3425cd33b46d187e45b92bbf96ee12ec7` as a local, independent review signal. Its public model card declares Apache-2.0. The app scores candidate sentence alignments in both entailment directions, alongside the existing Qwen self-review and deterministic guard.
- Start with provisional contradiction and entailment review cutoffs of 0.5. These are engineering probe settings, not calibrated proposition P/R thresholds. Rebaseline on the human-audited development sample and freeze before any test scoring.
- The current synthetic probe flags 12/12 mutations and 0/7 faithful paraphrases in 3.36 seconds including cached model load on CPU. Keep the gate NOT CALIBRATED; all clean results remain UNVERIFIED, no issue is automatically called critical, and the locked test set remains untouched.
- Count each local NLI forward batch in the existing model and verification call totals. Record the NLI checkpoint in content-free `verifier_versions`; no NLI text or excerpts are written to the run trace.
- First uncached app startup may download the additional model weights. Keep inference local and do not bundle the evaluation checkpoint in the app archive until the release-rights review is complete.

## 2026-12-05 — Amendment 009: prevent NLI alerts on unrelated sentence pairs

- A real local-worker smoke exposed high contradiction scores for unrelated cross-sentence pairs even when output text exactly equaled the source. This was a retrieval/alignment defect, not evidence of a meaning change.
- Ignore low-overlap pairs for contradiction and entailment scoring using a provisional 0.12 lexical-alignment floor. If no pair meets the floor, emit a cautious possible omission/addition alert and disclose that a distant paraphrase could trigger it.
- Add a multi-sentence exact-copy regression. The 19-case synthetic probe remains 12/12 mutations detected and 0/7 faithful cases flagged. Latest one-request worker smoke: 3 calls total (1 rewrite, 1 same-model review, 1 NLI batch), 2.75 seconds, 165 ms for NLI, 20 output tokens, UNVERIFIED, trace content-free.
- Keep the operating cutoffs provisional. This smoke and tiny synthetic probe do not replace human calibration or unlock VERIFIED.

## 2026-12-05 — Amendment 010: add heuristic evidence ledger

- Build an in-memory `content_ledger_v1` from the source with one sentence-level candidate per detected sentence, evidence offsets/hashes, and heuristic labels for polarity, modality, hedges, quantifiers, causal markers, stance, and attribution.
- Add a literal preservation check for dates, numbers, units, URLs, quoted text, code, and Markdown markers. Missing literals are reported with a source sentence pointer; capitalized entity candidates remain nonbinding because name detection is unreliable.
- This is not atomic semantic proposition extraction, alignment, or coverage. Keep the result uncalibrated, retain UNVERIFIED on clean output, and do not open the locked test set. No ledger text is written to traces.
- The 2026-12-05 single-request smoke after integration used 3 model calls (rewrite, same-model review, one NLI batch), 2 verification calls, and 20 output tokens; total 3.13 seconds, NLI batch 674 ms. This is descriptive only, not a latency distribution or quality gate.

## 2026-12-05 — Amendment 011: add local evidence-linked style Dossier

- Build a transient Dossier from deterministic surface observations and evidence pointers. Use sentence/paragraph/punctuation distributions, script labels, and small observable writing markers; do not infer identity, biography, belief, or topic.
- Exact duplicate samples share one source cluster. Confidence is the observed recurrence fraction, not a calibrated probability. Keep all traits tentative through k=3; use a reduced, evidence-bounded quirk cap at k≤3. At k≥4, suppress a one-off quirk with a zero cap; require role matching for all quirk use.
- Include the Dossier in the new versioned `rewrite_v2.txt` prompt. No extra model call, storage, LLM extraction, or profile versioning is added. The rule is prompt-level guidance, not a hard output constraint. The Dossier quality and quirk coverage/sharpness are not yet evaluated on a human sample.

## 2026-12-05 — Amendment 012: conservative split/merge NLI alignment

- A pinned-model smoke with a sentence regrouping triggered four false review signals between partial or unrelated sentence pairs. Do not treat those alerts as evidence of meaning changes.
- Set lexical candidate scores to zero when there is no shared content word. Before omission/addition alerts, compare content words across all source/rewrite sentences so a claim can remain supported when sentence boundaries move. Require a provisional two-sided content Dice score of at least 0.65 before emitting a contradiction alert. Keep the prior 0.12 floor for possible entailment/coverage candidates.
- Record the additional alignment cutoff in `configs/tier0.json` as provisional. It has not been rebased on the audited development sample. The stricter contradiction filter may miss relation changes expressed with low word overlap; NLI and deterministic checks remain uncalibrated and cannot report VERIFIED.
- The latest synthetic NLI diagnostic flagged 12/12 mutations and 0/7 faithful examples in 1.23 seconds after model load. A deliberately hostile fake-model split/merge regression passes. The latest app smoke used 3 model calls, 2 verifier calls, and 20 tokens; total 5.86 seconds, NLI 841 ms, no findings, UNVERIFIED. These small checks do not establish quality.

## 2026-12-05 — Amendment 013: discounted low-k chunk evidence

- Implement the approved low-k pseudo-evidence rule in the Dossier. At k≤3, divide each independent sample into non-overlapping chunks of up to four sentences; each chunk contributes at most 0.25 effective observations and all chunks from one sample contribute at most 0.5. This records limited within-sample variation without treating chunks as independent samples.
- Use the resulting fractional Beta(1,1) evidence for quirk intervals and observed rates. Cap low-k application at half the lower of the posterior mean and weighted observed rate. Duplicate sample texts remain one source cluster. At k≥4, quirk recurrence continues to count distinct source clusters, and a one-off remains suppressed.
- These weights are initial dev settings from the Phase 3 spec, not calibrated policy. The fixed-rule/k-dependent/no-quirk ablation, human interval coverage, and interval sharpness study remain outstanding.

## 2026-12-05 — Amendment 014: conservative date normalization

- Normalize valid ISO and month-name dates to ISO calendar values before protected-span comparison; normalize slash-form dates only when the day/month order is unambiguous. Do not infer a locale for dates such as `03/04/2026`; retain the surface form so a possibly harmless format change can be flagged for review.
- Version the heuristic ledger implementation as `content_ledger_v2`. The JSON structure remains unchanged, so the schema/API contract version does not change.
- This reduces formatting-only alerts for common date representations but does not provide broad date understanding or semantic date equivalence. Extend only with audited, locale-aware cases.

## 2026-12-05 — Amendment 015: canceling voice-scope confirmation

- Snapshot the current scope when the confirmation dialog opens. Cancel, Escape, or outside dismissal restores that opening scope and clears both the pending attestation and local-recorded marker.
- The header shows the selected scope with an explicit “not confirmed” state. The primary action is labeled “Confirm and continue”; the secondary action is “Cancel”.
- This is an interaction-state safeguard. The attestation remains a user statement, not verified proof of ownership or permission.

## 2026-12-05 — Amendment 016: bounded sentence repair

- Target a repair only when a noncritical finding maps unambiguously to a rewrite sentence through its verifier index or unique rewrite evidence. Never auto-repair a critical finding or a sentence with ambiguous evidence.
- Limit repair generations to three per request. The model returns one replacement per target in strict JSON; application code splices only those sentence spans, preserving every byte outside them.
- Run same-model review, independent local NLI, and deterministic checks on the repaired chunk. Retain the repair only if every check is available and reports no issue; otherwise restore the original generated chunk and keep its findings visible.
- Record repair prompt version and actual generation/review call and token counts in the content-free run record. The preview remains UNVERIFIED even after a clean re-check; human calibration and the zero-critical-error evaluation gate are still required.

## 2026-12-05 — Amendment 017: directional sentence coverage disclosure

- Expose source-sentence coverage and rewrite-sentence support derived from the independent NLI verifier's existing bidirectional lexical candidate pairs; do not add an inference call.
- Label the ratios as uncalibrated 1:1 sentence proxies. They are not proposition precision/recall and may undercount split or merged claims.
- Extend the human-audit summarizer with micro/macro and arm/k descriptive statistics, duplicate/out-of-range index validation, and explicit uncertainty counts. It must never choose thresholds or imply calibration; the hard zero-critical-error gate remains.

## 2026-12-05 — Amendment 018: Claude annotations are exploratory only

- A completed Claude-annotated copy of the 32-item and 12-pair development packet was checked for ID/text integrity and label completeness; one item was excluded by the annotator.
- Treat its proposition and critical-error labels as exploratory model output, not human annotation, verifier performance, or calibration evidence. Do not change thresholds or release gates based on this copy.
- Keep the canonical packet blank for independent human review. The annotated workbook is not stored in the repository.

## 2026-12-05 — M0 human audit returned (no threshold change)

- The returned blinded workbook contains complete labels for 32 rewrite items and 12 pairs. Preserve the canonical blank CSVs and answer key; the returned workbook and row-level human judgments remain local and gitignored.
- The sample has 198 source propositions (177 preserved) and 194 rewrite propositions (178 supported). Human micro precision/recall are 0.918/0.894 and macro precision/recall are 0.913/0.894. Critical labels are 8 yes, 23 no, and 1 uncertain. The hard zero-critical-error gate is not met in these development outputs.
- The pinned NLI score curve was compared with each manually enumerated proposition. At the configured 0.50 entailment cutoff, source-preservation P/R against labels are 0.970/0.921 and rewrite-support P/R are 0.962/0.983. At 0.65 they are 0.976/0.921 and 0.962/0.983; combined F1 improves by less than 0.01. Keep 0.50 for provisional development diagnostics; no cutoff changed.
- The sentence-level review flags all 8 human-labeled critical items, plus 14 of 23 items labeled no. This same-sample result is not calibrated. Proposition acceptance gates, retrieval/contradiction cutoff review, and the protocol freeze remain open; do not score the locked test split.

## 2026-12-05 — Bounded adjacent-context NLI follow-up (no threshold change)

- Add a bounded fallback for unresolved sentence candidates: retrieve up to two adjacent contexts of two or three sentences per unresolved anchor, with at most 128 context pairs per section. Use it for bidirectional entailment review; contradiction alerts still require the existing single-sentence overlap rule.
- On the same 32-item human-audited development sample, the fallback retained alerts on all 8/8 critical items and reduced alerts on items labeled “no critical error” from 14/23 to 11/23. All 11 remaining alerts included low entailment; four also included weak lexical alignment and one included a contradiction alert (categories overlap). These labels do not establish proposition-perfect output. This is a development diagnostic on labels already used to motivate the change, not an independent evaluation.
- It scored 114 context pairs in addition to 1,120 single-sentence pairs. Because context pairs are scored after the base pass, total inference batches rose from 155 to 183; median/p95 per-item verifier latency was 1.54/4.74 seconds after model loading. Profile larger and long-form sections before setting a product latency budget.
- Keep entailment/contradiction/retrieval thresholds unchanged and provisional. The human-proposition acceptance gates and test protocol are still unfrozen; do not open the locked test split.

## 2026-12-05 — Amendment 019: source-derived meaning contract

- Version full rewrite as `rewrite_v3` and Minimal-Edit sentence rewriting as `minimal_edit_rewrite_v2`. Both prompts receive a strict-schema, transient contract derived only from the text they may rewrite; it carries sentence-level heuristic labels, protected literal spans, and tentative entity candidates with source evidence offsets.
- Keep the source passage authoritative. Treat contract labels as a checklist, not new facts, and preserve polarity, tense/time, future-prediction status, conditions, modality, qualifications, attribution, actors, entity/title identity, and complete output. Do not add another model call or persist the contract.
- Extend the deterministic review with conditional, counterfactual, permanent/temporary scope, incomplete-ending, and high-overlap sentence-initial-name signals. The single-name rule requires close lexical context so ordinary sentence-openers are not treated as entities. These are major review signals only.
- Development diagnostic on the supplied 32-item M0 labels: 8/8 critical items alert; 16/23 items labeled no critical error alert, one more than the prior deterministic guard. Synthetic probe: 20/20 injected mutations detected and 0/9 faithful examples flagged. These are not independent calibration; keep all gates and thresholds unchanged, and keep the test split locked.

## 2026-12-05 — Amendment 020: fail-closed source fallback

- If a section receives an explicit critical finding or fails the protected-literal check for dates, numbers, units, URLs, quotes, code, or Markdown markers, restore its source wording instead of returning the candidate.
- Keep the run FLAGGED and retain findings with an explicit note that they describe the discarded candidate. Do not treat source fallback as a passing verification result.
- Measure fallback frequency and harmless-formatting false fallbacks on the development set before tuning this policy. Do not inspect the locked test split or change thresholds in this amendment.

## 2026-12-05 — Source-fallback development diagnostic (no policy change)

- Applying the protected-literal check to the same 32 human-reviewed M0 items would trigger source fallback on 9/32 candidates: 2/8 labeled critical, 7/23 labeled no critical error, and 0/1 uncertain.
- “No critical error” does not establish that a literal change is harmless. This count is a same-sample diagnostic, not a false-fallback estimate or an independent evaluation. Explicit critical reviewer findings are not represented by this protected-literal-only count.
- Keep the policy and all thresholds unchanged. Have a reviewer distinguish acceptable formatting equivalents from fact changes before using these counts to tune fallback behavior; keep the held-out test split locked.

## 2026-12-06 — Amendment 021: freeze M0 gates and test protocol

- After the 32-item human audit, set future human-output gates to micro proposition precision ≥0.90, micro proposition recall ≥0.90, and zero critical meaning errors. The observed development rates are 0.918/0.894 (writer-clustered 95% bootstrap intervals 0.854–0.958 and 0.836–0.932 across 20 writers); development misses recall and the hard zero-critical-error gate.
- Freeze the existing NLI cutoffs: entailment 0.50, contradiction 0.50, lexical alignment 0.12, and contradiction alignment 0.65. The 0.65 entailment alternative improved source-preservation precision by 0.006, changed no recall, and improved combined F1 by less than 0.01 on this sample; retain 0.50. Keep all top-k/context limits, pinned model/dataset/evaluator revisions, prompt hashes, seeds, temperature, and top-p fixed as recorded in `configs/tier0.json`.
- Authorize one M0 test-split evaluation. Add runtime guards that refuse held-out generation or scoring unless the protocol is frozen and explicitly authorizes test scoring. No post-test tuning is allowed; test results are descriptive and cannot satisfy the human critical-error gate.

## 2026-12-06 — Amendment 022: record the frozen held-out style evaluation

- Complete the single authorized short-text test pass on 200 held-out writers: 1,200 outputs, seed 42, temperature 0.3, top-p 0.9. Score once with the separate pinned STAR and StyleDistance evaluators; results and writer-bootstrap intervals are in `M0_PLAN.md`.
- Both encoders show a modest B-over-A point lift at k=1, with weaker evidence under StyleDistance. Scores flatten or decline at higher k. Treat this only as descriptive public-blog evidence; it does not establish a product claim, user preference, long-form quality, proposition precision/recall, or a passing critical-error gate.
- Do not change prompts, thresholds, model settings, selection, or design based on the test scores. The slow STAR/StyleDistance embedding pass exposed a harness observability issue: cache embeddings incrementally and report progress before the next large run.

## 2026-12-06 — Amendment 023: add heuristic rhetorical-role retrieval

- Build an in-memory index of profile sentences and select same-role examples by fixed surface-style vectors that do not inspect topic words. Diversify results across source clusters, use retrieved excerpts in the standard and Minimal-Edit prompts, and retain raw profile examples only as a no-match fallback.
- Add content-free retrieval IDs to run traces and version the full and Minimal-Edit prompts. The retrieval path adds no model calls and persists no sample text.
- Treat this as a heuristic M1 implementation only. Synthetic tests cover role matching, duplicate clusters, and topic-word swaps that preserve retrieval ranking. Human relevance calibration, learned-embedding comparison, phrase-bleed checks, and blind product-quality evaluation remain open. The already-scored M0 test results were not used to tune this feature.

## 2026-12-07 — Amendment 024: record M1 retrieval pilot

- Run the app's combined compact-Dossier/retrieval prompt on 20 development writers at all k values with seed 42. Both STAR and StyleDistance show mixed, overlapping intervals: STAR's retrieval point score is higher than B at k=3 but lower at k=1/2/5/10; StyleDistance differences are small and mixed. Do not claim a consistent retrieval lift.
- Record higher local prompt latency (retrieval p95 15–17 seconds per short task versus 6–9 seconds for B) and mean prompt length 3.5k–4.3k tokens. Prompt preflight maximum was 6,716/8,192 tokens.
- Keep retrieval experimental pending a Dossier-only control, a blinded human relevance/preference audit, and phrase-bleed checks. This development pilot did not use the test split; no changes were made from M0 test results.

## 2026-12-07 — Amendment 025: record matched M1 Dossier-only control

- Add a development control that retains the same evidence-linked Dossier but supplies neither raw sample excerpts nor role-retrieved examples. Its prompt preflight passed for all 20 writers and five k values (maximum 6,334/8,192 tokens); 100 outputs were generated at the same pinned model, seed, temperature, and top-p as retrieval.
- Add writer-paired bootstrap intervals for retrieval-minus-Dossier-only unseen-reference style accuracy. STAR shows positive intervals at k=2/3, while StyleDistance is mixed and all paired intervals include zero; k=10 favors Dossier-only by point estimate. With 20 writers, ten exploratory comparisons, and no multiplicity adjustment, keep retrieval experimental and make no quality-improvement claim.
- Dossier-only mean prompt length is 3,372–3,891 tokens versus 3,457–4,268 for retrieval; mean latency is 8.45–9.08 seconds versus 8.94–10.33 seconds. This is a single-seed short-text development result, not a long-form or user study. No held-out test data or threshold changes were used.
- Close the Dossier-only attribution gap. Continue with blind human relevance/preference review and phrase-bleed checks before a product claim.

## 2026-12-09 — Amendment 026: reject malformed evaluator outputs and rescore M1

- A review of blinded M1 outputs found both echoed prompt data and whole structured JSON responses in arms E and F. Add a shared fail-closed evaluation filter for empty output, prompt echoes, valid JSON objects/arrays, and malformed JSON-shaped output, including fenced responses.
- Recompute STAR, StyleDistance, and exact phrase-overlap results from the cached outputs. Exclude 12/100 E outputs (10 prompt echoes, 2 structured responses) and 4/100 F outputs (prompt echoes); do not regenerate them. No model, prompt, seed, temperature, top-p, retrieval design, or decision threshold changed.
- The corrected E−F comparison remains mixed across the two evaluators. Exact eight-token phrase overlap is observed in B at k=1/2/5 and in no valid E/F outputs; intervals remain too wide to infer zero risk. See the updated M1 reports.
- This correction used only short-text development writers. The locked test split was not accessed, and previous M1 score tables are superseded by the corrected reports.

## 2026-12-09 — M1 blind review packet prepared

- Prepare a 15-pair blind comparison with three pairs each at k=1/2/3/5/10, 15 distinct writers, randomized A/B positions, source passages, held-out voice references, and profile samples. Exclude invalid outputs but retain valid identical E/F responses as legitimate no-difference evidence.
- Keep the arm mapping in a local ignored answer key; the workbook does not disclose writer IDs or system arms. Validate the saved workbook after export, including its four sheets, rating drop-downs, saved typography, and print layout.
- The packet is a development review aid, not a completed human study. Await review before claiming retrieval benefit or expanding to the next human tier.

## 2026-12-12 — M1 output-identity diagnostic

- A post-hoc lexical audit found 5–10 valid E/F outputs per k with the same normalized token sequence as their source. Treat this as a prompt-following/style-change warning, not a preregistered metric.
- Across all 87 valid paired E/F attempts, 46 trimmed outputs were exactly identical and 60 had the same normalized token sequence. The seeded 15-pair packet contains 12 exact ties. Keep the ties in the human review; do not condition the packet on observed output differences.
- This diagnostic used cached M1 development data only. No prompts, model settings, thresholds, or test results changed. Investigate rewrite strength before any product-quality claim.

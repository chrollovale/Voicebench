# Voicebench evaluation report

Updated 2026-12-05. The underlying public-data baseline runs are documented in `M0_PLAN.md`; this report separates those research measurements from app smoke checks and verifier diagnostics.

## Public research measurements

The 20-writer walking skeleton cached 120 outputs. Baseline B's unseen-reference pair accuracy was 0.508 (writer-bootstrap 95% CI 0.376–0.641) using character n-grams and 0.521 (0.386–0.655) using surface stylometry. Baseline A scored 0.482 (0.364–0.601) and 0.532 (0.397–0.668), respectively. Real-vs-real character n-gram calibration was 0.755. These exploratory measures are near chance and topic-sensitive.

The expanded development run and controls are recorded in `M0_PLAN.md`. On the 20 dev writers, STAR B at k=1 scored 0.606 [0.464, 0.743], while A scored 0.545 [0.402, 0.686]; intervals overlap. StyleDistance did not confirm a clear lift. Wrong-voice and neutral controls were near chance. The five-writer ≥800-word stratum is descriptive only; B at k=3 scored 0.650 [0.250, 1.000], with highly uncertain output-length ratios. This is not enough evidence for a long-form claim.

The locked 200-writer test set has not been scored. The M0 human audit is complete: 32/32 items and 12/12 pairs. Human-labeled micro proposition precision/recall were 0.918/0.894 (macro 0.913/0.894). Critical-error labels were 8 yes, 23 no, and 1 uncertain; the audited development outputs do not meet the zero-critical-error hard gate. Proposition acceptance gates and the full threshold freeze remain open. Tier 1 participant results are **not yet measured**.

## Meaning-check diagnostic

The deterministic meaning-guard probe detects 12/12 injected mutation classes (1.0 recall) and flags 0/7 faithful paraphrases (0.0 false-flag rate) on its synthetic set only. Its entity, cause/effect, omitted-claim, and added-claim checks remain shallow heuristics.

On 2026-12-05, the app gained an independent local NLI signal using `cross-encoder/nli-deberta-v3-base@6c749ce3425cd33b46d187e45b92bbf96ee12ec7`. The model is pinned under an Apache-2.0 model-card declaration. The current provisional rules use 0.5 entailment/contradiction cutoffs, a 0.12 candidate-alignment floor, and a stricter 0.65 two-sided content-overlap floor for contradiction alerts. The latest bidirectional synthetic probe flagged 12/12 mutation cases and 0/7 faithful paraphrases; the 19-case run took 1.23 seconds after model loading. A split/merged-claim regression also passes with a deliberately hostile fake contradiction scorer. These results are descriptive only: 19 short synthetic pairs cannot calibrate the model, estimate production false flags, or pass the product red-team gate. Clean app outputs remain **UNVERIFIED**, and **VERIFIED** stays unreachable.

Model-produced “possible” findings are represented as `major` in the shared result schema so the app can display and retain them. This is a provisional review severity mapping, not calibrated confidence or a measured harm level.

## App end-to-end smoke

An earlier worker smoke, before Minimal-Edit integration, used one synthetic fictional-voice request with the local style Dossier enabled. It completed one source chunk with 1 rewrite call, 1 same-model review call, and 1 independent NLI inference batch (3 model calls total, 2 verification calls), emitted 20 output tokens, and took 6.44 seconds. The generated text exactly matched the source; the response had no findings and remained **UNVERIFIED**. The existing NLI pass reported 2/2 source sentence candidates covered and 2/2 rewrite candidates supported at its provisional 0.50 entailment cutoff. These are uncalibrated 1:1 lexical sentence proxies, not proposition precision/recall. The trace counters matched and the trace contained no source or output text. The NLI batch took 769 ms. This is one request, not a performance distribution or accuracy evaluation.

The latest Minimal-Edit integration smoke used a synthetic fictional-voice request with two source sentences. One sentence was preserved exactly and one was rewritten. The request used 4 model calls, took 11.48 seconds, and was flagged for manual review. This confirms the experimental path runs; it does not calibrate the fit or meaning judges or establish the unchanged-passing-sentence fraction.

On 2026-12-05, the pinned DeBERTa NLI verifier was compared with the returned M0 proposition labels. At the configured 0.50 entailment cutoff, source-preservation classification had 0.970 precision and 0.921 recall against the human proposition labels; rewrite-support classification had 0.962 precision and 0.983 recall. A 0.65 cutoff changed these to 0.976/0.921 and 0.962/0.983, with less than 0.01 difference in combined F1, so the provisional 0.50 cutoff is retained. These same-sample scores do not establish generalization. In the separate sentence-level review, the model flagged all 8 human-labeled critical items, but also flagged 14 of the 23 items labeled no. The NLI signals remain uncalibrated.

The worker now builds a transient sentence-level evidence ledger and compares protected literal spans (including dates and Markdown markers) against the output. It also computes a transient evidence-linked style Dossier with surface distributions and a k-dependent quirk policy. Directional sentence-candidate ratios are exposed in the result, but they are heuristic 1:1 retrieval proxies. Human proposition labels and local NLI score comparisons now exist for this sample; atomic proposition extraction, robust cross-sentence semantic alignment, Dossier quality calibration, and verifier calibration remain unimplemented. The canonical 32-item and 12-pair CSV packet remains blank; completed human-labeled copies and row-level judgments remain local and gitignored. The earlier Claude-annotated copy remains exploratory model output, not human evidence. The 200-writer test split remains locked.

## Limits

No calibrated NLI result, zero-critical-error pass, app voice-fidelity score, p95 app latency study, or source-type unchanged-passing-sentence fraction has been measured. The app now produces an experimental per-sentence voice-fit decision, but that judge and the meaning checks remain uncalibrated. Public short-blog results are a proxy for long nonfiction and are not product user results.

# Voicebench evaluation report

Updated 2026-12-05. The underlying public-data baseline runs are documented in `M0_PLAN.md`; this report separates those research measurements from app smoke checks and verifier diagnostics.

## Public research measurements

The 20-writer walking skeleton cached 120 outputs. Baseline B's unseen-reference pair accuracy was 0.508 (writer-bootstrap 95% CI 0.376–0.641) using character n-grams and 0.521 (0.386–0.655) using surface stylometry. Baseline A scored 0.482 (0.364–0.601) and 0.532 (0.397–0.668), respectively. Real-vs-real character n-gram calibration was 0.755. These exploratory measures are near chance and topic-sensitive.

The expanded development run and controls are recorded in `M0_PLAN.md`. On the 20 dev writers, STAR B at k=1 scored 0.606 [0.464, 0.743], while A scored 0.545 [0.402, 0.686]; intervals overlap. StyleDistance did not confirm a clear lift. Wrong-voice and neutral controls were near chance. The five-writer ≥800-word stratum is descriptive only; B at k=3 scored 0.650 [0.250, 1.000], with highly uncertain output-length ratios. This is not enough evidence for a long-form claim.

The locked 200-writer test set has not been scored. The blinded packet exists, but the human annotation needed to establish proposition precision/recall thresholds and freeze the test protocol is not complete. Human preference/evaluation results: **not yet measured**. Tier 1 participant results: **not yet measured**.

## Meaning-check diagnostic

The current synthetic literal-guard probe detected 8/12 injected mutation classes (0.667 recall) and flagged 2/7 faithful paraphrases (0.286 false-flag rate). It misses entity swaps, causal reversals, dropped propositions, and added claims. Its proposed target is ≥0.95 critical-class recall at ≤0.05 false-flag rate; it fails both criteria. These seven faithful examples are too few and synthetic for calibration. This probe is not the Phase C red-team gate and does not establish meaning preservation.

Model-produced “possible” findings are represented as `major` in the shared result schema so the app can display and retain them. This is a provisional review severity mapping, not calibrated confidence or a measured harm level.

## App end-to-end smoke

On 2026-12-05, the latest pinned local worker smoke completed a fictional-voice rewrite: 1 source chunk, 1 rewrite call, 1 same-model review call, 20 output tokens, 2.10 seconds reported latency, no output-cap hit. The result was **UNVERIFIED**, with zero reported issues. Trace seed/call/token counters matched the response; the temporary trace contained no sample, source, or generated text. This is one synthetic request, not a performance distribution or accuracy evaluation.

## Limits

No proposition-level human audit, calibrated NLI result, independent verifier result, zero-critical-error study, app voice-fidelity score, p95 app latency study, or source-type unchanged-sentence fraction has been measured. Public short-blog results are a proxy for long nonfiction and are not product user results.

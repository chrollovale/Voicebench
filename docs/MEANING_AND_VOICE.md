# How Voicebench judges meaning and voice

## Meaning in the current app

For each generated section, the app runs a second-pass review with the pinned Qwen model and an independent local DeBERTa NLI classifier. The NLI verifier retrieves up to three likely sentence matches per source/rewrite sentence, scores both entailment directions, and checks for possible omissions, unsupported additions, and contradictions. Deterministic checks compare URLs, numbers/units, entity-like spans, quoted text, code, negation, modality, quantifiers, simple causal changes, and sentence additions/omissions.

The NLI model and review cutoffs are not calibrated on human-labeled Voicebench rewrites. Alerts are review signals, not critical-error judgments. Low-overlap sentence pairs are not treated as contradictions; sentences with no plausible lexical match instead receive cautious possible-omission/addition alerts. A reported difference yields **FLAGGED**; a clean or unavailable result remains **UNVERIFIED**. The app cannot report **VERIFIED** until an independent verifier has passed a frozen, human-calibrated red-team gate with zero critical errors.

The worker also builds a transient content ledger from the source. It records one heuristic candidate per detected sentence, character offsets, a source hash, a quote hash for each candidate, and surface labels for polarity, modality, hedges, quantifiers, causal markers, stance, and attribution. A literal guard checks whether dates, numbers, units, URLs, quoted text, code, and Markdown markers remain present. Missing-span alerts include a source sentence pointer. Capitalized-name candidates are recorded as uncertain evidence and are not hard-preservation requirements. This is not atomic proposition extraction, semantic alignment, or a completeness guarantee; sentence segmentation and pattern labels are heuristic, and legitimate formatting changes can be flagged.

This is a review aid, not a guarantee. Sentence matching uses lexical retrieval to bound NLI work, so distant paraphrases, cross-sentence relations, changed dates in unfamiliar formats, attribution changes, or omitted/invented propositions may be missed. The provisional cutoffs can also flag a faithful rewrite. Always compare the rewrite with the source before using it.

The app will not call an output **VERIFIED** until an independent verifier has passed a frozen red-team suite, the human audit sets and freezes thresholds, and the report contains the required evidence. The current synthetic probes meet numeric targets on only 12 mutation classes and 7 faithful examples, which is too small for calibration.

## Voice in the current app

The app sends up to ten supplied samples as style references and applies a selected prompt intensity. It has no evidence-linked Dossier extraction, rhetorical-role retrieval, multiple-candidate ranking, or measured voice-strength score. Intensity changes prompt wording; it is not a calibrated amount of style transfer. The app does not promise a one-to-one replica and does not offer a “write like [real person]” feature.

The research harness measures held-out-reference style similarity on public data. Those results are exploratory, topic-sensitive, and not proof of personal voice fidelity. Short blog results are a proxy for long nonfiction; long-form results are reported separately.

# How Voicebench judges meaning and voice

## Meaning in the current app

For each generated section, the app asks the same pinned local language model to compare source and rewrite. Deterministic checks compare URLs, numbers, number/unit pairs, quoted text, code, negation words, modal markers, and quantifier words. A reported difference yields **FLAGGED**. A clean or unavailable self-review yields **UNVERIFIED** because the reviewer is not independent or calibrated.

This is a review aid, not a guarantee. The current checks do not reliably detect entity substitutions, changed dates in every format, causal reversals, omitted propositions, invented claims, changed attribution, or all paraphrased changes. They can also flag a faithful rewrite when literal wording changes. Always compare the rewrite with the source before using it.

The app will not call an output **VERIFIED** until an independent verifier has passed a frozen red-team suite and the report contains the required evidence. The current synthetic probe is below its proposed targets.

## Voice in the current app

The app sends up to ten supplied samples as style references and applies a selected prompt intensity. It has no evidence-linked Dossier extraction, rhetorical-role retrieval, multiple-candidate ranking, or measured voice-strength score. Intensity changes prompt wording; it is not a calibrated amount of style transfer. The app does not promise a one-to-one replica and does not offer a “write like [real person]” feature.

The research harness measures held-out-reference style similarity on public data. Those results are exploratory, topic-sensitive, and not proof of personal voice fidelity. Short blog results are a proxy for long nonfiction; long-form results are reported separately.

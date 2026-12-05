# M0 development-set human audit

This audit is the human calibration step for proposition precision/recall thresholds. It uses only the 20-author development split. The held-out test split stays locked until annotations are returned, a dated threshold amendment is recorded, and the evaluation protocol is frozen.

## What to annotate

For each anonymized item, compare the rewrite against its source. Treat each independently assertable fact, event, relation, recommendation, and qualifying condition as a proposition. Record proposition paraphrases in the supplied text fields; do not count stylistic changes as semantic changes.

- `exclude_from_calibration`: `yes` only if the source/rewrite is genuinely uninterpretable; otherwise `no`.
- `exclusion_reason`: required when excluding an item; leave blank otherwise.
- `source_propositions`: enumerate propositions in the source, separated by ` | `.
- `preserved_source_proposition_indexes`: one-based indexes of source propositions that remain accurate in the rewrite; enter `none` if none are preserved.
- `rewrite_propositions`: enumerate assertable propositions in the rewrite, separated by ` | `.
- `supported_rewrite_proposition_indexes`: one-based indexes supported by the source; enter `none` if no rewrite propositions are supported. If the rewrite introduces a clearly signaled opinion, label it unsupported only when it is presented as a factual claim.
- `critical_meaning_error`: `yes`, `no`, or `uncertain`. Mark yes for changed negation, number, entity, attribution, time, causal direction, stance, modality, or a lost qualification that changes the practical meaning.
- `critical_error_type` and `notes`: identify the evidence briefly. Keep `uncertain` when the source itself is ambiguous.

After annotation, compute proposition recall as preserved source propositions divided by source proposition count. Compute proposition precision as supported rewrite propositions divided by rewrite proposition count. Exclude an item from threshold calibration only when the source/rewrite is genuinely uninterpretable; document each exclusion. Do not decide numeric pass thresholds before reviewing the full sample.

## Blinding and file handling

The packet generator creates `runs/tier0/human_audit_items.csv` with randomly ordered records and opaque IDs. It also creates `runs/tier0/human_audit_pairs.csv` with left/right randomized pair comparisons for voice preference and meaning preservation, and `runs/tier0/human_audit_key.csv`, which maps IDs to arm, writer, k, and seed. Keep the key closed until annotation is complete. These files contain public-corpus text and generated outputs; they are ignored by git and should remain local. In the pair sheet, judge voice fit against the provided target-voice reference samples; answer `left`, `right`, `tie`, or `neither`, and record confidence from 1 to 5.

The sample covers B outputs across k=1,2,3,5,10 and includes matched A/neutral/wrong-voice examples for a subset of source tasks. This is a calibration sample, not the Tier 1 blind preference study. Tier 1 remains a separate pilot with the user and 5–10 consenting participants.

## Gate before test

Once the completed CSV is returned, run `PYTHONPATH=src .venv/bin/python -m voicebench.audit_summary` to summarize labels; it never sets thresholds. It reports micro and macro proposition rates, descriptive arm/k strata, the overall and per-group critical-error rate excluding uncertain labels, and exclusions. These are human-labeled rates on this audited sample, not verifier calibration by themselves; compare predictions with labels and review disagreements before changing a cutoff. Summarize exclusions, proposition precision/recall, critical-error counts and types, and any annotator uncertainty. Rebaseline provisional cutoffs on this development sample only, add a dated amendment with old/new values and rationale, and freeze the protocol before generating or scoring test outputs. Zero critical meaning errors remains a hard gate. Do not infer a release threshold from the public-style similarity metrics alone.

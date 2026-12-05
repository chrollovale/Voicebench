# M0 development-set human audit (completed)

The returned audit contains complete labels for 32 rewrite items and 12 pairs from the 20-author development split. Its results and limitations are summarized in `M0_PLAN.md`. Keep the returned workbook and row-level labels local and gitignored. The audit informs calibration, but it did not establish release thresholds: verifier disagreements and remaining cutoffs still need review, and the held-out test split stays locked until the protocol is frozen.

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

## Reproducing the audit and gate before test

Preserve the blank canonical CSVs and export annotations to separate local files. The repository audit run uses:

```sh
PYTHONPATH=src .venv/bin/python -m voicebench.audit_summary \
  --items runs/tier0/human_audit_items_human.csv \
  --pairs runs/tier0/human_audit_pairs_human.csv \
  --key runs/tier0/human_audit_key.csv \
  --output runs/tier0/human_audit_results_human.json

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m voicebench.audit_verifier_eval \
  --items runs/tier0/human_audit_items_human.csv \
  --output runs/tier0/human_audit_proposition_verifier.json
```

The first command reports micro and macro human proposition rates, descriptive arm/k strata, critical-error counts and exclusions. The second compares pinned NLI scores on the human-listed propositions at a threshold grid. It does not choose a cutoff. Both results are limited to this development sample; proposition-pair scores from the same item are correlated. Review the saved score curves and false positives/false negatives before changing any threshold. Record the old and new values, rationale, and affected measures in a dated amendment. Freeze the protocol before generating or scoring test outputs. Zero critical meaning errors remains a hard gate. Do not infer a release threshold from public-style similarity metrics alone.

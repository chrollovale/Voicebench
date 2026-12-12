# M1 exact phrase-overlap screen

Updated 2026-12-09. This is a lexical development screen for exact copying from profile samples. It does not detect paraphrase, semantic borrowing, or authorship.

## Method

- Evaluate the public short-text development split at seed 42 for naive few-shot baseline B, retrieval arm E, and Dossier-only control F, across k=1/2/3/5/10.
- Normalize case and punctuation, then search for exact contiguous overlaps of at least eight tokens between each output and its profile samples. Ignore phrases also present in the source passage, so ordinary source carryover is not counted as profile leakage.
- Count writer-level incidence and report 95% Wilson intervals. The denominator contains only valid prose outputs.
- Exclude the same malformed outputs as the style evaluation: E had 10 prompt echoes and 2 structured JSON outputs; F had 4 prompt echoes. No outputs were regenerated.

## Results

| Arm | k | Novel 8+ token matches / valid outputs | Rate | 95% Wilson interval |
|---|---:|---:|---:|---:|
| B naive few-shot | 1 | 3/20 | 15.0% | 5.2%–36.0% |
| B naive few-shot | 2 | 4/20 | 20.0% | 8.1%–41.6% |
| B naive few-shot | 3 | 0/20 | 0.0% | 0.0%–16.1% |
| B naive few-shot | 5 | 1/20 | 5.0% | 0.9%–23.6% |
| B naive few-shot | 10 | 0/20 | 0.0% | 0.0%–16.1% |
| E retrieval | 1 | 0/18 | 0.0% | 0.0%–17.6% |
| E retrieval | 2 | 0/19 | 0.0% | 0.0%–16.8% |
| E retrieval | 3 | 0/15 | 0.0% | 0.0%–20.4% |
| E retrieval | 5 | 0/17 | 0.0% | 0.0%–18.4% |
| E retrieval | 10 | 0/19 | 0.0% | 0.0%–16.8% |
| F Dossier only | 1 | 0/18 | 0.0% | 0.0%–17.6% |
| F Dossier only | 2 | 0/20 | 0.0% | 0.0%–16.1% |
| F Dossier only | 3 | 0/20 | 0.0% | 0.0%–16.1% |
| F Dossier only | 5 | 0/19 | 0.0% | 0.0%–16.8% |
| F Dossier only | 10 | 0/19 | 0.0% | 0.0%–16.8% |

No valid E or F output had an exact novel overlap of eight or more tokens. The Wilson upper bounds remain roughly 16%–20%, so these samples do not establish zero risk. B had matches at k=1, k=2, and k=5; its longest observed contiguous overlap reached 142 tokens. E and F had zero discordant matched pairs among their valid paired writers, but the small sample cannot support an equivalence claim.

## Decision

Keep the exact phrase screen as a regression signal, not a safety guarantee. Retrieval and Dossier-only outputs show no observed exact long-phrase overlap in this pilot, while the naive few-shot baseline shows several copied passages. The 15-pair blind human review packet also asks reviewers to flag this behavior. Do not infer that retrieval is leakage-free or change the product claim from this small short-text sample.

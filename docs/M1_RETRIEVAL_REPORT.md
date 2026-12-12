# M1 rhetorical retrieval pilot

Updated 2026-12-12. The corrected score rerun was completed on 2026-12-09; this update adds post-hoc source-change diagnostics. This is a development-only pilot of the app's topic-blind rhetorical-role retrieval. It uses no locked test data and does not establish product-quality or safety claims.

## Method

- 20 development writers, 100 retrieval-arm generation attempts: one output per writer at k=1/2/3/5/10.
- Before scoring, exclude invalid prose responses. The retrieval arm had 10 prompt-data echoes and 2 structured JSON responses; these 12 outputs were not regenerated. Valid counts by k are 18/19/15/17/19.
- Compare the retrieval arm (E) with baseline A and naive few-shot baseline B on the same writers and seed where outputs are valid.
- Pinned model snapshot `mlx-community/Qwen2.5-1.5B-Instruct-4bit@8b403126fc14f14cfc99bb4cfa72ecbc129ea677`, seed 42, temperature 0.3, and top-p 0.9.
- STAR and StyleDistance are separate evaluators. Scores are unseen-reference pair accuracy with 95% writer-bootstrap intervals. The retrieval arm combines the compact Dossier with retrieved rhetorical-role examples; this pilot does not isolate retrieval's causal effect from the rest of that prompt path.
- Public short-form blog writing is a proxy for long nonfiction, not product-user writing. This pilot does not estimate candidate diversity or human preference.

## Results

Each score is mean unseen-reference pair accuracy with its 95% writer-bootstrap interval. Retrieval scores use only valid prose outputs; A and B use all 20 writers at each k.

| Evaluator | Arm | k=1 | k=2 | k=3 | k=5 | k=10 |
|---|---|---:|---:|---:|---:|---:|
| STAR | A | 0.524 [0.376, 0.671] | 0.524 [0.376, 0.671] | 0.524 [0.376, 0.671] | 0.524 [0.376, 0.671] | 0.524 [0.376, 0.671] |
| STAR | B | 0.603 [0.458, 0.739] | 0.576 [0.442, 0.708] | 0.574 [0.437, 0.705] | 0.595 [0.453, 0.734] | 0.566 [0.424, 0.705] |
| STAR | E retrieval | 0.553 [0.406, 0.699] | 0.565 [0.429, 0.701] | 0.582 [0.418, 0.747] | 0.560 [0.424, 0.694] | 0.524 [0.380, 0.665] |
| StyleDistance | A | 0.495 [0.350, 0.637] | 0.495 [0.350, 0.637] | 0.495 [0.350, 0.637] | 0.495 [0.350, 0.637] | 0.495 [0.350, 0.637] |
| StyleDistance | B | 0.484 [0.337, 0.632] | 0.505 [0.358, 0.650] | 0.487 [0.347, 0.624] | 0.461 [0.326, 0.597] | 0.455 [0.321, 0.592] |
| StyleDistance | E retrieval | 0.491 [0.330, 0.652] | 0.501 [0.349, 0.654] | 0.484 [0.323, 0.653] | 0.461 [0.303, 0.625] | 0.443 [0.291, 0.596] |

The sample size for E by k is 18/19/15/17/19. STAR is mixed: retrieval is below B at k=1/2/10 and above B at k=3/5, with broad overlapping intervals. StyleDistance is near B at k=1/2/3, then lower at k=5/10. The paired comparison with the matched Dossier-only control is in [M1_DOSSIER_CONTROL_REPORT.md](M1_DOSSIER_CONTROL_REPORT.md). The pilot does not support a consistent quality-improvement claim.

An exploratory post-hoc audit found token-identical-to-source E outputs in 10/18, 8/19, 5/15, 8/17, and 9/19 valid cases at k=1/2/3/5/10. Many other outputs were also very close to the source. This suggests the current prompt path often preserves the original wording without meaningfully applying target voice; this lexical diagnostic is not a preregistered style or meaning metric.

The E and F arms themselves returned exactly identical trimmed text in 13/18, 10/19, 8/15, 8/17, and 7/18 paired cases at k=1/2/3/5/10. This reinforces that retrieval often has no observable effect at the pinned settings; see the matched-control report for normalized token comparisons.

## Output validity and latency

The validator now excludes whole JSON objects/arrays, malformed JSON-shaped responses, and known prompt echoes before metrics or human-packet selection. It excludes rather than retries, so the reported valid n reflects the actual attempt yield.

Mean retrieval generation latency on valid outputs was 8.25/8.83/8.97/9.31/10.14 seconds at k=1/2/3/5/10; p95 was 14.18/14.14/13.44/15.27/16.56 seconds. Baseline B mean latency was 4.00/4.54/4.21/4.91/6.86 seconds and p95 was 7.11/8.97/6.02/7.08/9.03 seconds. This is local short-source generation latency, not end-to-end long-document latency.

The retrieval prompts averaged 3,457/3,696/3,919/4,081/4,268 tokens by k; the largest preflight prompt was 6,716 of 8,192 tokens. The Dossier-only matched control averaged 3,372/3,525/3,640/3,715/3,891 prompt tokens and peaked at 6,334. The app makes no remote model call for role retrieval.

## Decision

Keep the retrieval implementation experimental. It uses topic-blind surface-style vectors, diversifies by source cluster, adds no model calls, and stores only content-free retrieval IDs in traces. The matched Dossier-only control and exact phrase-overlap screen are complete; a 15-pair blind human review packet is prepared locally. Wait for that human review before making a retrieval-quality claim or proceeding to a larger study. Do not use or tune against the already-opened M0 test split.

# M1 Dossier-only control

Updated 2026-12-12. The corrected score rerun was completed on 2026-12-09; this update adds a post-hoc source-change diagnostic. This development comparison isolates the extra rhetorical-role examples from the compact style Dossier. It is not a product-quality or safety evaluation.

## Method

- 20 short-text development writers; 100 generation attempts in each of arms E (retrieval) and F (Dossier only), one attempt per writer at k=1/2/3/5/10.
- The same pinned model snapshot, seed 42, temperature 0.3, and top-p 0.9 were used in E and F. The snapshot is `mlx-community/Qwen2.5-1.5B-Instruct-4bit@8b403126fc14f14cfc99bb4cfa72ecbc129ea677`.
- F uses the same evidence-linked Dossier but includes neither raw profile excerpts nor role-retrieved excerpts. E adds role-matched excerpts. The Dossier is constructed from the k profile samples in both arms.
- Exclude prompt echoes and structured JSON outputs before computing style metrics. E excludes 10 prompt echoes and 2 structured outputs; F excludes 4 prompt echoes. No attempts were regenerated. Valid E/F writer counts by k are 18/18, 19/20, 15/20, 17/19, and 19/19.
- Keep valid identical E/F responses in the paired analysis and blind packet. Paired E/F writer counts are 18/19/15/17/18; `n B/F/E` below reports each arm's individual valid n.
- Scores are unseen-reference pair accuracy against held-out references and distractor writers. Mean scores use 95% writer-bootstrap intervals. E−F differences are paired by writer and use the same 10,000-draw bootstrap procedure. The ten exploratory comparisons have no multiplicity correction.
- The public blog corpus is short-form. It is a proxy for long nonfiction, not product-user writing. No locked test data were used.

## Results

Each score cell is mean unseen-reference pair accuracy with a 95% writer-bootstrap interval. `E−F` is the paired retrieval-minus-Dossier-only difference with a 95% interval. The `n B/F/E` column reports valid writers for each arm.

| Evaluator | k | n B/F/E | B few-shot | F Dossier only | E retrieval | E−F paired |
|---|---:|---:|---:|---:|---:|---:|
| STAR | 1 | 20/18/18 | 0.603 [0.458, 0.739] | 0.564 [0.421, 0.705] | 0.553 [0.406, 0.699] | −0.012 [−0.032, +0.000] |
| STAR | 2 | 20/20/19 | 0.576 [0.442, 0.708] | 0.537 [0.405, 0.666] | 0.565 [0.429, 0.701] | +0.017 [+0.003, +0.033] |
| STAR | 3 | 20/20/15 | 0.574 [0.437, 0.705] | 0.529 [0.395, 0.663] | 0.582 [0.418, 0.747] | +0.007 [−0.025, +0.039] |
| STAR | 5 | 20/19/17 | 0.595 [0.453, 0.734] | 0.537 [0.396, 0.679] | 0.560 [0.424, 0.694] | +0.025 [+0.009, +0.043] |
| STAR | 10 | 20/19/19 | 0.566 [0.424, 0.705] | 0.546 [0.402, 0.690] | 0.524 [0.380, 0.665] | +0.029 [+0.000, +0.064] |
| StyleDistance | 1 | 20/18/18 | 0.484 [0.337, 0.632] | 0.474 [0.325, 0.626] | 0.491 [0.330, 0.652] | +0.018 [−0.032, +0.091] |
| StyleDistance | 2 | 20/20/19 | 0.505 [0.358, 0.650] | 0.461 [0.326, 0.597] | 0.501 [0.349, 0.654] | +0.033 [−0.008, +0.100] |
| StyleDistance | 3 | 20/20/15 | 0.487 [0.347, 0.624] | 0.479 [0.337, 0.621] | 0.484 [0.323, 0.653] | −0.007 [−0.067, +0.049] |
| StyleDistance | 5 | 20/19/17 | 0.461 [0.326, 0.597] | 0.488 [0.332, 0.640] | 0.461 [0.303, 0.625] | +0.000 [−0.046, +0.040] |
| StyleDistance | 10 | 20/19/19 | 0.455 [0.321, 0.592] | 0.482 [0.327, 0.637] | 0.443 [0.291, 0.596] | −0.012 [−0.091, +0.064] |

STAR's paired E−F interval is above zero at k=2 and k=5; it touches zero at k=10. The intervals cross zero at k=1 and k=3. All StyleDistance paired intervals include zero. The two evaluators do not show a consistent retrieval benefit. With only 20 writers, output exclusions, and ten exploratory comparisons without a multiplicity adjustment, keep retrieval experimental and make no quality-improvement claim.

## Exploratory source-change audit

This post-hoc audit lowercases each text, extracts word tokens, and computes `difflib.SequenceMatcher` similarity with `autojunk=False`. It is not a preregistered style or meaning metric.

| Arm | k=1 | k=2 | k=3 | k=5 | k=10 |
|---|---:|---:|---:|---:|---:|
| E/F raw outputs exactly identical | 13/18 | 10/19 | 8/15 | 8/17 | 7/18 |
| E/F same normalized token sequence | 15/18 | 12/19 | 11/15 | 12/17 | 10/18 |
| E token-identical to source | 10/18 | 8/19 | 5/15 | 8/17 | 9/19 |
| E mean token similarity | 0.988 | 0.968 | 0.948 | 0.966 | 0.942 |
| E median token similarity | 1.000 | 0.990 | 0.982 | 0.996 | 0.996 |
| F token-identical to source | 9/18 | 10/20 | 9/20 | 9/19 | 10/19 |
| F mean token similarity | 0.988 | 0.983 | 0.978 | 0.977 | 0.973 |
| F median token similarity | 0.998 | 0.996 | 0.991 | 0.990 | 1.000 |

Many E/F outputs make little or no lexical change from the source. This is a serious style-transfer limitation, not evidence of meaning preservation quality. The blind packet retains these valid identical outputs so reviewers can mark no difference. Investigate prompt-following and rewrite strength before claiming the product meaningfully adapts a source to a target voice.

The seeded blind packet contains 12 exactly identical E/F pairs out of 15; this is retained as a no-difference outcome rather than filtering it away. Across all valid paired attempts, E and F returned byte-identical trimmed text in 46/87 cases, and the normalized word sequences matched in 60/87. These post-hoc counts explain why many human ratings may be ties; they are descriptive, not preregistered acceptance metrics.

## Prompt size and latency

The maximum prompt passed preflight for all 20 writer/k combinations in each arm: E peaked at 6,716/8,192 tokens and F at 6,334/8,192. Mean prompt tokens for E at k=1/2/3/5/10 were 3,457/3,696/3,919/4,081/4,268; F was 3,372/3,525/3,640/3,715/3,891.

Mean generation latency for valid outputs in E was 8.25/8.83/8.97/9.31/10.14 seconds; F was 7.91/8.48/8.56/8.54/8.78 seconds. Valid-output p95 latency for E was 14.18/14.14/13.44/15.27/16.56 seconds and for F was 12.17/13.51/14.12/12.49/12.62 seconds. Retrieval adds prompt work and tends to cost more local latency. These short-source measurements do not represent end-to-end long-document latency. One generation per writer cannot estimate candidate diversity.

## Decision

Keep role retrieval behind an experimental path. The Dossier-only control closes the initial attribution gap but does not show a consistent gain across evaluators. The exact phrase-overlap screen is documented in [M1_PHRASE_BLEED_REPORT.md](M1_PHRASE_BLEED_REPORT.md), and a balanced 15-pair blind human review packet is ready locally. Wait for human review before any larger preference study or product claim. Do not tune on the held-out M0 test split.

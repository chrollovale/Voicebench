# M1 rhetorical retrieval pilot

Updated 2026-12-07. This is a development-only pilot of the app's topic-blind rhetorical-role retrieval. It does not use the locked test split and does not establish app-quality or safety claims.

## Method

- 20 development writers, 100 retrieval-arm outputs: one output for each writer at k=1/2/3/5/10.
- Paired comparison against baseline A and baseline B outputs from the same 20 writers and seed 42.
- Pinned model snapshot `mlx-community/Qwen2.5-1.5B-Instruct-4bit@8b403126fc14f14cfc99bb4cfa72ecbc129ea677`, temperature 0.3, top-p 0.9.
- STAR and StyleDistance remain separate style evaluators. Scores are unseen-reference pair accuracy with 95% writer-bootstrap intervals.
- The new arm includes the app's transient Dossier, compact evidence view, and retrieved rhetorical-role examples. This measures the combined prompt path against the simpler A/B baselines, not the isolated causal effect of retrieval.
- The run is one seed and 20 writers; it does not estimate candidate diversity or human preference. The public blog corpus remains a proxy, not product user writing.

## Results

| Evaluator | Arm | k=1 | k=2 | k=3 | k=5 | k=10 |
|---|---|---:|---:|---:|---:|---:|
| STAR | A | 0.524 [0.376, 0.671] | 0.524 [0.376, 0.671] | 0.524 [0.376, 0.671] | 0.524 [0.376, 0.671] | 0.524 [0.376, 0.671] |
| STAR | B | 0.603 [0.458, 0.739] | 0.576 [0.442, 0.708] | 0.574 [0.437, 0.705] | 0.595 [0.453, 0.734] | 0.566 [0.424, 0.705] |
| STAR | Retrieval | 0.566 [0.429, 0.697] | 0.563 [0.434, 0.689] | 0.618 [0.474, 0.753] | 0.539 [0.418, 0.661] | 0.547 [0.405, 0.687] |
| StyleDistance | A | 0.495 [0.350, 0.637] | 0.495 [0.350, 0.637] | 0.495 [0.350, 0.637] | 0.495 [0.350, 0.637] | 0.495 [0.350, 0.637] |
| StyleDistance | B | 0.484 [0.337, 0.632] | 0.505 [0.358, 0.650] | 0.487 [0.347, 0.624] | 0.461 [0.326, 0.597] | 0.455 [0.321, 0.592] |
| StyleDistance | Retrieval | 0.497 [0.353, 0.642] | 0.511 [0.368, 0.655] | 0.497 [0.361, 0.637] | 0.500 [0.358, 0.645] | 0.434 [0.289, 0.582] |

The retrieval arm does not show a consistent lift across evaluators or k. STAR favors retrieval at k=3, but intervals overlap; at k=1 and k=2 its point scores are below B. StyleDistance is close to B through k=5 and lower at k=10, with wide, overlapping intervals. Treat this as inconclusive development evidence. Do not use it to claim that retrieval improves voice quality.

The mean prompt length was 3,457/3,696/3,919/4,081/4,268 tokens at k=1/2/3/5/10; the maximum prompt across all writer/k cases was 6,716 tokens, under the 8,192-token cap. Retrieval-arm generation p95 was 15.74/15.08/15.38/17.00/16.52 seconds at k=1/2/3/5/10. Baseline B p95 for the same seed was 7.11/8.97/6.02/7.08/9.03 seconds. This prompt path costs more local latency; the app has no remote-call cost. These are short-source generation timings, not end-to-end long-document latency.

## Decision

Keep the retrieval implementation experimental. It is connected to full and Minimal-Edit prompts, uses topic-blind fixed surface-style vectors, diversifies by source cluster, adds no model calls, and stores only content-free retrieval IDs in traces. The low-k evidence does not justify presenting retrieval as a quality improvement. Before making it a default personalization claim, compare a Dossier-only control, collect a small blinded human preference/relevance audit, and measure phrase bleed. Do not use or tune against the already-opened M0 test split.

The prompts use a compact Dossier view to stay within context limits; the complete evidence-linked Dossier stays in memory. A preflight pass checks all prompts before generation. Embedding/evaluation cache writes are incremental and report progress.

# Decision log

## 2026-12-03 — Amendment 001: M0 approval

- M0 is approved. Start with the ≤3-day walking skeleton: A/B end-to-end on about 20 authors, one pinned model, pinned sampling settings/seeds, separate calls, and cached outputs.
- Code-mixing is a real use case. Keep language-agnostic schema support and include the small post-M2 pilot.
- Replace the fixed quirk recurrence policy with a k-dependent policy and three-way ablation: fixed rule, k-dependent policy, no quirks. At k≤3, tentative traits are soft, reduced-rate, and role-matched. Chunks from one sample count only as discounted pseudo-independent evidence.
- Report interval width (sharpness) and coverage for quirk calibration.
- Add a separate ≥800-word long-form stratum. Short online/Reddit-style results are only a proxy for long nonfiction; report strata separately.
- Add TinyStyler public weights as a chunked external reference on short texts only.
- Add named Minimal-Edit Mode and Intensity Dial; include other-writer, AI-generated, and genuine author-rough-draft source slices. Do not fabricate a public proxy for the author-rough-draft slice; collect it from consenting Tier 1/2 writers.
- Generate candidates through separate calls that vary strategy, intensity, and seed; report diversity. Do local embedding retrieval where feasible. Revised per-rewrite budget: 4 normal model calls, 5 maximum; local role retrieval adds no model call.
- Treat all numerical thresholds as provisional. Re-baseline on dev, log dated amendments, human-audit a sample before setting proposition precision/recall gates, then freeze before test. Zero critical meaning errors is a hard gate.
- Code-mixing pilot: included by user confirmation.
- Consent is a recorded attestation, not verified proof. UI wording must state that plainly.
- Reference IDs are recorded in `REFERENCES.md`; SeenRef remains an unverified venue lead and does not drive design.

## 2026-12-03 — Amendment 002: M0 implementation choices

- The approved code-mixing pilot is included after M2; the Dossier schema records language, script, transliteration, and code-mixing pairs without tying the schema to English.
- Use the pinned MLX Qwen2.5-1.5B-Instruct 4-bit snapshot for the local baseline harness, with exact revision, temperature 0.3, top-p 0.9, and seeds 17/23/42. Cache every individual output. Baseline B is only modestly above chance in the first 20-writer skeleton; it is a weak floor, not evidence of successful personal-voice transfer.
- Use the pinned Blog Authorship Corpus mirror for evaluation only. It is an old web-blog proxy, not the product's consented profile pool. Its upstream distribution has non-commercial research terms; do not redistribute or train a product model from it without rights review.
- Keep a fixed author split and held-out references across k. Short and ≥800-word strata stay separate. Long-form target writers are disjoint from the short Tier 0 target split; long-form source writers are also separate.
- STEB reports no universal style-embedding winner. Pin StyleDistance for candidate reranking and STAR for final evaluation as distinct models; evaluate against unseen references and topic-swap slices. STAR's model card has no declared license, so it remains local evaluation-only pending rights clarification.
- TinyStyler remains a short-text-only external baseline. Its runtime feasibility on an 8 GB unified-memory machine must be assessed before downloading/loading its full checkpoints.
- Thresholds remain provisional. Do not score the locked test set until M0 development thresholds are rebased from human audit and frozen.
- Research/evaluation remains Python through M0–M3; plan a Rust/macOS shell around a local API after research signal is established.

## 2026-12-03 — M0 development run record (no threshold amendment)

- Corrected-split dev generation, paired controls, pinned-model AI sources, five-writer long-form stratum, STAR/StyleDistance scoring, and the TinyStyler short-text reference run are cached. Detailed counts and confidence intervals are in `M0_PLAN.md`.
- Results are mixed and development-only: STAR shows a modest prompt-only k=1 lift with overlapping intervals; StyleDistance does not confirm it; wrong-voice outputs are near chance. Long-form outputs sometimes collapse. TinyStyler has a stronger style score but much shorter outputs.
- No proposition precision/recall thresholds are set or changed here. The 32-item blinded rewrite audit and 12 pair comparisons must be annotated first; only then may a dated threshold amendment be written and the locked 200-writer test split opened.
- TinyStyler ran from its pinned public checkpoint using CPU memory mapping. Style-Embedding has no declared model-card license; use remains local research evaluation pending rights review.

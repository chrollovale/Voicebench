# Product

<!-- impeccable:product-schema 1 -->

## Platform

macOS native (Rust/egui app shell with a local Python/MLX worker)

## Users

Writers on Apple Silicon Macs who want to reshape a draft using samples from their own writing, explicitly consented writing, or a fictional voice.

## Product Purpose

Voicebench accepts 3–10 writing samples and an article or draft, then produces a rewritten draft guided by those samples. Success means the result is useful to the writer while keeping the source's facts and intended meaning available for human review.

## Positioning

A local-first, consent-scoped writing assistant. Samples provide style evidence; the source draft provides content. The product does not offer a “write like [real person]” target.

## Operating Context

One person works in a native macOS window: choose the profile scope, attest, paste sample blocks separated by `--- SAMPLE ---`, paste a draft, choose prompt intensity, run a rewrite, review the result, and copy it.

## Capabilities and Constraints

- Approved profile scopes are the user's own writing, explicitly consented writing, and fictional voices. Public dataset authors are for evaluation only.
- English is the evaluation and app baseline. Code-mixing is a real use case, with a small pilot planned after M2.
- Rewrites run with a pinned local MLX model. Article text, samples, and generated output stay in memory; the app records a local consent attestation plus content-free run metadata (settings, seed, counts, status, and latency).
- Consent is a recorded attestation, not verified proof.
- Intensity changes the prompt wording, but it is not a measured style-strength guarantee. Minimal-Edit, sample-context offsets, and edit-learning controls are hidden until their engine behavior exists. Each section receives a same-model second-pass review, an independent local DeBERTa NLI signal, deterministic meaning heuristics, and literal protected-span checks. The independent model is not calibrated on human-reviewed Voicebench examples. Output status is FLAGGED or UNVERIFIED; this build cannot return VERIFIED. People must review every result.
- The current app bundle relies on the project's Python environment and local model cache; it is not a portable installer.

## Evidence on Hand

The implementation is in `app/src/main.rs` and `src/voicebench/local_worker.py`; the meaning-review prompt is versioned at `prompts/meaning_check_v1.txt`. The transient surface-style Dossier and heuristic source ledger are implemented in `style_dossier.py` and `content_ledger.py`. Independent NLI review uses a pinned local DeBERTa checkpoint. The local API is semver `1.0.0`, with types generated from `schemas/`. The research and evaluation harness is documented in `README.md` and `docs/PHASE3_SPEC.md`. Do not invent user testimonials, performance claims, or meaning-preservation guarantees.

## Product Principles

- Keep permission scope visible and require an explicit attestation.
- Keep writing samples separate from draft content.
- Process writing locally and disclose the local consent record.
- Make experimental controls and model status clear.
- Preserve a human review step for every output.

## Brand Commitments

- The macOS studio uses an airy sidebar and spacious writing surfaces, taking the user's references as its layout cue.
- Keep the interface on a quiet graphite-and-paper neutral palette, with one muted plum accent for selection and the primary action.
- Let the samples, source draft, and rewritten draft carry the visual emphasis. Avoid decorative gradients, glows, and filler imagery.
- Use plain sentence-case labels and keep consent, local processing, and review limits easy to find.

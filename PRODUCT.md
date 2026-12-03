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

One person works in a native macOS window: choose the profile scope, attest, paste sample blocks separated by `--- SAMPLE ---`, paste a draft, choose rewrite intensity and minimal-edit guidance, run a rewrite, review the result, and copy it.

## Capabilities and Constraints

- Approved profile scopes are the user's own writing, explicitly consented writing, and fictional voices. Public dataset authors are for evaluation only.
- English is the evaluation and app baseline. Code-mixing is a real use case, with a small pilot planned after M2.
- Rewrites run with a pinned local MLX model. Article text, samples, and generated output stay in memory; the app records a local consent attestation with timestamp and scope.
- Consent is a recorded attestation, not verified proof.
- Intensity and minimal-edit mode guide the prompt. Each generated section now gets a same-model second-pass meaning check; it is not an independent verifier or a guarantee, and people must review every result. Sentence-level edit classification remains unimplemented.
- The current app bundle relies on the project's Python environment and local model cache; it is not a portable installer.

## Evidence on Hand

The implementation is in `app/src/main.rs` and `src/voicebench/local_worker.py`; the meaning-check prompt is versioned at `prompts/meaning_check_v1.txt`. The research and evaluation harness is documented in `README.md` and `docs/PHASE3_SPEC.md`. Do not invent user testimonials, performance claims, or meaning-preservation guarantees.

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

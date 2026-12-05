# Security

## Current protections

- Rewrite inference is local after the pinned model is available. First-time setup may contact Hugging Face to fetch pinned model files and package indexes; writing samples and drafts are not sent to those services by the app worker.
- Samples and source text are encoded as JSON string values in prompts and are described to the model as untrusted data.
- The worker bounds request frames, sample count and length, combined profile length, source length, and source tokens.
- The app and worker use a local child-process JSON Lines channel with versioned structural types and reject unknown fields.
- User text is not written to the run trace. Worker errors are mapped to stable codes and plain-language messages.

## Limits

Prompt injection is not solved by JSON encoding. A model may still follow hostile instructions embedded in a sample or draft; the adversarial tests currently check the data boundary, not a model-level resistance rate. The meaning reviewer uses the same model that generated the text and is correlated with it. The deterministic guard misses entities, causal reversals, dropped propositions, and added claims. No result is VERIFIED.

Application Support files are local but not encrypted. Permission changes are best-effort. There is no secure-delete guarantee, encrypted export, telemetry bundle, crash-report scrubber, dependency vulnerability CI, SBOM, notarization, or signed updater. The local API has no authentication because the current worker is a child process, not an exposed network service.

## Reporting a vulnerability

Do not file a public issue containing an exploit or user writing. Until a private security contact is configured, use GitHub's private vulnerability reporting for the repository if it is enabled; otherwise contact the maintainers through a private channel already known to you. Include a minimal reproduction with synthetic text and avoid sending samples or drafts.

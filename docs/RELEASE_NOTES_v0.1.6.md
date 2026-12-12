# Voicebench v0.1.6

macOS app build 7 for Apple Silicon and macOS 14 or later.

## Included

- Separate profile-sample and source-draft inputs, with clipboard paste support.
- Scrollable sample-entry flow and recorded scope attestation for own, consented, or fictional voices.
- Local MLX generation with the pinned Qwen model, a prompt-intensity control, and copy/save actions.
- Local meaning-review signals, sentence-level evidence, and source fallback when a critical check fails.
- The experimental evidence-linked Dossier and rhetorical-role retrieval path.

## Setup and limits

This is an ad-hoc-signed, non-notarized development app shell, not a standalone installer. It requires the Voicebench source checkout, Python 3.12 environment, and pinned local models described in the [README](../README.md). Review every result: voice transfer and meaning checks are experimental, and the app never reports a rewrite as verified.

Build the bundle with `./scripts/package_macos.sh`. The released archive contains the app shell only; it does not contain research data, model weights, or user samples.

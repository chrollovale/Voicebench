# Privacy

## Data flow

| Data | Current handling |
|---|---|
| Writing samples and draft | Held in app/worker memory for the rewrite; not included in traces or the consent record. |
| Generated rewrite | Returned to the app and held in memory; not persisted by the worker. |
| Consent attestation | Appends scope, sample count, timestamp, disclosure version, and `proof_verified: false` to local Application Support. It is not proof of ownership or consent. |
| Run trace | Stores run/request IDs, word/sample/chunk/call/token counts, content-free rhetorical retrieval IDs, model and prompt/verifier versions, outcome, seed, and latency. It stores no writing text or excerpts. |
| Model and dependencies | The pinned Qwen rewrite model and DeBERTa meaning-review model, plus software dependencies, may be downloaded from their configured public registries during setup. Rewrite content is not part of those downloads. |

There is no telemetry by default and no hosted inference provider in this build. The app's model bundle is workspace-relative and first-time setup requires network access unless both model snapshots and software dependencies are already cached. Rewrite and verifier inference run locally; writing content is not sent to the model registry.

## Storage and deletion

Attestations and traces are stored under `~/Library/Application Support/Voicebench/`. The trace store uses a reversible versioned migration and attempts restrictive file permissions. The files are not encrypted, and permission changes can fail. There is no in-app delete/export/import flow or secure-delete guarantee in the current prototype. Users can close the app to clear in-memory writing, but operating-system memory behavior is outside the app's control.

The consent screen must say: “This is a recorded attestation, not verified proof of ownership or consent.” Scope is limited to a user's own writing, explicitly consented writing, or fictional voices. There are no real-person presets.

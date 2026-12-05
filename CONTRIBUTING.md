# Contributing

Voicebench includes a research harness and an experimental macOS application. Keep evaluation code and product code separate, and never change a locked split, evaluator, or threshold to improve a result.

## Local checks

Use Python 3.12 and the checked-in lock file for the research/runtime environment. From the repository root:

```bash
.venv/bin/python scripts/generate_contract_types.py --check
cargo fmt --manifest-path app/Cargo.toml --check
cargo test --manifest-path app/Cargo.toml
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

The pinned-model end-to-end check may fetch the pinned model if it is not cached and runs a fictional-voice example in a temporary Application Support directory:

```bash
PYTHONPATH=src .venv/bin/python scripts/smoke_app_worker.py
```

The diagnostic mutation probe is deliberately not a green release gate:

```bash
PYTHONPATH=src .venv/bin/python scripts/meaning_red_team.py
```

## Contract changes

Edit the JSON Schema first, regenerate both language bindings, and add tests for validation and behavior. Keep app and worker protocol changes coordinated. Storage changes require an upgrade test, rollback test, and backup/restore behavior before migration code ships. Do not include writing text in traces, test logs, screenshots, or fixtures unless the fixture is synthetic and explicitly committed for that purpose.

## Evaluation changes

Do not open the locked 200-writer test split before the human-audited proposition thresholds and protocol are frozen. Record any approved dev-threshold amendment in `docs/DECISION_LOG.md` before scoring test data. Report short and long-form strata separately; blog-post results are proxy evidence for long nonfiction. Do not treat public evaluation authors as product targets.

## Pull requests

Describe the defect or metric addressed, the behavior change, tests run, and any remaining limitation. Update the changelog and the relevant architecture, privacy, security, or evaluation documentation. Do not commit model weights, source corpus text, cached outputs, user writing, credentials, or generated local audit keys.

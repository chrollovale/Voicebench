# Restore Voicebench after a Mac reset

Updated 2026-12-12. The public and private GitHub repositories are the source of truth for code and research decisions:

- Public: [chrollovale/Voicebench](https://github.com/chrollovale/Voicebench)
- Private backup: [chrollovale/Voicebench-private](https://github.com/chrollovale/Voicebench-private)
- Restore the `main` branch after it is updated from this working branch.

## What is preserved

The repositories contain the Rust/macOS app, Python research harness, schemas, prompt templates, pinned experiment configurations, tests, aggregate research reports, and this recovery guide. The latest M1 evaluation output validator and phrase-overlap evaluator are source files. The human review packet builder is `scripts/build_m1_review_packet.mjs`. The app shell is available in the [v0.1.6 public release](https://github.com/chrollovale/Voicebench/releases/tag/v0.1.6) and its [private backup release](https://github.com/chrollovale/Voicebench-private/releases/tag/v0.1.6); both still require the checkout, Python environment, and local model cache.

## What is deliberately not uploaded

`runs/`, `data/`, `hf_cache/`, and `outputs/` are local-only and ignored by Git. The Blog Authorship Corpus is marked research-only/non-commercial in the project rights review; the repository explicitly says not to redistribute its text. Run outputs and the M1 review workbook contain passages from that corpus, so they are not placed in either GitHub repository. Model, dataset, and evaluator snapshots are pinned and can be downloaded again. The M1 workbook and its private arm-mapping key can be regenerated from the pinned dev run after restoring the environment.

Do not re-run or tune against the already-scored M0 test split. Its protocol is frozen and the aggregate findings are in `docs/M0_PLAN.md`; new development work uses the dev split.

## Recreate the development environment

Use an Apple Silicon Mac with Python 3.12, Xcode Command Line Tools, and stable Rust. Clone either repository and install the Python project:

```bash
gh auth login
gh repo clone chrollovale/Voicebench
cd Voicebench
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e .
```

Run the checks and rebuild the app bundle:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
cargo test --manifest-path app/Cargo.toml
./scripts/package_macos.sh
open dist/Voicebench.app
```

The app uses the local checkout, `.venv`, and pinned model cache; it is a development bundle, not a standalone installer. The first run downloads pinned model files. Their exact repositories and revisions are recorded in `configs/tier0.json`, `configs/walking_skeleton.json`, and the release/rights notes in `README.md` and `docs/DECISIONS_REQUIRED.md`.

## Recreate the development-only M1 review

Only do this when a fresh M1 dev run is needed. The original raw outputs and workbook are local-only; the corrected aggregate results are preserved in `docs/M1_RETRIEVAL_REPORT.md`, `docs/M1_DOSSIER_CONTROL_REPORT.md`, and `docs/M1_PHRASE_BLEED_REPORT.md`.

```bash
PYTHONPATH=src .venv/bin/python -m voicebench.tier0_runner --split dev
PYTHONPATH=src .venv/bin/python -m voicebench.tier0_retrieval_runner
PYTHONPATH=src .venv/bin/python -m voicebench.tier0_retrieval_runner --dossier-only
PYTHONPATH=src .venv/bin/python -m voicebench.style_eval --split dev --evaluator star --retrieval-experiment
PYTHONPATH=src .venv/bin/python -m voicebench.style_eval --split dev --evaluator styledistance --retrieval-experiment
PYTHONPATH=src .venv/bin/python -m voicebench.phrase_bleed --split dev
```

To regenerate the blind workbook, use Codex's bundled spreadsheet runtime. From the repository root, link its Node modules and run the builder:

```bash
ln -s "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules" node_modules
"$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node" scripts/build_m1_review_packet.mjs
```

The workbook is written under ignored `outputs/`; the answer key is written under ignored `runs/tier0/`. Do not share the key with reviewers. The packet uses public short-form blog text, a proxy for long nonfiction, and retains valid identical outputs so they can be rated as no difference.

## Current research state and next work

- M0's one authorized held-out evaluation is complete. Its aggregate metrics are documented; the human proposition precision/recall and zero-critical-error gates are not passed. Never tune from the held-out test outputs.
- M1 compares naive few-shot, Dossier-only, and rhetorical-role retrieval on 20 dev writers. Malformed prompt echoes and JSON-shaped responses are excluded from metrics; their attempts are recorded, not regenerated.
- Retrieval remains experimental. The STAR and StyleDistance comparisons are mixed. Exact eight-token novel phrase overlap was found in some baseline B outputs and no valid E/F outputs, with wide confidence intervals.
- A post-hoc source-change audit found many E/F generations token-identical or very close to their source, and 46/87 paired outputs were exactly identical between the two arms. Investigate the prompt's rewrite strength on dev data before claiming that the app meaningfully shifts a draft into its target voice.
- Next gates: review the M1 blind packet with human raters; fix and re-evaluate style transformation on dev; complete retrieval and k-dependent quirk ablations; then proceed through the approved human tiers only if results show signal. Code-mixing pilot remains planned after M2.

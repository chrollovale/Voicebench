# Voicebench UI redesign

## Direction

- **Product:** A local-first writing studio that reshapes a draft with 3–10 authorized writing samples.
- **Character:** Calm, precise, and warm.
- **World:** An author's desk, translated into paper neutrals, graphite text, and one plum editorial accent.
- **Moments:** The separate sample, source, and result surfaces are the visual focus; this editor does not need decorative imagery.
- **Signature:** A visible sample count keeps style evidence distinct from the source text.

The layout keeps the roomy macOS sidebar and soft surfaces from the user's references. The chrome stays neutral so the writing itself leads.

## Audit findings

- The earlier canvas used a violet-to-blue wash, and the scope and intensity controls inherited a bright cyan selection color.
- The sample, source, and consent surfaces each used a different color tint, so several areas competed for attention.
- All-caps micro-labels, small captions, and faint editor hints made the screen harder to scan.
- Model readiness appeared twice, and the original headline implied stronger meaning preservation than the app verifies.
- Main content ran to the right edge at the shipped window size, clipping the status and primary action.
- The disabled rewrite button used pale text on a pale accent fill.

## Changes by pass

1. **Spacing:** Brought the sidebar and card padding onto a consistent rhythm, aligned the paired editors, and added page gutters.
2. **Color:** Replaced the broad hue wash and separate pastel panels with neutral surfaces, quiet hairlines, and a single plum accent. Loading and error states use semantic colors.
3. **Icons:** Removed the generic circular letter mark; the wordmark and text navigation carry the shell without decorative icons.
4. **Copy:** Replaced the meaning-preservation promise with clear roles for samples and source text, and kept the attestation and review disclosure explicit.
5. **Type:** Replaced uppercase labels and raised captions and editor guidance to readable sizes.
6. **Layout:** Removed the width cap that overflowed the native window and kept navigation as working in-page shortcuts.
7. **Details:** Tuned selection, focus, input, and disabled-action states; aligned card radii and borders.
8. **Visuals:** Kept the input and output themselves as the product visual; no generated image is needed for this editor.
9. **Motion:** Added no decorative motion. The local rewrite status remains the only changing state.

## Verification

- `cargo test --manifest-path app/Cargo.toml`: 2 tests passed.
- `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v`: 6 tests passed during the app build.
- `PYTHONPATH=src .venv/bin/python scripts/smoke_app_worker.py`: local rewrite, model revision, progress, attestation recording, and no saved generated text passed during the app build.
- macOS bundle verification: `codesign --verify --deep --strict --verbose=2 dist/Voicebench.app` and `plutil -lint dist/Voicebench.app/Contents/Info.plist`.

This audit-and-pass approach was adapted from **Unslop by Damir Sokolovsky**, licensed under CC BY 4.0: [heydamir/unslop](https://github.com/heydamir/unslop).

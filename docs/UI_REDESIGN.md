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

## Implemented Studio Pass — December 3, 2026

The shipped app now uses a calm writing-studio direction: a warm paper canvas, restrained plum accent, fine separators, custom vector marks, and readable serif text areas. The reference screenshots informed the macOS sidebar, quiet glass-like cards, and generous spacing; Voicebench keeps the actual writing and evidence cards as its main visuals.

### Screens and controls

- The persistent sidebar switches between **Voice profile**, **Your draft**, and **Rewrite result**. Compact widths retain the same destinations with drawn icons and accessible button labels.
- The voice profile contains separate specimen cards with user-selected context, derived word and sentence counts, and a rhythm display. It accepts up to ten pasted or dropped local `.txt` and `.md` files (1 MB each).
- The draft stage explains that the source supplies facts and meaning. The control dock names the **Light / Standard / Full** intensity and **Keep edits minimal** option and shows why rewrite is unavailable.
- Results can be edited, copied, or saved to a local `.txt` file. Rewrite, Changes, and Original views share the source snapshot used for that rewrite. Changes marks exact sentence matches and explicitly says it is a text comparison, not a meaning check.
- Each generated section receives a second-pass meaning check from the same local model. The result panel shows flagged differences and marks the check stale if the user edits the draft afterward.
- Native text fields use the macOS system clipboard for copy and paste; each specimen card also has a **Copy** action for the complete sample text.
- Long pasted samples scroll inside a bounded editor so the dialog's **Add sample** and **Cancel** actions stay visible.
- First use asks whether samples are the user's own, explicitly consented, or fictional. Switching scope clears the previous checkbox. The interface says the attestation is a local record and not verified proof. Starting a new voice asks before clearing current work.
- Light and dark palettes share semantic warning, error, success, border, control, and paper tokens in `app/src/tokens.rs`.

### Evidence and limits

All sample metrics are computed from text in the app. No personality traits or Dossier are shown. The meaning check is a same-model review, not an independent verifier or a guarantee; edited output is marked as unchecked. The edit-reason prompt appears only after the user edits generated text. The local worker request adds a meaning-check result while preserving the sample delimiter contract.

The sentence comparison is exact normalized text matching; it does not measure proposition preservation. The same-model second pass can flag discrepancies, but it is not independent and can miss facts. The app remains local-first and has no profile persistence; closing the app ends the in-memory session. Drag and drop is supported for sample files, while source drafts can be pasted into the editor. A dropped-file preview is not currently used.

### Verification for this pass

- Rust UI/contract tests: 5 passed, including render coverage for all three stages at three window sizes in both themes (18 combinations).
- Python worker tests: 10 passed.
- Local worker smoke: passed with the pinned model, one rewrite call and one meaning-check call; the check passed and total reported latency was 3.21 seconds in this run.
- macOS packaging and signing: passed; separate visual inspection is recorded after launch.

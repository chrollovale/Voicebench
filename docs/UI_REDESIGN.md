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

## Verification at the earlier UI implementation pass

- The earlier UI pass reported 2 Rust and 6 Python tests; these are historical counts, not the current suite totals.
- The earlier pinned-model smoke reported 3.21 seconds; this is a historical run, not the current smoke measurement.
- macOS bundle verification: `codesign --verify --deep --strict --verbose=2 dist/Voicebench.app` and `plutil -lint dist/Voicebench.app/Contents/Info.plist`.

This audit-and-pass approach was adapted from **Unslop by Damir Sokolovsky**, licensed under CC BY 4.0: [heydamir/unslop](https://github.com/heydamir/unslop).

## Implemented Studio Pass — December 3, 2026

The shipped app now uses a calm writing-studio direction: a warm paper canvas, restrained plum accent, fine separators, custom vector marks, and readable serif text areas. The reference screenshots informed the macOS sidebar, quiet glass-like cards, and generous spacing; Voicebench keeps the actual writing and evidence cards as its main visuals.

### Screens and controls

- The persistent sidebar switches between **Voice profile**, **Your draft**, and **Rewrite result**. Compact widths retain the same destinations with drawn icons and accessible button labels.
- The voice profile contains separate specimen cards with derived word and sentence counts and a rhythm display. It accepts up to ten pasted or dropped local `.txt` and `.md` files (1 MB each). Context tags are hidden because the engine does not consume context offsets.
- The draft stage explains that the source supplies facts and meaning. The control dock names **Light / Standard / Full** prompt intensity and offers **Keep edits minimal**; its tooltip discloses that sentence-fit judgment is experimental and uncalibrated. Kept source sentences remain exact. Source-type evaluation rates are still pending.
- Results can be edited, copied, or saved to a local `.txt` file. Rewrite, Changes, and Original views share the source snapshot used for that rewrite. Changes marks exact sentence matches and explicitly says it is a text comparison, not a meaning check.
- Each generated section receives a same-model second pass, an independent local NLI review, and deterministic checks. The result panel discloses whether independent NLI is available, shows **FLAGGED** or **UNVERIFIED**, and marks the result stale if the user edits it. The NLI thresholds are not calibrated; this build cannot return **VERIFIED**.
- Native text fields use the macOS system clipboard for copy and paste; each specimen card also has a **Copy** action for the complete sample text.
- Long pasted samples scroll inside a bounded editor so the dialog's **Add sample** and **Cancel** actions stay visible.
- First use asks whether samples are the user's own, explicitly consented, or fictional. Switching scope clears the previous checkbox. The interface says the attestation is a local record and not verified proof. Starting a new voice asks before clearing current work.
- Light and dark palettes share semantic warning, error, success, border, control, and paper tokens in `app/src/tokens.rs`.

### Evidence and limits

All sample metrics are computed from text in the app. No personality traits or Dossier are shown. The local NLI model is independent from generation but not calibrated; edited output is marked as unchecked. The session-only edit-reason prompt was removed because it had no profile-learning effect. The local worker request uses a versioned generated contract.

The sentence comparison is exact normalized text matching; it does not measure proposition preservation. The NLI model and literal checks can flag discrepancies, but can miss distant paraphrases and cross-sentence or proposition-level errors. A local content-free trace records reproducibility metadata; it does not store sample, draft, rewrite, or excerpt text. The app has no profile persistence; closing the app ends the in-memory session. Drag and drop is supported for sample files, while source drafts can be pasted into the editor. A dropped-file preview is not currently used.

### Verification for the December 3 pass

- The December 3 pass reported the then-current Rust and Python test totals; see Phase B validation in `AUDIT_REPORT_2026-12-05.md` for the latest results.
- Its local worker smoke used one rewrite call and one meaning-check call, returned UNVERIFIED, and reported 3.21 seconds.
- macOS packaging and signing: passed; separate visual inspection is recorded after launch.

### Latest verification — December 5, 2026

- Rust: 8 tests passed. Python: 58 tests passed.
- Latest pinned-model smoke with the bounded repair implementation loaded: one chunk, three model calls (rewrite, same-model review, one NLI inference batch), 20 output tokens, and 6.24 seconds. The NLI batch took 1,097 ms. The synthetic rewrite matched its source, no findings or repair attempt occurred, and output remained UNVERIFIED; counters matched and the trace contained no source or output text.
- Manual `/Applications/Voicebench Preview 2026-12-05.app` check: it launched with the local model ready. Pasting a 26-word fictional sample enabled Add sample; the sample Copy action followed by macOS Command-V reproduced the exact text in a second sample editor. The old installed app was left running and untouched.
- Latest `/Applications/Voicebench Preview 2026-12-05 Low-K.app` check: the model loaded, the fictional-voice attestation was explicitly confirmed, and a 16-word synthetic sample was pasted, copied through the app's Copy action, and reproduced exactly with Command-V in a second editor. The specimen was removed; no rewrite ran and the session ended with zero samples.
- Latest `/Applications/Voicebench Preview 2026-12-05 Dates.app` check: the app launched with the on-device model ready and showed the scope disclosure. A 10-word synthetic sample passed the app Copy → Command-V exact-text round trip in a second sample editor. The test sample was removed; the session returned to zero samples and no rewrite ran.
- Latest consent-flow check in `/Applications/Voicebench Preview 2026-12-05 Consent Fixed.app`: selecting Fictional, checking its attestation, and pressing Cancel restored Own voice · not confirmed. This preview has a distinct bundle ID; it remains at zero samples.
- The result panel now shows each flagged signal with its section, explanation, source/rewrite references, and sentence positions when available. A dedicated scroll area supports multiple findings without pushing the rest of the result view off-screen. The wording continues to identify these as uncalibrated review signals.
- Latest installed preview `/Applications/Voicebench Preview 2026-12-05 Meaning Review.app`: model ready, fictional-scope disclosure visible, sample Copy → Command-V into the sample editor → Add succeeded with the exact 36-word sample, then the duplicate was removed. A 23-word local rewrite completed and stayed UNVERIFIED; reset returned the app to zero samples. Bundle signature and unique identifier verified.
- Latest installed preview `/Applications/Voicebench Preview 2026-12-05 Minimal Edit.app`: model ready, draft-stage Minimal-Edit checkbox checked by default, and its experimental-fit disclosure visible. It remained at zero samples; no user text was entered. Bundle signature and unique identifier verified.
- Synthetic meaning probe v2: 12/12 mutation classes detected and 0/7 faithful examples flagged. The numeric targets are met on the tiny synthetic set, but the calibrated gate remains NOT CALIBRATED; see `EVALUATION_REPORT.md`.

### Independent NLI addition — December 5, 2026

- Added a pinned, local DeBERTa NLI model. The UI distinguishes an available independent verifier from the same-model fallback, and clean output still reads UNVERIFIED.
- Synthetic NLI probe: 12/12 mutations flagged, 0/7 faithful paraphrases flagged; no calibration claim. See `EVALUATION_REPORT.md`.
- The latest standalone diagnostic scored its 19-case suite in 1.23 seconds after model loading: 12/12 mutations flagged and 0/7 faithful examples flagged. Latency varies with startup and batching. This is neither calibration nor a production-quality estimate.
- An initial end-to-end run showed false contradiction alerts between unrelated sentences despite an exact-copy rewrite. A minimum alignment floor and an exact multi-sentence regression case now prevent those low-overlap pairs from producing NLI alerts.
- First uncached startup may download an additional ~0.74 GB model checkpoint. The release bundle does not include it.

### Content ledger addition — December 5, 2026

- The worker now tracks heuristic sentence candidates and checks literal protected spans, including dates and Markdown markers. The ledger is in-memory and adds no user-text content to traces.
- It is not semantic proposition extraction, and it has not been calibrated. These checks can miss changed meaning or flag harmless surface edits.

### Dossier and alignment update — December 5, 2026

- The local worker now sends a transient, evidence-linked surface-style Dossier with the raw samples. It groups exact duplicates into one evidence cluster and uses tentative traits, discounted sentence-chunk observations, and soft quirk caps at low k. No Dossier content is persisted or shown in the UI.
- The NLI path now suppresses no-overlap contradictions and uses a stricter overlap threshold for contradictions. Split/merged synthetic claims are covered by a regression; thresholds still need human calibration.

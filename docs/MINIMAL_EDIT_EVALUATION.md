# Minimal-Edit evaluation input

`voicebench-minimal-edit-eval` computes the fraction of source sentences left exactly unchanged among sentences that pass both a voice-fit check and a meaning-preservation check. It reports each source type separately:

- `other_writer_text`
- `ai_generated_text`
- `own_rough_draft`

The evaluator does not create those judgments. Each JSONL row must contain `task_id`, `source_type`, `source_text`, `rewrite_text`, and one `sentence_checks` object for every source sentence. Each check supplies a one-based `source_sentence_index`, `voice_status`, and `meaning_status`. Valid states are `pass`, `fail`, `uncertain`, and `unavailable`. Only sentences marked `pass` on both checks enter the denominator. Missing or unavailable judgments make the row incomplete. Uncertain sentences are reported as reviewed but do not enter the passing denominator.

Example:

```json
{"task_id":"sample-1","source_type":"other_writer_text","source_text":"First sentence. Second sentence.","rewrite_text":"First sentence. A revised second sentence.","evaluator_provenance":"human_audit","sentence_checks":[{"source_sentence_index":1,"voice_status":"pass","meaning_status":"pass"},{"source_sentence_index":2,"voice_status":"pass","meaning_status":"pass"}]}
```

Run it with:

```sh
PYTHONPATH=src .venv/bin/python -m voicebench.minimal_edit_eval runs/tier0/minimal_edit_rows.jsonl --output runs/tier0/minimal_edit_metrics.json
```

The report includes micro and macro unchanged-passing fractions, unconditional exact unchanged rates for context, per-task counts, evaluator provenance, and explicit `no_data`, incomplete, or no-passing states. It never sets thresholds. Exact sentence matching preserves duplicate counts, so one rewrite occurrence cannot satisfy two identical source sentences.

The app now has an experimental Minimal-Edit path: a local model judges sentence-level voice fit, keeps selected source spans exactly, and rewrites only the rest. This judge has not been calibrated. The metric CLI is still the measurement path for source-type results; no source-type unchanged-passing measurements have been collected. The Claude-annotated M0 workbook contains proposition labels, not sentence-level voice-fit judgments, so it cannot populate this metric.

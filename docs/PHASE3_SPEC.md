# Phase 3: Voice Transfer Research Specification

## Scope and architecture

The product supports the user's own writing, explicitly consented voices, and fictional voices. It never offers a feature framed as “write like [real person].” The consent flow records an attestation; it cannot verify ownership or permission. The UI must display: “This is a recorded attestation, not verified proof of ownership or consent.” Public multi-author corpora are evaluation material only and are not product profiles or training data.

The research core is Python through M0–M3 so it can use the available style-embedding, NLI, and evaluation tools. A later Rust/macOS shell will call a local Python API. The architecture is:

```text
authorized samples → quantitative features + evidence-linked Dossier
source + task settings → content ledger + protected spans
Dossier + rhetorical-role retrieval + ledger → separate candidate calls
candidate set → independent meaning/style checks → targeted repair → selection
accepted user edits → edit classification → Dossier confidence/active-learning update
```

The content ledger and Dossier stay separate. The Dossier stores observed voice mechanics and uncertainty; it does not infer demographic or biographical facts. Samples and source text are untrusted data, not instructions.

The current macOS prototype builds a transient, evidence-linked Dossier using deterministic surface features. It also makes an in-memory role index over profile sentences. It matches coarse rhetorical roles and ranks same-role excerpts by fixed surface-style vectors that exclude lexical/topic similarity, then diversifies across source clusters. Selected excerpts, rather than the full raw samples, are supplied to rewrite and Minimal-Edit prompts when a role match exists; the raw profile is a fallback if retrieval has no match. Content-free retrieval IDs are stored in the run trace. This is a heuristic ranker, not a learned semantic embedding, and its relevance and topic-swap behavior have not been human-calibrated. Exact duplicate samples share a source cluster. k≤3 traits are tentative; chunks of up to four sentences contribute at most 0.25 effective observations each, capped at 0.5 per source sample, and the quirk cap is reduced. A one-off quirk is suppressed at k≥4. This is prompt-level guidance, not measured enforcement. There is no LLM-backed Dossier extraction or profile versioning yet.

The prototype also runs a second-pass review with the same pinned Qwen model and an independent local DeBERTa NLI verifier after each generated section. The NLI verifier retrieves up to three likely sentence matches for each source/rewrite sentence and scores entailment in both directions. When sentence-level entailment is weak, it checks up to two lexically retrieved adjacent contexts of two or three sentences, capped at 128 context pairs per section. Directional coverage now includes those bounded contexts, but remains an uncalibrated sentence proxy rather than atomic proposition precision/recall. A separate M0 research command compares NLI proposition scores with human-enumerated propositions. On the same 32-item audit, bounded context retained alerts on all 8 critical items and reduced alerts on human-labeled noncritical items from 14/23 to 11/23; the run added 28 local inference batches. This is same-sample development evidence, not independent calibration. Robust long-range, reordered, and atomic proposition alignment remains unimplemented. A bounded repair pass is now implemented: it can target only uniquely mapped, noncritical rewrite sentences, makes at most three repair calls per request, changes only indexed spans, and retains a repair only when the same-model, independent NLI, and deterministic checks all pass again. Critical or ambiguous findings are never auto-repaired; failed attempts roll back to the original rewrite. The output remains FLAGGED or UNVERIFIED. The zero-critical-error gate is not met by the audited development outputs; VERIFIED remains unreachable. Keep the human review disclosure visible.

Named architecture features promoted from the shortlist:

- **Quirk rate budget:** estimate feature rates and uncertainty; report interval coverage and mean interval width (sharpness).
- **K-dependent quirk policy:** compare fixed recurrence, k-dependent handling, and no quirks. At k≤3, tentative traits are role-matched, low-confidence, and capped at a reduced rate. Chunks from one source sample are clustered and count only as discounted pseudo-independent evidence.
- **Rhetorical-role retrieval:** select local examples by rhetorical role and source-cluster diversity. The prototype uses topic-blind surface-style vectors; human relevance calibration and comparisons with learned local embeddings remain to be done.
- **Topic-swap test:** evaluate transfer to content unrelated to the profile examples and check topic/phrase leakage.
- **Next-best-sample active learning:** recommend the sample type that is expected to reduce the largest Dossier uncertainty; compare against random sample selection.
- **Edit classification:** classify user edits as meaning correction, voice preference, context mismatch, formatting, or accidental edit before updating the Dossier.
- **Unseen-reference scoring:** evaluate only against held-out texts unseen by extraction, retrieval, generation, and candidate selection.
- **Minimal-Edit Mode:** leave any passing sentence unchanged; modify only sentences that fail content or supported-style checks.
- **Intensity Dial:** Light permits high-confidence local changes; Standard applies supported context-conditioned traits; Full may change paragraph and rhetorical structure while preserving every proposition and protected span. Intensity changes style distance, never meaning or consent scope.
- **Steering/adapters spike:** gated R&D only after M2, and only if M1/M2 plateau on development data after prompt, Dossier, and retrieval iteration.

## Dossier contract

The versioned JSON Schema is [schemas/voice_dossier.schema.json](../schemas/voice_dossier.schema.json). It records:

- language-independent language, script, transliteration, and code-mixing metadata;
- quantitative lexical, syntactic, rhythm, punctuation, typography, and discourse distributions, including variance;
- qualitative traits with confidence, status, scope, and evidence pointers (`sample_id`, character offsets, and quote hash);
- context offsets, negative-space rules, imperfections marked keep/fix, and quirk-rate evidence;
- source-cluster IDs so chunks from one sample are not counted as separate independent samples.

No Dossier trait is treated as supported without evidence. At k≤3, a possibly real but weak trait remains tentative. Dossier extraction returns a structured insufficient/conflicting-evidence state instead of inventing a trait. The schema stores pointers and hashes, not long raw sample quotations.

Quirk rates use a Beta(1,1) starting prior with equal-tailed 95% intervals. For k≤3, each non-overlapping chunk contributes at most 0.25 effective observation and all chunks from one sample are capped at 0.5; those weighted observations are never treated as independent samples. The current low-k application cap is half the lower of the posterior mean and weighted observed rate, and the prompt limits use to listed rhetorical roles. At larger k, recurrence across distinct source samples increases weight. Report held-out interval coverage, mean interval width, and rate error for fixed-rule, k-dependent, and no-quirk ablations.

Versioned prompt files live under [prompts](../prompts): `dossier_extract_v1.txt`, `content_ledger_v1.txt`, the current app template `rewrite_v4.txt`, the baseline template `rewrite_v1.txt`, and `targeted_repair_v1.txt`. Minimal-Edit uses `minimal_edit_fit_v2.txt` and `minimal_edit_rewrite_v3.txt`. Rewrite prompts receive a transient, evidence-linked meaning contract validated against `meaning_contract.schema.json`; it contains heuristic sentence candidates, protected literal spans, and uncertain entity candidates. The extraction prompt returns exact short evidence candidates; a deterministic resolver must confirm each span in the source text and compute its offsets and hash before the final JSON Schema object is stored. The app's current heuristic Dossier does not call that extraction prompt. Baseline A/B prompts remain separately versioned. Every prompt hash, model revision, sampling setting, seed, retrieval result, candidate, score, and repair decision is written to a local run record.

## Rewrite and verifier design

1. **Content ledger:** extract propositions and protected entities, numbers, dates, quotes, URLs, code, negation, modality, uncertainty, attribution, stance, and ordering.
2. **Minimal-edit classifier:** score sentence-level content risk and voice fit. A sentence that passes both checks is unchanged in Minimal-Edit Mode.
3. **Role retrieval:** fetch local examples with matching rhetorical role, diversify across source clusters, and suppress topic similarity as a selection shortcut. The app prototype uses a small fixed surface-style vector; a learned embedding is a later comparison, not the current engine.
4. **Candidates:** generate three separate calls with distinct strategy, intensity, and seed: a light sentence-local version, a role-conditioned standard version, and a paragraph-structure full version. The user's selected intensity is an upper bound; if the setting is Light, all three candidates stay within Light while varying strategy and seed. No single batched generation is counted as independent. Record candidate diversity by distinct-output ratio, normalized edit distance, and style-vector distance.
5. **Reranking:** use the pinned StyleDistance embedding for experimental candidate reranking only. This is not the final evaluation signal.
6. **Meaning verification:** bidirectional entailment plus deterministic checks for entities, numbers, dates, negation, modality, protected spans, quotes, URLs, and code. The dedicated verifier is distinct from the style reranker. Any unresolved critical fact/meaning error fails the hard gate.
7. **Final style evaluation:** use a different verifier, initially STAR, against unseen references. STEB reports task-dependent winners rather than one universal embedding; data-disjoint evaluation is required. STAR's public model card does not declare a license, so use is local research evaluation only unless rights are clarified. Report contamination and dataset overlap when known.
8. **Repair:** the app may make one bounded attempt for uniquely targeted noncritical sentences, with a request cap of three attempts. Passing sentence bytes are never reconstructed. After repair, all checks rerun; any failed or unavailable check rolls the chunk back to the original rewrite. Critical or ambiguous issues remain flagged for a person. This does not establish a zero-critical-error release gate.

Do not use the same verifier to rerank and evaluate. Avoid a single LLM judge as the success criterion. Human review is blind and paired, with randomized order, real-vs-real calibration, wrong-voice control, and neutral-paraphrase control.

## Evaluation protocol

### Tier 0 — automated research evaluation

- Public multi-author data, adult-only sample selection for the pinned Blog Authorship Corpus, hundreds of authors, held-out authors, k∈{1,2,3,5,10}; profile examples and two held-out references are fixed across k.
- Report short-text results and the separate long-form stratum (source and references ≥800 words) independently. The short online/blog/Reddit-style result is a proxy for long nonfiction, not evidence of long-nonfiction quality. The Blog Authorship Corpus is itself an old web-blog corpus, not Reddit.
- TinyStyler public weights are an external baseline on a short-text subset only, sentence-aligned chunks ≤256 model tokens, separately called and reassembled. If its dependency/checkpoint exceeds this machine's memory budget, report the blocker and leave that arm unrun; never substitute an unlabeled result.
- Controls: wrong-voice Dossier, neutral paraphrase, and real-vs-real calibration. Report other-writer and pinned-model AI-generated source slices. Do not fabricate the author's-rough-draft slice; gather it only from consenting Tier 1/2 participants.
- Metrics: unseen-reference verification/pairwise accuracy with writer-clustered confidence intervals; real-vs-real calibration; author verification AUC; k-learning curve; style-vs-neutral and correct-vs-wrong voice contrasts; proposition precision/recall after human-audited calibration; critical meaning error count; entity/number/negation/modality retention; distinctive sample n-gram overlap; topic-swap degradation; source-style residue; unchanged-passing-sentence fraction; quirk-rate interval coverage and mean interval width; candidate diversity; latency and model-call counts.
- Reddit-style/online-post measurements are proxy evidence only. The separate ≥800-word stratum is needed before making a long-nonfiction claim.

### Tier 1 — pilot

The user plus 5–10 consenting writers. Blind pairwise comparisons across system, baseline, wrong-voice, neutral, and real-vs-real outputs. Collect genuine rough drafts and measure the fraction of passing sentences left unchanged for other-writer, AI-generated, and rough-draft source types. The user must mark the human-audited proposition sample before numeric proposition P/R thresholds are set.

### Tier 2 — conditional study

Run the planned 50-writer study only if Tier 1 demonstrates a measurable signal and the zero-critical-meaning-error gate is intact. Keep consent attestation wording; do not represent attestation as proof.

### Thresholds and leakage controls

The M0 development split has now been human-audited. The pinned verifier's proposition-score curve was compared with 198 source and 194 rewrite propositions. The existing 0.50 entailment cutoff was retained for development diagnostics because a 0.65 cutoff improved the combined F1 by less than 0.01. This is same-sample analysis, not a release calibration or an independent result. Proposition precision/recall acceptance gates remain unset; the sentence-level runtime does not yet enforce those proposition-level rates. Record any later threshold change with its old value, new value, reason, and affected measures. Freeze all remaining retrieval and contradiction thresholds and the protocol before test evaluation. Test author IDs, references, and scores must not be used for tuning, retrieval tuning, prompt selection, or threshold setting. Zero critical meaning errors is a hard gate and cannot be relaxed.

Use a dated, stratified human audit covering k, source types, long/short, and error classes. Audit labels are sentence/proposition aligned and include criticality. The output example sheet must use opaque writer and task IDs; raw samples stay in the ignored local run cache and are not committed.

## Sampling and call budget

For the research M2 path, a 1,000-word rewrite uses one ledger call, three separate candidates (four calls normally), and at most one sentence-targeted repair call (five maximum). The current app preview instead rewrites and reviews each chunk, then allows up to three additional repair calls across a request; each repair attempt triggers a complete re-check. Its response and content-free trace report actual call, token, and latency totals. Dossier extraction is amortized per profile change. Local role retrieval adds zero LLM calls. Candidate calls vary strategy, intensity, and seed. If output length requires chunking, log calls per chunk and report the over-budget rewrite instead of concealing the added calls.

On the M1 8 GB test machine, local generation has no API-token charge; electricity and user time are not priced. The walking-skeleton p95 was 8.92 seconds for a short B call at a mean 175 output tokens. A 1,000-word rewrite budget is provisionally **≤8 minutes p95** for the four-call normal path and **≤10 minutes p95** including one repair. This is a target to measure, not a measured claim. Log prompt/output tokens, load/first-token time, per-call latency, total latency, and memory. Cap the prompt at 8,192 tokens and select a generation limit large enough for the requested source length; never silently truncate the source or output.

## Milestones and pivot criteria

| Milestone | Deliverable | Pivot / stop condition |
|---|---|---|
| M0 | Reproducible baseline harness, cached generations, all-k development curve, separate long-form results, independent evaluator, control definitions, Tier 0 audit sheet | Stop use of a metric if real-vs-real calibration is not above chance or its score is unstable under topic swap. If B does not beat A/neutral on the development comparison after human audit, do not build product claims around prompt-only few-shot. Fix split/cache leakage before opening test. |
| M1 | Dossier extraction, evidence pointers, role retrieval, k-dependent quirk policy and fixed/none ablations | If Dossier evidence links fail to resolve, schema errors persist after one repair, or few-shot performance fails to improve over B on dev, pivot to deterministic feature estimates and exemplar-only prompting; do not add adapter work. |
| M2 | Content ledger, independent verifier, multiple candidates, targeted repair, Minimal-Edit Mode, Intensity Dial | Any unresolved critical meaning error fails release. If wrong-voice and neutral controls cannot be separated from the correct-voice arm beyond calibrated uncertainty, revise retrieval and verification before claiming personalization. |
| M3 | Edit classification, feedback learning, next-best-sample active learning | If next-best-sample selection does not reduce held-out Dossier uncertainty more than random selection, remove it. If user edits worsen meaning or voice scores, do not learn from that edit class automatically. |
| M4 | Minimal macOS app shell after research signal | Keep the app local-first. Pivot to an offline-only mode if measured local privacy or p95 latency contract cannot be met. UI consent language must remain explicit and the hard meaning gate must remain visible. |
| Gated R&D after M2 | Steering/adapters only if M1/M2 plateau | Start only when two development iterations fail to improve beyond uncertainty intervals or blind pilot preferences. Do not spend R&D budget if prompt/Dossier/retrieval changes still show signal. |

## Known limits and risk register

- Blog posts are an imperfect proxy for current nonfiction; long-form results use a separate stratum and remain small.
- StyleDistance may reward shared topic/content; use topic-swap tests and unseen references. STAR is a separate evaluator but its model license is not declared.
- TinyStyler's public checkpoint depends on large model weights and a legacy runtime; feasibility on 8 GB unified memory is unproven.
- The first Qwen baseline is small and local. Weak baseline numbers can reflect capacity limits as well as the architecture.
- Proposition labels are not calibrated yet. Do not claim zero critical meaning errors until the human-audited sample exists.
- Samples and Dossiers are sensitive personal data: local storage by default, minimal retention, immediate deletion, and no third-party transmission without explicit disclosure.
- Consent is an attestation, not independent verification. Restrict product profiles to own, explicitly consented, or fictional voices; public evaluation authors do not become product targets.
- Code-mixing is a real user case. Keep schema fields language-agnostic and run a small script/transliteration/code-mixing pilot after M2; do not expand the claim before that pilot.

## Failure-mode taxonomy

| Code | Failure | Detection and required response |
|---|---|---|
| M1 | Critical meaning error: flipped negation, wrong named entity/number/date, invented or dropped material fact | Deterministic checks plus human audit; hard fail, targeted repair once, then preserve source wording and mark unresolved. Zero critical errors is mandatory. |
| M2 | Proposition, caveat, modality, attribution, or stance omission/shift | Ledger entailment and human proposition labels; do not set numeric P/R gates until audited. Repair only affected sentences. |
| V1 | Voice underfit or generic-AI flattening | Unseen-reference verification, blind preference, style-feature distribution gaps; compare with B, neutral, and real-vs-real. |
| V2 | Source-style residue or wrong-voice takeover | Source-style residue features and correct/wrong Dossier controls; tighten source/target separation or retrieval. |
| V3 | Quirk caricature or unstable quirk rates | Held-out event-rate error, interval coverage, and mean interval width; reduce/cap tentative rates or remove unsupported traits. |
| V4 | Context offset mismatch (email vs essay, audience, platform, mood, or length) | Context-stratified evaluation; ask for a context-matched sample rather than making a global Dossier edit. |
| O1 | Sample phrase, topic, or fact leakage | Distinctive n-gram checks and topic-swap tests; filter examples by role/diversity and suppress topic-based retrieval. |
| O2 | Memorized held-out reference or train/test leakage | Hash-level overlap, source-author split checks, locked test protocol; invalidate and rebuild affected split before scoring. |
| E1 | Verifier/retriever coupling, topic bias, or evaluator contamination | Use separate models, unseen references, topic-swap slices, and real-vs-real calibration; replace a verifier that fails calibration. |
| E2 | LLM judge position, verbosity, or model-family bias | Blind randomized pairs; use LLM ratings only as one secondary signal. |
| R1 | Prompt injection or instruction-like text inside a sample/source | Treat all samples/source as quoted data; test with adversarial examples and refuse to execute embedded instructions. |
| R2 | Invalid schema/evidence pointer, output truncation, or cache/model drift | Deterministic schema/span validation, explicit token-cap flag, revision/prompt hashes; retry once for structure, otherwise fail closed. |
| C1 | Consent scope is absent, ambiguous, or overstated | Gate profile use on recorded attestation and fictional/own/explicit-consent scope; display the “not verified” disclosure. |
| C2 | Sensitive samples or Dossier escape local storage unexpectedly | Local-first storage, deletion checks, request logging, and explicit disclosure before any network transmission. |

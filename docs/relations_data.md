# Production relation data preparation

The source inventory is [`data/relations_sources.json`](../data/relations_sources.json). It pins SREDFM and REDFM to Hugging Face Git commits, Re-DocRED and WebRED to publisher Git commits, and KLUE-RE to the publisher's v1.1 files at a pinned Git commit. Downloaded source files stay at `/home/christos/data/dre/relations/raw/` on the Spark, separated by source and licence. CrossRE is excluded because its GPL-3.0 licence was not approved. MultiTACRED is excluded because there is no LDC licence. The mREBEL checkpoint is not used.

## Reproduce

Run CPU work with `nice -n 10`, at most 12 build jobs, and no GPU:

```sh
./scripts/remote.sh nice -n 10 python3 scripts/download_relations.py --root /home/christos/data/dre/relations
./scripts/remote.sh nice -n 10 cargo build --release -p diffusion-relation-extractor --bin prepare_relations
./scripts/remote.sh nice -n 10 python3 scripts/prepare_relations.py --root /home/christos/data/dre/relations --heldout-only
./scripts/remote.sh nice -n 10 python3 scripts/expand_eval_wikipedia_links.py --heldout /home/christos/data/dre/relations/heldout_texts.jsonl --root /home/christos/data/dre/tokenizer --source-manifest data/relations_manifest.json
./scripts/remote.sh nice -n 10 python3 scripts/prepare_relations.py --root /home/christos/data/dre/relations --family-links /home/christos/data/dre/tokenizer/eval-web-wikipedia-links.jsonl
./scripts/remote.sh nice -n 10 cargo test --release -p diffusion-relation-extractor --test integration relation_conversion::
```

The download driver records the resolved source URL, immutable revision, licence, size and SHA-256 for every source shard. It checks all pinned publisher file sizes and, for the 57 LFS-backed assets, verifies the publisher's pinned SHA-256 before admitting the file. Interrupted large transfers resume only with a matching HTTP range; incomplete responses are not published as complete files. GitHub LFS files use the pinned media endpoint, not the small Git LFS pointer. Publisher Python loaders are separately labelled Apache-2.0 rather than inheriting the dataset's CC BY-SA licence. Preparation writes `/prepared/SOURCE/LANGUAGE/SPLIT.jsonl`, per-shard `/reports/SOURCE/LANGUAGE/SPLIT.json`, `/conversion_manifest.json`, and `/heldout_texts.jsonl` under the same data root. No large source or prepared shard belongs in the repository.

Before creating directories or files, the Rust preparation CLI checks every input and output path, including the `.jsonl.part` temporary output, optional heldout index, predicate inventory, and exclusion indices. Write destinations must not alias any input or another output; checks resolve lexical/parent-symlink aliases and existing Unix hard links. Dangling symlinks are refused rather than followed into an unchecked destination.

## Common format and offset contract

`src/data/` exports the serializable `Record`, `Entity`, `Relation` and `Span` types. A record contains immutable UTF-8 `text`; sequential entity IDs with one or more half-open byte-offset mentions and their exact `text` slices; directed relations with subject/object entity IDs, namespaced native labels, optional evidence spans; language, source, original split, licence, annotation quality, source identity/title, text origin and converter version.

Offsets are always `[start,end)` **bytes in this record's text**, before NFC/tokenizer normalization. `Record::validate` verifies every mention and evidence span, UTF-8 boundaries, entity IDs and relation endpoints. Conversion rejects and counts a whole document if any annotation is ungrounded: it does not search for a nearby occurrence, silently relocate a repeated name, trim a mention, or repair text. Reports distinguish rejected records from records with no relations after the publisher's silver filtering; the latter are **not negatives**.

- **SREDFM / REDFM:** preserve the released text exactly and convert Unicode code-point boundaries to UTF-8 bytes. Preserve Wikidata entity IDs, relation direction and publisher predicate IDs. SREDFM follows the pinned release loader's `confidence > 0.75` and `relations.tsv` inventory (400 predicates), using its English names in `sredfm:NAME`; REDFM uses released native predicate names in `redfm:NAME`. These namespaces are deliberately separate, not an unreviewed ontology alias. Subject/object mentions must match an entity in the released list.
- **Re-DocRED:** released token arrays are joined with one ASCII space per token and a newline between sentences. This explicit reconstruction is authoritative; unavailable original webpage spacing is not claimed. Native mention names sometimes use original punctuation spacing (for example `55.5%` versus reconstructed `55.5 %`). The native name is retained in optional `annotation_surfaceform`; reconstructed mention `text` must slice the token-defined source, and its non-whitespace character sequence must equal the native name's. Substantive name/token mismatches are rejected, without relocating token positions. Coreference clusters remain entities with multiple mentions. Native `P...` labels become `redocred:P...`. Non-empty valid evidence sentence lists become full-sentence byte spans with `evidence_granularity: "sentence"`. Empty evidence remains unavailable, not a negative evidence target.
- **KLUE-RE:** preserve the original sentence, convert character start/inclusive end correctly, and map only native `no_relation` to `NO_RELATION`; positive labels stay `klue:NAME`. Public dev becomes **validation**, not a fabricated independent labelled test. The private official test is not downloaded.
- **WebRED:** a dependency-free TFRecord/protobuf decoder verifies both CRC32C frame checksums and parses published `tensorflow.Example` features. Remove only `SUBJ{...}` / `OBJ{...}` annotation markup; all other text and whitespace remain unchanged. Repeated role markers become multiple mentions of the corresponding subject/object entity, not ambiguous-occurrence rejections. The marker parser also supports nested/overlapping annotated roles. Keep candidate predicate, positive/total vote counts, empirical probability, source URL and marked original sentence in relation metadata. Strict majority positive gives `webred:P...`; other votes give `NO_RELATION` for that candidate, not for all pairs. WebRED 2+1 is train; WebRED 5 is test.

WebRED generated IDs are split-qualified (`train:FRAME_INDEX` / `test:FRAME_INDEX`), because counter zero in the two TFRecord files is not the same source example. Metadata retains the original frame index, source/target canonical names, the marked sentence, and ordered deleted annotation-byte ranges. Deleting exactly those ranges reproduces the common `text`; no other source bytes are removed.

No unannotated pair in a silver dataset becomes a negative. No cross-source relation semantics are silently equated. Counts and rejection rates apply to **records**, with accepted relation, mention and evidence-span counts reported separately.

## Heldouts and LLM-checked diagnostics

`heldout_texts.jsonl` contains **every native validation/test document**, including documents whose annotations are rejected and whose relations do not survive the publisher's filter. It records original source ID, exact text, language, split, Wikipedia QID/title/page ID and canonical Wikipedia URL when available. This index is for tokenizer/pretraining and training decontamination; heldouts must not enter teacher fitting. Wikipedia QIDs identify translated source families, not just the annotated fragment. Re-DocRED dev/test and its original DocRED family must not be treated as independent sources.

Training preparation drops exact NFC-text matches, shared QID/page/URL/title identities, and documents with a 13-gram bottom-k MinHash Jaccard estimate **at least 0.8** against any indexed heldout. Shingles are 13 Unicode scalars (not English words or UTF-8 bytes); hashes use a fixed 64-bit rolling hash with SplitMix64 finalization and the smallest 128 unique hashes. Jaccard is the fraction shared in the smallest 128 hashes of the **union**, not plain truncated-set overlap. The inverted hash index examines every candidate sharing a sampled hash, without probabilistic LSH-band candidate loss. Documents shorter than 13 scalars use exact/identity checks. Reports record exclusion counts by first matching reason; minhash is an approximate near-duplicate policy, not proof that every paraphrase or translation was removed.

Some WebRED heldouts come from Wikipedia rather than general web pages. Wikipedia URLs are decoded into language/title family keys; QID links and stable numeric translated-page references additionally exclude their SREDFM translations and renamed pages. The full driver requires `--family-links` and snapshots the checksum-verified JSONL and companion manifest under `/relations/family_snapshots/` before processing any training shard. `expand_eval_wikipedia_links.py` reads pinned **20261001 Wikimedia page_props/page/redirect SQL dumps** (never executes SQL), resolves genuine released titles/numeric page IDs, hashes all downloads and records unresolved URLs. Live SPARQL was abandoned after HTTP 429 persisted through three advertised cooldowns. Metadata licences are recorded separately: Wikipedia metadata CC BY-SA/GFDL and Wikidata QID facts CC0, without relicensing relation text. The final frozen supplement is SHA-256 `c6c3e9e646ed6f78e2497c3171cc03133e5f8f71cdd629452a3962c0a2dc1008`, with 2,583 source URLs and 68 explicitly unresolved URLs after exhausting authoritative available metadata. No guessed QIDs are assigned; unresolved sources still receive direct same-language title/URL exclusion.

Unannotated SREDFM assertions remain unknown, including other labels on an annotated pair: the confidence/inventory filter does not judge them false. REDFM's publisher describes human-filtered candidate triples, **not exhaustive document annotation**, so other labels and unannotated pairs also remain unknown unless separately judged. Re-DocRED's revised document annotation supports document-level absent-relation negatives. WebRED negatives apply only to the exact human-rated candidate label on its directed pair, even when another label could also be true. KLUE's single-label annotation judges wrong labels negative only on the released labelled entity pair.

The preparation driver selects the 200 smallest SHA-256 ranks for each language from accepted SREDFM test records. The rank input is `dre-llm-eval-2026-10-14:LANGUAGE:DOCID`; ranking is deterministic and independent of source file order. Candidate files are `/llm_eval/LANGUAGE.candidates.jsonl`.

The selected languages are **ca, el, hi, ja, ko, nl, pl, pt, ru, sv, vi**. Korean has gold KLUE public dev but no public independent gold test. Section 5.4's other uncovered languages **fi, hu, tr, fa, uk, eu, he, ur, bn, ta, th, lo, km, am, hy, ka** have no SREDFM language partitions: this source cannot supply test documents for them. No generated translations or synthetic templates are substituted.

LLM checking is a **filtered silver diagnostic, not human gold**, and is not exhaustive annotation of every relation or true-negative pair in a document. Each original silver assertion must receive a supported/unsupported verdict based only on the supplied text. Only supported assertions enter the filtered relation list; source text and spans remain immutable. Documents with no supported assertions remain traceable and must not be reinterpreted as exhaustive negatives. Support rate measures agreement with silver assertions, not extraction F1 or human inter-annotator agreement. A model-routed calibration run with `openrouter/typesafe/jev-1.13-20260917` was discarded because it was not the user-approved Luna model.

Aggregation verifies current candidates against the checksum-frozen judged batches **before opening any checked output shard**. The document set, language, exact text, entities/mentions and ordered directed candidate labels must match; changed, missing or extra assertions/documents are errors. Candidate records are retained in memory after this comparison, so publication cannot reread a regenerated candidate file and accidentally attach an old positional verdict to a different assertion.

### Checked evaluation results

Judging date: **2026-10-14**. All **2,200 documents are unique**, 200 per language. The fixed prompt is [`data/llm_eval/PROMPT.md`](../data/llm_eval/PROMPT.md), SHA-256 `e06deda31767470cce2ca7ddfecf03f132aa31cb6f5844e92f111f455343e92c`; output follows [`verdict.schema.json`](../data/llm_eval/verdict.schema.json). The actual approved route is the **`gpt-6-luna-task` agent type**, using 22 batch judges and 3 continuations. `judge_batch` routed to a different model and cannot select Luna, so the user authorized the Luna task pool instead. Neither cost nor temperature is exposed by that interface: both are recorded as **null, not zero**, with the explicit status in [`cost.json`](../data/llm_eval/cost.json).

Batch 000 rows 61–100 were re-judged after a positional ID mismatch. The rejected tail and replacement are retained on the Spark. Final strict audit matched every document ID and complete candidate-relation ID set to its input position in all 22 batches, with no missing decisions or duplicate inputs/verdicts. The sampler audit found 200 unique on-disk IDs per language and no changed batch hashes; no sampler repair was needed.

| Language | Unique documents | Candidate relations | Supported retained | Unsupported removed | Silver agreement |
|---|---:|---:|---:|---:|---:|
| ca | 200 | 1,224 | 934 | 290 | 76.31% |
| el | 200 | 1,111 | 790 | 321 | 71.11% |
| hi | 200 | 1,738 | 1,107 | 631 | 63.69% |
| ja | 200 | 1,639 | 1,117 | 522 | 68.15% |
| ko | 200 | 1,044 | 812 | 232 | 77.78% |
| nl | 200 | 1,347 | 1,016 | 331 | 75.43% |
| pl | 200 | 1,270 | 1,017 | 253 | 80.08% |
| pt | 200 | 1,315 | 993 | 322 | 75.51% |
| ru | 200 | 1,049 | 837 | 212 | 79.79% |
| sv | 200 | 1,213 | 962 | 251 | 79.31% |
| vi | 200 | 1,129 | 774 | 355 | 68.56% |
| **Total** | **2,200** | **14,079** | **10,359** | **3,720** | **73.58%** |

Full small statistics/provenance report: [`data/llm_eval/report.json`](../data/llm_eval/report.json). Filtered common-format shards and raw judgment evidence live at `/home/christos/data/dre/relations/llm_eval/checked/LANGUAGE.jsonl` and `/llm_eval/verdicts/` on the Spark. The files retain all 200 documents per language, including documents with no supported relation, and preserve the immutable source, offsets, native labels and CC BY-SA licence. Unjudged pairs stay unknown; these diagnostics do not establish exhaustive end-to-end extraction F1.

## Production training loader

`src/train/production_data.rs` reads prepared JSONL without loading a corpus into memory. `LoaderConfig.prepared_root` points to `prepared/`, `checked_root` to `llm_eval/checked/`, and `tokenizer_config` to the production tokenizer JSON configuration (the CPU fixture configuration is `crates/dre-text/tests/fixtures/fixture_unigram_4099.json`). `Loader::discover` scans train, native validation and checked shards to establish a stable namespaced ontology before model initialization; native tests are not read. `ProductionExample` keeps the entire original `Record`, including licence and WebRED vote/candidate metadata, token IDs/raw offsets/NFC alignment, all entity mentions, document-local gold annotations, and unique directed candidate pairs.

Candidate semantics are deliberately source-specific:

- **SREDFM / REDFM:** only released annotated pairs. Their retained labels are positive; other labels on those same pairs remain unknown. No inverse pair, entity Cartesian product, or unknown assertion negative is added. Empty filtered-silver records have no candidates and are counted/skipped during training.
- **WebRED:** only the released human-rated assertion's directed pair. `metadata.candidate_label` already contains the exact namespaced label, for example `webred:P17`; consumers must not add a second namespace. `NO_RELATION` judges only that candidate false. Discovery includes these rated-negative predicate names even when no positive training annotation uses them; it never promotes them to positive gold. A positive candidate does not judge other labels false. Candidate predicate and votes remain in relation metadata.
- **KLUE:** only the released labelled subject/object pair, including its explicit native negative. Its single-label annotation also judges other labels on that pair false; reverse and unrelated pairs remain unknown.
- **Re-DocRED:** all ordered distinct entity pairs. A pair without a released label receives explicit `NO_RELATION`; multiple positive labels on a pair are all retained. Existing annotated pairs are never overwritten by an absent-relation negative.
- **LLM-checked silver:** the same annotated-only rule as SREDFM, including zero-candidate documents. Checking does not make annotation exhaustive.

Every gold label is retained; separate annotated evidence spans remain separate gold annotations rather than becoming an invented contiguous evidence range. The training caller must group gold by pair and label, so multiple evidence spans do not overweight a label and co-labels are not negatives.

The audited training vocabulary includes all 521 WebRED rated predicates, not only its 384 predicates with positive annotations. The 137 negative-only predicates account for 2,480 released training ratings; 29 reuse an existing approved canonical identity and 108 add a factual definition from frozen metadata. The resulting semantic inventory has 638 definitions including `NO_RELATION`. Native domains remain separate: KLUE 30, REDFM 33, Re-DocRED 97, SREDFM 401 and WebRED 522 classes including `NO_RELATION`. Encoding the shared definition inventory does not make every definition compete in every dataset: packed document domains mask relation logits and circuit support, and source-specific truth tables gate both retained-negative tuple likelihood and final scorer negatives. Only Re-DocRED's exhaustive annotations supervise spare owners as EMPTY.

`Record::relation_judgement` shares these label-level rules between training fact targets and final, per-round, raw-slot and relaxed-boundary extraction scoring. An emitted unrated label is unscored, not a false positive, even when its directed pair has a different annotated label. Known positive labels remain true positives; missed positives remain false negatives. Training still excludes omitted gold triples and does not derive a negative from a pair whose only annotation was omitted; ambiguous entity aliases remain unknown.

Training phase 1 automatically advances from the unique SREDFM warm-start (at most 3M documents and the configured warm-start token budget) to consolidation; phase 2 starts consolidation on the same prepared records. Required `LoaderConfig` fields `warm_start_tokens`, `phase1_consolidation_tokens` and `phase2_consolidation_tokens` independently set these token caps. The full-scale caller defaults are **500M / 100M / 100M**; measured shorter runs can scale phase-1 warm-start/consolidation together at **5:1** so the baseline sees gold sources before freezing, without consuming phase 2's separate budget. A zero budget explicitly skips its stage. Budget fields are saved in loader checkpoints and compared exactly on restore; missing fields never silently choose new caps.

Warm-start language quotas use `n^0.3`, water-fill against unique shard availability and the 15% ceiling, and never rewind a shard to fill a silver quota. Consolidation chooses sources by consumed-token fairness at **35/20/20/15/10% SREDFM/REDFM/Re-DocRED/KLUE/WebRED**, languages by `n^0.3` document fairness (15% ceiling within SREDFM), and stops at its training phase's configured cap. Non-silver sources stop after 20 passes; their remaining unspent share of that phase-specific budget transfers to SREDFM. SREDFM has at most one consolidation pass. A final whole document may cross the token budget; no record is truncated. Tiny input subsets with fewer than seven SREDFM languages explicitly report that the language ceiling is infeasible. Quota/corpus exhaustion ends the stage rather than inventing documents.

The scheduler's SplitMix64 state, SHA-256 shard inventory, committed byte/line offsets, completed passes and stage/phase counters are serializable in `LoaderState`. A deterministic **16-batch bucketing pool** groups nearest token-length (64-token) and candidate-count (16-pair) buckets around the oldest pending draw, preventing starvation. Every pending pool member is checkpointed by immutable shard/byte reference, mixture stage and draw sequence, then re-tokenized on restore. Phase/stage counters include sampled pending records; `emitted_documents`, `emitted_tokens` and realized per-source/language document/token/multi-label counts cover only batches delivered to training.

The input files, ontology and configuration must remain unchanged on restore. CPU workers use a bounded job channel and ordered per-shard prefetch (at most `2 * workers` outstanding records per shard). A background producer prepares batches while the caller trains, with one ready batch and one in flight in addition to the bucket pool. Only a delivered batch's state is visible to checkpoints; speculative future batches are safely discarded/replayed. Output order and counters do not depend on thread completion order. Oversized documents are skipped with `over_encoder_max_tokens`; no-candidate training documents use `no_annotated_candidates_unknown_not_negative`. Annotation or tokenizer failures return errors, never repaired spans.

Ontology and counts are cached under `$XDG_CACHE_HOME/dre/production-data/` (otherwise `~/.cache/dre/production-data/`), not inside prepared datasets. Cold discovery streams each relevant shard once, computing SHA-256, labels and counts together. Content metadata is keyed by checksum; a canonical path/size/nanosecond-mtime index reuses those checksums for immutable shards. Cache format 2 includes WebRED rated-negative candidate labels and rejects format-1 positive-only inventories even when shard checksums are unchanged. Changed files are rehashed/reparsed, and restore rejects changed training inventory/checksums. Cache publication is atomic across processes. This avoids reparsing the full corpus for each tuning trial.

`fixed_validation(config, ontology, per_shard)` returns `ValidationSet { examples, skipped }` and takes the lowest deterministic seeded identity-hash ranks independently from each native validation and checked-language shard. It never opens native test shards; the explicitly approved LLM-checked diagnostics retain their original `split: test` provenance. Selection is independent of JSONL order and training RNG; checked empty-relation documents remain present. The size parameter is an upper bound per shard. Selected documents over encoder capacity are omitted, never truncated, and counted under `skipped["over_encoder_max_tokens"]`. CPU-only fixture coverage is in `tests/production_data.rs` (span/NFC mapping, exact serialized resume with a nonempty pool through a stage boundary, token/language mixture tolerance, source-specific negative semantics, checked/native validation isolation, training/validation overlength accounting, 20-pass exhaustion, checksum-cache invalidation and multi-label preservation).

The returned collection contains two reporting strata, not a combined checkpoint-selection score: the training loop uses only native `split: validation` records to select checkpoints. When enabled, the whole-triplet loop evaluates TEST-derived LLM-checked records separately at each validation interval through `extraction_diagnostics`, which accepts their original provenance but disables selection eligibility and per-round gold curves. These records do not influence stopping, thresholds, hyperparameters or model selection and are not described as an untouched independent test.

The separate final-report evaluator can explicitly open native test shards through `eval_modes --split test`; this never changes `fixed_validation`, `fixed_native_validation`, ontology discovery, or training selection. Its canonical-hash sample, timing-only size rule, diagnostic overlap disclosure, once-only execution and the cap96 proposed-mode policy of that pre-EXP-004 run are recorded in [`benchmarks/final_test.md`](benchmarks/final_test.md); after EXP-004 the proposed mode uses the source-boundary pointers and has no candidate cap. CPU fixtures cover test-only path isolation, hash-order invariance, split metadata rejection, and overlength exclusions without replacements.

### Physical token/candidate microbatches

`src/train/production_packing.rs` plans physical microbatches on the CPU without changing the logical examples or supervision. `plan_microbatches(lengths, candidates, limits)` returns `PlannedMicrobatch` placements whose indices refer to the original example slice. First-fit decreasing uses the dominant normalized token/slot resource, and every ordinary packed row obeys both `row_tokens` and `row_slots`. Rows are grouped only within the same power-of-two padded-token and candidate-count shape classes, so sparse rows are not padded to an unrelated dense document's huge slot axis.

`MicrobatchLimits.max_padded_tokens` and `max_padded_slots` constrain actual physical **B × T** and **B × M**, including padding, rather than just sums of real tokens/candidates. A document exceeding a row target gets its own complete row, but similar-shaped rows still share a physical microbatch whenever both padded budgets permit. Only a document that individually exceeds a **physical** budget forces an isolated one-row microbatch. `oversized_document: true` means a plan contains at least one such row-target or physical exception; it does not imply the plan has only one row. Native pairs and labels are never truncated or split. Exceeding the encoder's `max_document_tokens` is an explicit indexed input error. Token padding reuses the existing length-bucket rule and never crosses the encoder maximum solely to complete a bucket. The caller accumulates the complete logical relation/evidence objective across returned microbatches.

The initial runtime targets are `row_slots = 512`, `max_padded_tokens = 8192`, and `max_padded_slots = 2048`, independently configurable by the training caller. `tests/production_packing.rs` covers both-resource first-fit behavior, padded physical caps, highly skewed slot counts, grouped long/candidate-heavy rows, isolated physical exceptions, exact zero-candidate shapes, overflow-safe limits and deterministic lossless placements. In particular, 33 sparse rows of 544–704 tokens under 16K-token/8K-slot physical caps become six shape-compatible plans rather than 33 one-document plans. These planner tests create no GPU tensors.

## Fixtures

`tests/fixtures/relation_native.json` contains small real publisher examples from the pinned SREDFM/REDFM, Re-DocRED, KLUE and WebRED files and the pinned SREDFM predicate inventory, including released Re-DocRED punctuation-spacing differences and repeated WebRED entity markers. `tests/fixtures/webred_frames.tfrecord` contains the first three frames from the pinned WebRED 5 release. Combined fixtures are under 1 MB. Their dataset licences and attribution are the same as their source inventory. `tests/relation_conversion.rs` exercises JSON round-trips, exact multilingual source slices, inclusive Korean endpoints, repeated-offset rejection, WebRED marker removal and corrupted TFRecord rejection, and NFC/identity/near-duplicate training exclusion. Tests are CPU-only.

## Verified full production counts

Final preparation uses the frozen family checksum above, an immutable local snapshot, and all **80** native source/language/split shards. The small complete ledger is [`data/relations_manifest.json`](../data/relations_manifest.json); per-shard rejection reasons/counts are also in [`data/relations_conversion.json`](../data/relations_conversion.json). Source archives total **57,147,543,732 bytes**, 91 pinned assets, all SHA-256 recorded and all 57 publisher LFS hashes matched.

| Source | Input records | Retained records | Retained relations | Rejected records | Rejection rate | Train exclusions | Publisher-filtered empty silver |
|---|---:|---:|---:|---:|---:|---:|---:|
| klue | 40,235 | 40,063 | 40,063 | 0 | 0.00000% | 172 | 0 |
| redfm | 15,446 | 15,410 | 42,267 | 17 | 0.11006% | 19 | 0 |
| redocred | 4,053 | 3,995 | 118,870 | 35 | 0.86356% | 23 | 0 |
| sredfm | 12,285,583 | 11,881,413 | 49,254,539 | 10,460 | 0.08514% | 92,440 | 301,270 |
| webred | 111,717 | 110,652 | 110,652 | 0 | 0.00000% | 1,065 | 0 |

Accepted document counts by source/language/split (a dash means the publisher has no corresponding public labelled split, not a fabricated empty shard):

| Source | Language | Train | Validation | Test | Rejected / input |
|---|---|---:|---:|---:|---:|
| klue | ko | 32,298 | 7,765 | — | 0 / 40,235 |
| redfm | ar | — | 385 | 345 | 0 / 730 |
| redfm | de | 2,067 | 252 | 285 | 1 / 2,608 |
| redfm | en | 2,874 | 448 | 446 | 1 / 3,773 |
| redfm | es | 1,862 | 228 | 281 | 0 / 2,375 |
| redfm | fr | 1,849 | 415 | 413 | 15 / 2,696 |
| redfm | it | 1,653 | 521 | 509 | 0 / 2,687 |
| redfm | zh | — | 307 | 270 | 0 / 577 |
| redocred | en | 3,001 | 497 | 497 | 35 / 4,053 |
| sredfm | ar | 494,507 | 3,778 | 4,385 | 164 / 513,922 |
| sredfm | ca | 287,181 | 1,531 | 2,539 | 3,144 / 303,779 |
| sredfm | de | 1,040,675 | 4,993 | 5,644 | 268 / 1,078,571 |
| sredfm | el | 62,430 | 668 | 860 | 76 / 67,541 |
| sredfm | en | 2,699,898 | 13,230 | 6,685 | 687 / 2,797,219 |
| sredfm | es | 694,922 | 2,177 | 8,552 | 517 / 726,740 |
| sredfm | fr | 858,692 | 2,061 | 3,832 | 3,469 / 882,137 |
| sredfm | hi | 51,225 | 404 | 374 | 33 / 55,518 |
| sredfm | it | 426,753 | 1,276 | 2,174 | 32 / 440,234 |
| sredfm | ja | 473,922 | 3,104 | 3,391 | 269 / 504,654 |
| sredfm | ko | 207,919 | 912 | 795 | 1,127 / 230,231 |
| sredfm | nl | 642,774 | 2,188 | 2,715 | 32 / 675,570 |
| sredfm | pl | 668,204 | 3,475 | 6,376 | 105 / 698,744 |
| sredfm | pt | 462,853 | 2,969 | 4,313 | 103 / 499,333 |
| sredfm | ru | 334,870 | 2,107 | 2,295 | 273 / 362,369 |
| sredfm | sv | 1,734,970 | 2,987 | 7,530 | 25 / 1,766,239 |
| sredfm | vi | 257,447 | 1,459 | 1,823 | 72 / 290,838 |
| sredfm | zh | 364,091 | 1,815 | 2,663 | 64 / 391,944 |
| webred | en | 106,754 | — | 3,898 | 0 / 111,717 |

## Production supervision and multi-label pairs

The streaming training loader preserves source-native label names, every retained record's licence, and all
released relation/evidence annotations. Unannotated SREDFM/REDFM and LLM-checked assertions, including other labels on annotated pairs, are unknown,
not `NO_RELATION`; WebRED negatives are only the exact released human-rated candidate labels. Re-DocRED supplies
exhaustive directed entity-pair negatives. Provided entities are used; no entity strings are generated.

Several native relations can label the same directed pair. The categorical baseline/denoiser keeps one slot
per pair and uses the uniform distribution over all distinct annotated labels as its cross-entropy target.
Annotation corruption can select any label in that set. Disjoint evidence annotations remain separate and
training samples annotated evidence rather than inventing one interval spanning unannotated text.
Distinct raw evidence annotations can map to the same token interval after normalization widens their
boundaries. The loader coalesces identical mapped `(subject, object, label, token evidence span)` targets
before constructing losses; different mapped evidence intervals and co-labels remain distinct, and the
immutable record retains every original raw-byte evidence annotation.
Checkpoint pending entries store source positions rather than mapped gold annotations; restore rereads
the immutable records through the same preparation path, including this coalescing step.
At validation a single predicted gold label is one true positive; other gold positive labels for that pair
remain false negatives. A source-judged wrong positive contributes one false positive and all gold labels remain false
negatives; unrated labels remain unscored. This does not turn the model into the spec's optional Bernoulli multi-label architecture.

Production metrics expose, for each phase/stage/source/language, `candidate_pairs`, `multilabel_pairs`,
`documents` and `multilabel_documents` in `data_mix.strata`; the measured multi-label pair fraction is
`multilabel_pairs / candidate_pairs`. No full production run fraction is reported before real consumption.
The fixed validation subset retains native source/language/split slices and LLM-checked diagnostics; test
splits are never loaded for training or checkpoint selection. See
[`benchmarks/prod_training.md`](benchmarks/prod_training.md) for restart and long-document policy.

Measured final-v4 throughput trial (`20261015T112047Z`, row512/docs64/accumulation2; four optimizer steps per
phase, eight logical batches per phase): delivered multi-label directed-pair fractions were:

| Phase/source | Multi-label pairs / candidate pairs | Fraction |
|---|---:|---:|
| 1/SREDFM | 0 / 2,399 | 0% |
| 2/SREDFM | 0 / 658 | 0% |
| 2/REDFM | 2 / 323 | 0.6192% |
| 2/Re-DocRED | 618 / 39,180 | 1.5773% |
| 2/KLUE-RE | 0 / 82 | 0% |
| 2/WebRED | 0 / 53 | 0% |

These are **consumed trial-sample fractions**, not full-corpus prevalence or evidence that an unobserved
multi-label relation cannot occur. The denominator includes each source's valid negative candidates:
Re-DocRED is exhaustive, WebRED is rated-only, and unknown silver pairs are absent. Counts aggregate the
last cumulative loader snapshot once, rather than summing repeated metrics snapshots.

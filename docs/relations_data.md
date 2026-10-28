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

Unannotated SREDFM pairs remain unknown. REDFM's publisher describes human-filtered candidate triples, **not exhaustive document annotation**, so unannotated REDFM pairs also remain unknown unless a separately reviewed exhaustive subset is identified. Re-DocRED's revised document annotation supports the training caller's document-level absent-relation negatives; WebRED negatives are only for each human-rated candidate assertion, and KLUE negatives are only the released labelled entity pair.

The preparation driver selects the 200 smallest SHA-256 ranks for each language from accepted SREDFM test records. The rank input is `dre-llm-eval-2026-10-14:LANGUAGE:DOCID`; ranking is deterministic and independent of source file order. Candidate files are `/llm_eval/LANGUAGE.candidates.jsonl`.

The selected diagnostic languages are **ca, el, hi, ja, ko, nl, pl, pt, ru, sv, vi**.
Korean has KLUE public dev but no independent public labelled test. SREDFM cannot
supply languages absent from its release; no generated translations/templates
substitute for real source records.

LLM checking is filtered silver, not human gold or exhaustive annotation. Verdicts
judge released assertions against the supplied immutable source only. Unsupported
assertions are removed; empty supported lists remain traceable unknown-coverage
documents, not exhaustive negatives. Agreement is not extraction F1.

Aggregation verifies current candidates against the checksum-frozen judged batches **before opening any checked output shard**. The document set, language, exact text, entities/mentions and ordered directed candidate labels must match; changed, missing or extra assertions/documents are errors. Candidate records are retained in memory after this comparison, so publication cannot reread a regenerated candidate file and accidentally attach an old positional verdict to a different assertion.

### Checked diagnostic binding

The2200-document set has200 per language. Its fixed
[prompt](../data/llm_eval/PROMPT.md) has SHA256
`e06deda31767470cce2ca7ddfecf03f132aa31cb6f5844e92f111f455343e92c`;
the [verdict schema](../data/llm_eval/verdict.schema.json) and complete candidate-ID
binding reject missing/duplicate/malformed decisions before publication.
[The report](../data/llm_eval/report.json) retains counts/provenance, and
[cost metadata](../data/llm_eval/cost.json) uses null for unavailable measurements.
Checked shards preserve raw text, exact offsets, native labels and CC BY-SA
attribution, including documents without supported relations. They are diagnostics,
not native selection gold or exhaustive end-to-end F1.

## Production training loader

`src/train/production_data.rs` reads prepared JSONL without loading a corpus into memory. `LoaderConfig.prepared_root` points to `prepared/`, `checked_root` to `llm_eval/checked/`, and `tokenizer_config` to the production tokenizer JSON configuration (the CPU fixture configuration is `crates/dre-text/tests/fixtures/fixture_unigram_4099.json`). `Loader::discover` scans train, native validation and checked shards to establish a stable namespaced ontology before model initialization; native tests are not read. `ProductionExample` keeps the entire original `Record`, including licence and WebRED vote/candidate metadata, token IDs/raw offsets/NFC alignment, all entity mentions, document-local gold annotations, and unique directed candidate pairs.

Candidate semantics are deliberately source-specific:

- **SREDFM / REDFM:** only released annotated pairs. No inverse pair, entity Cartesian product, or unknown-pair negative is added. Empty filtered-silver records have no candidates and are counted/skipped during training.
- **WebRED:** only the released human-rated assertion's directed pair; `NO_RELATION` applies to that rated candidate, not every entity/predicate combination. The candidate predicate and votes remain in the record metadata.
- **KLUE:** only the released labelled subject/object pair, including its explicit native negative.
- **Re-DocRED:** all ordered distinct entity pairs. A pair without a released label receives explicit `NO_RELATION`; multiple positive labels on a pair are all retained. Existing annotated pairs are never overwritten by an absent-relation negative.
- **LLM-checked silver:** the same annotated-only rule as SREDFM, including zero-candidate documents. Checking does not make annotation exhaustive.

Every gold label is retained; separate annotated evidence spans remain separate gold annotations rather than becoming an invented contiguous evidence range. The training caller must group gold by pair and label, so multiple evidence spans do not overweight a label and co-labels are not negatives.

Training phase 1 automatically advances from the unique SREDFM warm-start (at most 3M documents and the configured warm-start token budget) to consolidation; phase 2 starts consolidation on the same prepared records. Required `LoaderConfig` fields `warm_start_tokens`, `phase1_consolidation_tokens` and `phase2_consolidation_tokens` independently set these token caps. The full-scale caller defaults are **500M / 100M / 100M**; measured shorter runs can scale phase-1 warm-start/consolidation together at **5:1** so the baseline sees gold sources before freezing, without consuming phase 2's separate budget. A zero budget explicitly skips its stage. Budget fields are saved in loader checkpoints and compared exactly on restore; missing fields never silently choose new caps.

Warm-start language quotas use `n^0.3`, water-fill against unique shard availability and the 15% ceiling, and never rewind a shard to fill a silver quota. Consolidation chooses sources by consumed-token fairness at **35/20/20/15/10% SREDFM/REDFM/Re-DocRED/KLUE/WebRED**, languages by `n^0.3` document fairness (15% ceiling within SREDFM), and stops at its training phase's configured cap. Non-silver sources stop after 20 passes; their remaining unspent share of that phase-specific budget transfers to SREDFM. SREDFM has at most one consolidation pass. A final whole document may cross the token budget; no record is truncated. Tiny input subsets with fewer than seven SREDFM languages explicitly report that the language ceiling is infeasible. Quota/corpus exhaustion ends the stage rather than inventing documents.

The scheduler's SplitMix64 state, SHA-256 shard inventory, committed byte/line offsets, completed passes and stage/phase counters are serializable in `LoaderState`. A deterministic **16-batch bucketing pool** groups nearest token-length (64-token) and candidate-count (16-pair) buckets around the oldest pending draw, preventing starvation. Every pending pool member is checkpointed by immutable shard/byte reference, mixture stage and draw sequence, then re-tokenized on restore. Phase/stage counters include sampled pending records; `emitted_documents`, `emitted_tokens` and realized per-source/language document/token/multi-label counts cover only batches delivered to training.

The input files, ontology and configuration must remain unchanged on restore. CPU workers use a bounded job channel and ordered per-shard prefetch (at most `2 * workers` outstanding records per shard). A background producer prepares batches while the caller trains, with one ready batch and one in flight in addition to the bucket pool. Only a delivered batch's state is visible to checkpoints; speculative future batches are safely discarded/replayed. Output order and counters do not depend on thread completion order. Oversized documents are skipped with `over_encoder_max_tokens`; no-candidate training documents use `no_annotated_candidates_unknown_not_negative`. Annotation or tokenizer failures return errors, never repaired spans.

Ontology and counts are cached under `$XDG_CACHE_HOME/dre/production-data/` (otherwise `~/.cache/dre/production-data/`), not inside prepared datasets. Cold discovery streams each relevant shard once, computing SHA-256, labels and counts together. Content metadata is keyed by checksum; a canonical path/size/nanosecond-mtime index reuses those checksums for immutable shards. Changed files are rehashed/reparsed, and restore rejects changed training inventory/checksums. Cache publication is atomic across processes. This avoids reparsing the full corpus for each tuning trial.

`fixed_validation(config, ontology, per_shard)` returns `ValidationSet { examples, skipped }` and takes the lowest deterministic seeded identity-hash ranks independently from each native validation and checked-language shard. It never opens native test shards; the explicitly approved LLM-checked diagnostics retain their original `split: test` provenance. Selection is independent of JSONL order and training RNG; checked empty-relation documents remain present. The size parameter is an upper bound per shard. Selected documents over encoder capacity are omitted, never truncated, and counted under `skipped["over_encoder_max_tokens"]`. CPU-only fixture coverage is in `tests/production_data.rs` (span/NFC mapping, exact serialized resume with a nonempty pool through a stage boundary, token/language mixture tolerance, source-specific negative semantics, checked/native validation isolation, training/validation overlength accounting, 20-pass exhaustion, checksum-cache invalidation and multi-label preservation).

The returned collection contains two reporting strata, not a combined checkpoint-selection score: the training loop uses only native `split: validation` records to select checkpoints. The TEST-derived LLM-checked records are diagnostic-only and are evaluated when a new native-validation best checkpoint is saved. They do not influence stopping, thresholds, hyperparameters or model selection and are not described as an untouched independent test.

The final-report evaluator explicitly opens native test through
`eval_modes --split test`; fitting, thresholds and checkpoint selection never do.
Some test documents supplied checked side diagnostics, so disclose that overlap.
Historical once-only reports remain source/evidence locators, not native-v10
metrics or instructions to repeat test evaluation. Retain test-path isolation,
hash-order invariance, split rejection and exclusions without replacement.

### Physical token/candidate microbatches

`src/train/production_packing.rs` plans physical microbatches on the CPU without changing the logical examples or supervision. `plan_microbatches(lengths, candidates, limits)` returns `PlannedMicrobatch` placements whose indices refer to the original example slice. First-fit decreasing uses the dominant normalized token/slot resource, and every ordinary packed row obeys both `row_tokens` and `row_slots`. Rows are grouped only within the same power-of-two padded-token and candidate-count shape classes, so sparse rows are not padded to an unrelated dense document's huge slot axis.

`MicrobatchLimits.max_padded_tokens` and `max_padded_slots` constrain actual physical **B × T** and **B × M**, including padding, rather than just sums of real tokens/candidates. A document exceeding a row target gets its own complete row, but similar-shaped rows still share a physical microbatch whenever both padded budgets permit. Only a document that individually exceeds a **physical** budget forces an isolated one-row microbatch. `oversized_document: true` means a plan contains at least one such row-target or physical exception; it does not imply the plan has only one row. Native pairs and labels are never truncated or split. Exceeding the encoder's `max_document_tokens` is an explicit indexed input error. Token padding reuses the existing length-bucket rule and never crosses the encoder maximum solely to complete a bucket. The caller accumulates the complete logical relation/evidence objective across returned microbatches.

The initial runtime targets are `row_slots = 512`, `max_padded_tokens = 8192`, and `max_padded_slots = 2048`, independently configurable by the training caller. `tests/production_packing.rs` covers both-resource first-fit behavior, padded physical caps, highly skewed slot counts, grouped long/candidate-heavy rows, isolated physical exceptions, exact zero-candidate shapes, overflow-safe limits and deterministic lossless placements. In particular, 33 sparse rows of 544–704 tokens under 16K-token/8K-slot physical caps become six shape-compatible plans rather than 33 one-document plans. These planner tests create no GPU tensors.

## Fixtures

`tests/fixtures/relation_native.json` contains small real publisher examples from the pinned SREDFM/REDFM, Re-DocRED, KLUE and WebRED files and the pinned SREDFM predicate inventory, including released Re-DocRED punctuation-spacing differences and repeated WebRED entity markers. `tests/fixtures/webred_frames.tfrecord` contains the first three frames from the pinned WebRED 5 release. Combined fixtures are under 1 MB. Their dataset licences and attribution are the same as their source inventory. `tests/relation_conversion.rs` exercises JSON round-trips, exact multilingual source slices, inclusive Korean endpoints, repeated-offset rejection, WebRED marker removal and corrupted TFRecord rejection, and NFC/identity/near-duplicate training exclusion. Tests are CPU-only.

## Prepared inventory

The frozen family snapshot and all80 native source/language/split shards are
indexed in [relations_manifest.json](../data/relations_manifest.json).
[relations_conversion.json](../data/relations_conversion.json) retains per-shard
counts/rejections/exclusions and checksums. A missing publisher split is not a
fabricated empty shard; publisher-filtered empty silver is not negative data.

## Production supervision and multi-label pairs

The streaming training loader preserves source-native label names, every retained record's licence, and all
released relation/evidence annotations. Unannotated SREDFM/REDFM and LLM-checked candidate pairs are unknown,
not `NO_RELATION`; WebRED negatives are only the released human-rated candidates. Re-DocRED supplies
exhaustive directed entity-pair negatives. Provided entities are used; no entity strings are generated.

Several native relations can label the same directed pair. The phase-1 baseline's
categorical diagnostic target is uniform over distinct labels; native phase2
instead optimizes the exact union event `-log(sum p_gold_label)`, not their mean
NLL. Disjoint evidence annotations stay separate; never invent an interval spanning
unannotated text. See [joint likelihood](references/joint_circuit.md).
Distinct raw evidence annotations can map to the same token interval after normalization widens their
boundaries. The loader coalesces identical mapped `(subject, object, label, token evidence span)` targets
before constructing losses; different mapped evidence intervals and co-labels remain distinct, and the
immutable record retains every original raw-byte evidence annotation.
Checkpoint pending entries store source positions rather than mapped gold annotations; restore rereads
the immutable records through the same preparation path, including this coalescing step.
At validation a single predicted gold label is one true positive; other gold positive labels for that pair
remain false negatives. A wrong positive contributes one false positive and all gold labels remain false
negatives. This is a categorical sampled relation with a union-event target, not
an alternate Bernoulli output architecture.

Production metrics expose, for each phase/stage/source/language, `candidate_pairs`, `multilabel_pairs`,
`documents` and `multilabel_documents` in `data_mix.strata`; the measured multi-label pair fraction is
`multilabel_pairs / candidate_pairs`. No full production run fraction is reported before real consumption.
The fixed validation subset retains native source/language/split slices and LLM-checked diagnostics; test
splits are never loaded for training or checkpoint selection. See
[`benchmarks/prod_training.md`](benchmarks/prod_training.md) for restart and long-document policy.


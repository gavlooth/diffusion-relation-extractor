# Production tokenizer corpus and artifact

The target is the approved [data plan §1.3](data_sources.md#13-exact-proposed-tokenizer-training-plan): **10,000,000 unique NFC lines**, with 8,000,000 FineWeb-2 / 1,000,000 English FineWeb / 1,000,000 Wikipedia. Large files live on the Spark under `~/data/dre/tokenizer/`, not in this repository. The trainer and data preparation are CPU-only; run at `nice -n 10`, restricted to at most 12 cores.

**Current artifact status: complete.** The Spark produced the exact ten-million-line sample and trained the real 131,072-piece Unigram model. [`models/tokenizer/tokenizer.model`](../models/tokenizer/tokenizer.model) is **2,682,509 bytes**; its runtime checksum config is [`tokenizer.json`](../models/tokenizer/tokenizer.json). [`data/tokenizer_manifest.json`](../data/tokenizer_manifest.json) records all 2,238 downloaded shard checksums, source pins/licences, selected strata, frozen exclusions, training outputs and checks. Large training/provenance files remain on the Spark.

## Immutable sources and licences

| Source | Revision | Release/snapshot | Database licence |
|---|---|---|---|
| `HuggingFaceFW/fineweb-2` | `af9c13333eb981300149d5ca60a8e9d659b276b9` | v2.1.1 | ODC-BY 1.0 |
| `HuggingFaceFW/fineweb` | `9bb295ddab0e05d785b879661af7260fed5140fc` | Pinned `sample/10BT` train shards | ODC-BY 1.0 |
| `wikimedia/wikipedia` | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | 2023-11-01 | CC BY-SA 3.0 and GFDL (publisher card) |

Database licences do not replace underlying websites' text rights. Wikipedia attribution is retained through page URLs and IDs. Sources/licences remain separate in the manifest; the aggregate is not exclusively ODC-BY. No MultiTACRED/LDC data or mREBEL checkpoint is used.

## Bounded audit and sampling

`scripts/build_tokenizer_corpus.py collect` enumerates every published filtered-train partition. It excludes FineWeb-2 `_removed` and test shards, chooses one shard per FineWeb-2/Wikipedia partition and two English FineWeb shards by seed-hash order, downloads only those shards through Hugging Face, and hashes the downloaded bytes.

The completed audit covers **1,913 FineWeb-2 partitions** (including 43 `und_*` script partitions not listed as named language configs), **323 Wikipedia language partitions**, and **two English FineWeb shards**: **2,238 downloaded shards**. The completed cross-source unique candidate pool contains 33,276,638 FineWeb-2, 2,447,148 FineWeb, and 8,311,001 Wikipedia lines before final evaluation/page-family exclusions and source-budget conditioning. These are candidate-pool counts, not the final training sample.

The pool is bounded: at most 16,000 lines per Latin FineWeb-2 partition, 300,000 per other FineWeb-2 partition, 1,250,000 per English FineWeb shard, and 50,000 per Wikipedia partition. These are bounded prefixes of seed-selected shards, **not a census or uniform sample of every sentence in the multi-terabyte corpora**. The manifest records full shard row counts, audited row/line counts, limits, and confirmed partition exhaustion. Temperature weights use measured unique, post-filter counts **within this explicit pool**. Empty post-filter partitions get no weight. Source language codes are mapped consistently where possible, including Farsi `fas`, Mandarin Chinese `cmn`, Japanese `jpn`, Korean `kor`, and historical Wikipedia language aliases.

Training views are NFC-only. Case, accents, full-width characters, tabs, CR, leading/trailing/repeated spaces, and joiners are retained. LF is the actual training-record boundary; long lines are divided at valid UTF-8 boundaries into windows of at most 16,384 bytes without discarding their tails. Cross-source SHA256 deduplication selects provenance by `(source, language, shard, row, line)` ordering, independent of download completion order.

Mixed-script classification examines the **complete source document**, so different scripts on separate lines still enter the mixed stratum. A secondary script must contribute at least 15% of script-bearing characters and at least eight characters; Japanese Han/Hiragana/Katakana are combined. FineWeb-2 documents with at least two distinct publisher GlotLID language hypotheses scoring ≥0.15 are conservatively mixed/unresolved, including same-script candidates. Scores are classifier uncertainty, not measured language fractions; this heuristic does not guarantee detection of every same-script switch.

The finalizer re-audits unknown-language script partitions through one streaming primary-key scan. It does not repeatedly sort the full unknown-language partition for each 1,000-line batch.

Finalization verifies the exact `(source, shard path)` set against the pinned inventory; an equal
number of wrong or stale shards is not a completed audit.

Allocation starts with `n_script^0.3`, then conditional `n_language,script^0.3`, with the specified minima, caps, and measured unique capacities. Proportional conditioning enforces source budgets, script bounds, language caps and unique cell capacities before integer allocation. This avoids flat unconditioned L1 optima that could arbitrarily remove tail languages when English is forced to one million lines. Integer allocation minimizes deviation from conditioned weights while enforcing exactly 80/10/10, Latin ≤30%, Han/other single scripts ≤12%, English ≤10%, other languages ≤8%, 1% regression-script minima up to available capacity, and 2% mixed-script reservation up to capacity. English Wikipedia (including `simple`) is ineligible because the fixed one-million-line FineWeb budget already exhausts the English cap. Infeasible production allocations fail rather than repeating tiny corpora or reducing the line count. Shortfalls refer to audited-pool capacity, not unmeasured publisher-wide capacity.

Selection and external shuffle use seed **20261014**, ranking unique lines by seed-prefixed SHA256. `tokenizer-provenance.jsonl` records source, language, script, page URL/ID, immutable shard path, row/window coordinates, and normalized text checksum for every selected line. Full text and the per-line sidecar stay on the Spark.

## Evaluation decontamination

`finalize` requires all partition audits and a nonempty index of every raw held-out document, including rejected annotations and publisher-quality-filter rejections. The relation index contains all REDFM/SREDFM validation/test, Re-DocRED validation/test (the complete original DocRED dev family), KLUE-RE dev, and WebRED5 texts. LLM-checked evaluation candidates drawn from those SREDFM test documents are already excluded.

The finalizer removes exact NFC line matches, released source IDs, source URLs (including non-Wikipedia WebRED URLs), and Wikipedia source URLs derived only from real released titles. `expand_eval_wikipedia_links.py` builds translated-page exclusions from [Wikimedia's pinned **2026-10-01 SQL metadata dumps**](https://dumps.wikimedia.org/backup-index.html): `page_props` for every corpus Wikipedia language, plus `page`/`redirect` metadata only for held-out source URLs without QIDs. It downloads **no article bodies or whole Wikidata dump**, never executes downloaded SQL, verifies publisher size/SHA1 and records SHA256, and uses at most two simultaneous bulk downloads (publisher limit: three connections). Interrupted large transfers resume the same pinned object with curl. The API/Query-Service approach was discarded after persistent HTTP429 responses despite honouring the published cooldowns.

[`page_props.wikibase_item`](https://www.mediawiki.org/wiki/Manual:Page_props_table) supplies QID-to-page-ID mappings. Corpus exclusions match `(Wikipedia partition, numeric page ID)`, not only current titles; [page IDs are stable across edits and renames](https://www.mediawiki.org/wiki/Manual:Page_table#page_id). They can change after deletion/restoration, so current metadata is not claimed to reconstruct every historical deleted page. Real released source URLs/titles are also excluded. Unresolved source URLs are explicitly listed in companion manifests, never assigned fabricated QIDs. Wikipedia metadata follows its publisher's CC BY-SA/GFDL terms; [Wikidata structured QID facts are CC0](https://www.wikidata.org/wiki/Wikidata:Copyright).

`eval-wikipedia-links.jsonl` covers known and resolved QID families. `eval-web-wikipedia-links.jsonl` records `source_url`, `source_id`, `urls`, and translated `page_refs` for missing-QID source URLs, including Re-DocRED and WebRED. Each companion `.manifest.json` is written atomically after the JSONL and includes its checksum, pinned metadata inputs and download hashes. The `mode='urls'` companion is the completion signal used by relation preparation.

The definitive supplemental SHA256 is `c6c3e9e646ed6f78e2497c3171cc03133e5f8f71cdd629452a3962c0a2dc1008`: **90,170 QID families**, **1,334,900 translated page references**, **2,583 source URLs**. Title lookup decodes publisher HTML entities; given numeric REDFM/SREDFM page-ID prefixes are also checked against pinned `page_props`. The released example `ar:2205281-0 / Q202712` matches both the pinned property dump and the primary Wikipedia API. Across 112,532 known release page-ID/QID pairs, 111,051 matched current pinned metadata. Exact title/URI pairs from already downloaded, checksum-verified SREDFM train metadata resolve additional old identities without guessed names or new article downloads. **68 URLs remain without an authoritative QID** in these available sources: their real URLs/text are still excluded, but complete historical translated-family exclusion for them is not claimed.


Tokenizer diagnostics reserve at least 200 unique real lines from every §1.1 regression language plus 200 additional mixed-script lines. Their **complete source documents** are removed from the training pool. These are tokenization/offset diagnostics, not extraction gold sets. Finalization rolls back candidate-database filtering after writing artifacts, so failed/repeated finalization does not accumulate old diagnostic exclusions.

Diagnostic document reservation uses immutable `(source, shard, row)` coordinates for every selected
line, plus publisher document IDs where present (Wikipedia IDs remain language-partition scoped).
Missing IDs do not merge unrelated documents into a single empty-ID document. These builder fixes do
not regenerate or change the already published tokenizer, corpus manifest, or historical measurements.

## Spark commands

Use `~/data/dre/venv` with `huggingface_hub`, `pyarrow`, `pycountry`, `regex`, and `scipy`. The system curl is used for resumable metadata downloads. The Python SentencePiece package does not supply the production trainer.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0-11 nice -n 10 \
  ~/data/dre/venv/bin/python scripts/build_tokenizer_corpus.py collect

taskset -c 0-11 nice -n 10 ~/data/dre/venv/bin/python \
  scripts/expand_eval_wikipedia_links.py \
  --heldout ~/data/dre/relations/heldout_texts.jsonl \
  --source-manifest data/relations_manifest.json

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0-11 nice -n 10 \
  ~/data/dre/venv/bin/python scripts/build_tokenizer_corpus.py finalize \
  --heldout ~/data/dre/relations/heldout_texts.jsonl \
  --heldout-links ~/data/dre/tokenizer/eval-wikipedia-links.jsonl \
  --heldout-links ~/data/dre/tokenizer/eval-web-wikipedia-links.jsonl \
  --manifest ~/data/dre/tokenizer/tokenizer_manifest.json
```

Add any additionally acquired evaluation source documents as another `--heldout` before training. Starting a downloader is not completion.

Deploy/build from the local repository with the required helper:

```sh
./scripts/remote.sh env CARGO_BUILD_JOBS=12 taskset -c 0-11 nice -n 10 \
  cargo build --release -p dre-text --bins
```

On the Spark, use vendored `sentencepiece-sys` `out/bin/spm_train`, with its `out/lib` in `LD_LIBRARY_PATH`, and run `taskset -c 0-11 nice -n 10 target/release/train_tokenizer --spm-train <vendored-out>/bin/spm_train --input ~/data/dre/tokenizer/tokenizer-nfc-10m.txt --output-dir ~/data/dre/tokenizer/model --name tokenizer --vocab-size 131072 --threads 12`. The binary streams NFC, uses all ten million lines without internal re-sampling/shuffle, all normative flags, a hard vocabulary limit, 4,000,000 seed pieces, and maximum line length 16,384. It retains `.vocab`, loads through actual `dre-text` contract checks, checks the requested piece count, and writes the runtime checksum config. Trainer/runtime sources are vendored **SentencePiece 0.2.1** from Rust `sentencepiece` **0.14.0**; `spm_train --version` was exercised remotely and reported 0.2.1.

Run `target/release/check_tokenizer <model-config.json> ~/data/dre/tokenizer/tokenizer-heldout.jsonl <report.json>`. It uses the real Rust tokenizer/offset implementation, requires exactly 131,072 IDs and 256 byte pieces, checks checksum/special-ID ordering, all Unicode/whitespace/control-string probes and raw-offset coverage, and reports per-language/script bytes/token, characters/token, byte-fallback share, and token/character inflation relative to English. Inflation is a text-fragmentation statistic, not a matched-translation semantic-length comparison. Literal U+2581 decodes as a space through SentencePiece serialization, while raw offsets preserve it; no literal decode round-trip is claimed for that case.

## Produced artifact and exercised checks

The final sample has exactly **8,000,000 FineWeb-2 / 1,000,000 FineWeb English / 1,000,000 Wikipedia lines**, across **1,851 language labels**. The real integer allocation met every script/language minimum and cap; no measured-pool shortfalls were reported. Mixed-script reservation is exactly 200,000 lines. The full-document audit found 225,462 mixed/ambiguous documents. Decontamination indexed 135,986 evaluation documents, removed 457 exact normalized-line matches and 602,344 translated Wikipedia lines, in addition to source-ID/URL exclusions.

| Artifact | SHA256 |
|---|---|
| `models/tokenizer/tokenizer.model` | `84b3a1e92342bfc6792fed0b2caa601a6039765c7ac345ab80171e6381b24907` |
| Runtime vocabulary identity (not the scored `.vocab` file hash) | `379c7b50ecd492177e6b3a65ecc29924f3f002cc2c4131d8782e5ee24bf6360c` |
| Spark `tokenizer-nfc-10m.txt` (4,371,045,289 bytes) | `2a5816fc5a4ced46f12808e464ea122fec919f5ea90c538c23e0a2c6fff5e071` |
| Spark `tokenizer-provenance.jsonl` | `20584393471a26c0441576ea328903f7a10bf72198c43da17326ed79771f8f0d` |
| [Production diagnostics JSON](../data/tokenizer_metrics.json) | `58445f4cdd26890543da0f7c797699a1f1d4f9ff31308e88789427162f732c71` |

Both `train_tokenizer` and `check_tokenizer` exited **0** on the Spark. Checks loaded the published model through `dre-text` and confirmed **Unigram**, **256 byte pieces / byte fallback**, **identity normalization**, **no whitespace removal**, **no dummy prefix**, **131,072 IDs**, and special IDs `<unk>=0`, `<bos>=1`, `<eos>=2`, `<pad>=3`, `<doc>=4`. All **11 Unicode/whitespace/control-string edge probes** and raw-offset coverage checks passed. The diagnostic file contains exactly **5,000 unique real held-out lines**: 200 for each of the 24 regression languages and 200 additional mixed-script lines. Their complete source documents were excluded from training. Every regression language had **zero unknown tokens**.

The following measurements aggregate all 5,000 diagnostic lines by their source-document script stratum; mixed-document lines remain in `Mixed` even when the individual line uses only one script. Byte fallback is the percentage of emitted tokens that are byte pieces, not the percentage of input bytes. Small Cyrillic/Common groups come from the additional multilingual diagnostics and are not broad script estimates. The JSON also records every regression language separately, characters/token and token/character inflation relative to English.

| Script stratum | Held-out lines | UTF-8 bytes/token | Byte fallback |
|---|---:|---:|---:|
| Arabic (`Arab`) | 549 | 4.952 | 0.0743% |
| Armenian (`Armn`) | 185 | 6.635 | 0% |
| Bengali (`Beng`) | 190 | 9.075 | 0% |
| Cyrillic (`Cyrl`) | 1 | 3.346 | 0% |
| Devanagari (`Deva`) | 156 | 8.128 | 0% |
| Ethiopic (`Ethi`) | 121 | 5.896 | 0.0760% |
| Georgian (`Geor`) | 183 | 8.707 | 0.0390% |
| Greek (`Grek`) | 168 | 5.713 | 0% |
| Hangul (`Hang`) | 134 | 3.380 | 3.3147% |
| Han (`Hani`) | 178 | 3.203 | 6.1117% |
| Hebrew (`Hebr`) | 181 | 4.543 | 0% |
| Japanese (`Jpan`) | 180 | 4.036 | 2.5851% |
| Khmer (`Khmr`) | 172 | 11.029 | 0.0322% |
| Lao (`Laoo`) | 149 | 9.253 | 0.0145% |
| Latin (`Latn`) | 1,488 | 2.629 | 2.2815% |
| Mixed | 624 | 4.907 | 3.7243% |
| Tamil (`Taml`) | 172 | 10.267 | 0% |
| Thai (`Thai`) | 165 | 9.160 | 0.0782% |
| Common (`Zyyy`) | 4 | 1.857 | 0% |

These are measured diagnostics, not a claim of equal fragmentation across languages. For example, Vietnamese has 7.7791% byte fallback on its 200 lines, compared with 5.8547% for Chinese, 3.1285% for Korean, 2.3363% for Japanese and 0% for English. No fallback-share acceptance threshold was specified; the complete values are retained rather than hidden.

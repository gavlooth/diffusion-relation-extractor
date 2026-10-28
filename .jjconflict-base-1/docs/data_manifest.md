# Production data manifest

Machine-readable inventories contain immutable source revisions/snapshots, licences, file sizes and SHA256 checksums. Large data stays on the DGX Spark under `~/data/dre/`; repository files are manifests, code, documentation and small model/evaluation artifacts only.

| Inventory | Contents |
|---|---|
| [Tokenizer manifest](../data/tokenizer_manifest.json) | Completed 10,000,000-line sample, FineWeb-2/English FineWeb/Wikipedia shard pins/checksums, selected strata, training/model/config hashes and exercised checks. |
| [Tokenizer exclusion manifest](../data/tokenizer_exclusion_manifest.json) | Frozen metadata snapshot, every downloaded Wikipedia SQL/status SHA256, pinned exact-title fallback inputs, resolved families and explicitly unresolved URLs. |
| [Tokenizer diagnostics](../data/tokenizer_metrics.json) | Actual contract checks, 11 edge probes, and per-language/script fragmentation and byte-fallback measurements on 5,000 held-out lines. |
| [Relation manifest](../data/relations_manifest.json) | Acquired REDFM/SREDFM, Re-DocRED, KLUE-RE and WebRED5 releases with downloaded file checksums and separated licences. |
| [Relation conversion](../data/relations_conversion.json) | Real source conversion counts, rejected records, held-out-source exclusions and prepared shard hashes. |
| [LLM evaluation report](../data/llm_eval/report.json) | Recorded gold-less evaluation checks; companion [cost/model record](../data/llm_eval/cost.json) and [prompt](../data/llm_eval/PROMPT.md). |

Tokenizer acquisition, sampling, trainer flags, runtime contract checks and known metadata limitations are documented in [tokenizer corpus](tokenizer_corpus.md). Relation acquisition/conversion is documented in [relation data](relations_data.md).

The tokenizer sources are pinned to FineWeb-2 `af9c13333eb981300149d5ca60a8e9d659b276b9`, FineWeb `9bb295ddab0e05d785b879661af7260fed5140fc`, and Wikipedia `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` / **2023-11-01**. Both FineWeb databases are ODC-BY 1.0; Wikipedia's publisher card lists CC BY-SA 3.0 and GFDL. Underlying website text rights are not replaced by database licences. MultiTACRED is excluded for lack of an LDC licence; CrossRE is excluded because GPL-3.0 was not approved.

Evaluation-family metadata uses checksum-verified **2026-10-01** Wikipedia `page_props`, `page` and `redirect` SQL dumps plus exact title/URI pairs from pinned SREDFM metadata. Downloaded SQL is never executed. The frozen supplemental exclusion SHA256 is `c6c3e9e646ed6f78e2497c3171cc03133e5f8f71cdd629452a3962c0a2dc1008`; it covers 90,170 QID families and 1,334,900 translated page references across 323 Wikipedia partitions. Real URLs/text remain excluded for 68 sources without an authoritative QID, but complete historical translated-family exclusion for those sources is not asserted. Current page IDs are stable across moves/edits, not guaranteed across deletion/restoration.

The completed tokenizer artifact is [`models/tokenizer/tokenizer.model`](../models/tokenizer/tokenizer.model), **2,682,509 bytes**, SHA256 **`84b3a1e92342bfc6792fed0b2caa601a6039765c7ac345ab80171e6381b24907`**, with [`tokenizer.json`](../models/tokenizer/tokenizer.json) as its runtime checksum config. Its real Spark training used 12 CPU threads at nice 10, no GPU. `train_tokenizer` and `check_tokenizer` both exited 0; the model has 131,072 Unigram pieces with byte fallback and the exact normalization/whitespace flags. The final source counts are 8,000,000 FineWeb-2, 1,000,000 English FineWeb and 1,000,000 Wikipedia lines. Per-script results and caveats are in [the tokenizer corpus report](tokenizer_corpus.md#produced-artifact-and-exercised-checks).

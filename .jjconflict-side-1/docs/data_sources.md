# Current data sources and licences

Immutable revisions, file hashes, prepared counts and artifact identities live in
[data manifests](data_manifest.md), [tokenizer corpus](tokenizer_corpus.md) and
[relation preparation](relations_data.md). Those ledgers, not publisher rounded
sizes, identify actual inputs. Public download access does not establish lawful
training, redistribution or distillation rights.

## Tokenizer corpus and contract

The completed sample has10,000,000 unique NFC lines:80% FineWeb-2 filtered train,
10% English FineWeb train and10% Wikipedia article text. FineWeb-2 excludes
English. The [corpus record](tokenizer_corpus.md#immutable-sources-and-licences)
pins exact releases/licences; underlying websites retain their text rights.

The runtime tokenizer is SentencePiece0.2.1 Unigram, exactly131072 IDs including
five special/control pieces and256 byte pieces. External NFC retains raw-byte
alignment; internal normalization is identity, byte fallback is on, whitespace
collapse/dummy prefix are off. Case, accents, joiners and full-width characters
stay intact. `<doc>` is inserted out-of-band, not matched as source annotation.

Sampling uses measured unique post-filter capacities, script weights `n^0.3` then
language-within-script weights `n^0.3`, deterministic seed20261014 and no
replacement. Preserve80/10/10 source budgets, Latin≤30%, Han/other single
scripts≤12%, English≤10%, other languages≤8%, available1% regression-script
minima and2% mixed-script reservation. Unattainable quotas are reported, never
filled with fabricated content or repeated tail examples. Japanese Han/Kana and
Korean keep distinct strata; code-switching is not silently relabelled Latin.
These are project sampling choices, not the [mT5 recipe](https://aclanthology.org/2021.naacl-main.41/).

Exclude all native validation/test sources and translated page families before
sampling. Raw source, NFC training view, per-line provenance and checksums remain
distinct. The measured pool is not a census/uniform sample of entire web corpora.
See the corpus record for unresolved family identities and exclusion limits.

## Relation sources

| Retained source | Native annotation semantics | Licence contract |
|---|---|---|
| [SREDFM](https://huggingface.co/datasets/Babelscape/SREDFM) |18-language silver Wikipedia relations; only released pairs, unannotated pairs unknown; no gold evidence |CC BY-SA4.0 dataset; publisher loader code is separately Apache2.0 |
| [REDFM](https://huggingface.co/datasets/Babelscape/REDFM) |7-language human-filtered candidate triples, not exhaustive all-pair labels; ar/zh have no train partition |CC BY-SA4.0 dataset; preserve text attribution |
| [Re-DocRED](https://github.com/tonytan48/Re-DocRED) |English revised document-level/coreference relations with exhaustive pair negatives; evidence sentence lists are partial |MIT repository; source Wikipedia rights/attribution still apply |
| [KLUE-RE](https://github.com/KLUE-benchmark/KLUE/tree/main/klue_benchmark/klue-re-v1.1) |Korean released subject/object pair, including explicit no_relation; public dev is validation, not independent labelled test |CC BY-SA4.0 |
| [WebRED](https://github.com/google-research-datasets/WebRED) |English human-rated candidate assertions;2+1 train/5 test; negative applies only to rated candidate |CC BY4.0 data; underlying web text rights remain separate |

Namespaces remain source-native even where labels originate from the same
Wikidata property. A sentence containing a relation is not automatically gold
evidence. Evidence sentence IDs are not minimal phrase spans; empty evidence is
unknown, not absence. Distant labels stay marked silver and translations stay
marked translated. Publisher token/code-point offsets convert to exact half-open
UTF-8 byte spans on the immutable common-format source.

CrossRE is excluded because GPL3.0 was not approved. MultiTACRED is excluded for
lack of an LDC licence. No mREBEL checkpoint, generated translation, synthetic
relation template or ungrounded generated entity name substitutes for source
annotations. Re-DocRED and original DocRED families are not independent datasets.

## Evaluation and rights

Primary evaluation uses strict native source-rated relations and selected raw
spans (or supplied IDs in provided mode). Unknown/unmapped pairs are unscored,
not invented negatives. Validation selects checkpoints; native test is never
fitting data. LLM-checked silver is filtered diagnostic data, not human gold,
exhaustive annotation or an untouched independent test. Preserve candidate/verdict
checksum binding and disclose overlap with historical views.

Keep source URL/ID, crawl/snapshot date, licence notices, revision, hash and
conversion provenance. ODC-BY/CC0 database or metadata licences do not relicense
every underlying web page or erase personal-data obligations. Respect applicable
opt-outs/takedowns. Corpus sizes and tokenizer fragmentation are not model quality
measurements, and multilingual input support does not promise equal extraction
accuracy across languages.

# H027 checkpoint5904 lost-gold breakdown — KILLED

| Cohort | Near EMPTY/gold | Far EMPTY/gold | Far−near [95% CI] | `decide.mjs` |
|---|---:|---:|---|---|
| Native | 35/154 (22.7%) | 23/121 (19.0%) | -3.72 pp [-18.72, 12.11] | **KILLED** |
| ReDocRED | 290/706 (41.1%) | 325/646 (50.3%) | 9.23 pp [-0.21, 19.14] | **KILLED** |

The registered ReDocRED guess is dropped: the interval includes zero. Native is separate, not pooled. Bootstrap:2000 canonical-document resamples, seed20261106;53 native/40 ReDocRED clusters, every repeated exposure kept together. No rejected primary bootstrap draws. Zero-gold documents remain in the sampling population.

**Population:** selected means baseline-selected gold (107/427). Only baseline misses are assigned H026 final-inventory outcomes: no slot beats EMPTY; otherwise another positive fact wins; otherwise duplicate/ontology selection. This deliberately preserves the requested62/637 EMPTY populations, not the pure oracle partition. All287/1398 targets have descriptors. H026 separately loses5/6 previously selected gold; every target retains `oracle_selected` in JSON.

## 1. Relation type

Minimum20 gold fixed before computation. Values are the pinned model’s canonical relation identities, resolved from native annotations through its output schemas; semantically related identities are not merged. Columns S/E/C/D count selected/EMPTY/competing fact/selection; percentages give the same outcome shares. Full tables and canonical-document support are in measurements.

| Cohort / relation | Gold | S / E / C / D | S% / E% / C% / D% |
|---|---:|---|---|
| Native wikidata:P161 | 21 | 6/5/8/2 | 28.6% / 23.8% / 38.1% / 9.5% |
| Native sredfm:country | 40 | 18/3/15/4 | 45.0% / 7.5% / 37.5% / 10.0% |
| Native wikidata:P131 | 27 | 16/1/8/2 | 59.3% / 3.7% / 29.6% / 7.4% |
| ReDocRED wikidata:P361 | 37 | 3/30/3/1 | 8.1% / 81.1% / 8.1% / 2.7% |
| ReDocRED wikidata:P527 | 37 | 3/30/4/0 | 8.1% / 81.1% / 10.8% / 0.0% |
| ReDocRED wikidata:P264 | 35 | 4/27/3/1 | 11.4% / 77.1% / 8.6% / 2.9% |
| ReDocRED wikidata:P27 | 45 | 31/7/5/2 | 68.9% / 15.6% / 11.1% / 4.4% |
| ReDocRED wikidata:P800 | 68 | 29/20/18/1 | 42.6% / 29.4% / 26.5% / 1.5% |
| ReDocRED wikidata:P131 | 310 | 138/94/65/13 | 44.5% / 30.3% / 21.0% / 4.2% |

ReDocRED highest:part-of(P361) and has-part(P527),81.1% each; lowest:citizenship(P27),15.6%. Native has only three eligible relations; its21 cast-member(P161) facts come from just3 canonical documents. No per-label training-frequency table exists in the saved manifests; aggregate shard relation totals cannot supply it, and no training scan pipeline was built.

## 2. Mention distance

Token gap=min intervening exact encoder tokens over all subject/object mention alternatives; overlap/touch=0. Character gap=min intervening Unicode scalars, independently minimized. Pinned limits:local radius24, span-prior width28 (not a legal relation-distance cap), document4096 tokens. These fixed token edges define near0–24, middle25–28, far29–4096. A gap24 corresponds to occupied-token index separation25, not “inside one attention window.” Encoder relay/global paths remain.

| Cohort / token gap | Gold (canonical docs) | S / E / C / D | EMPTY share |
|---|---:|---|---:|
| Native near | 154 (47) | 73/35/37/9 | 22.7% |
| Native middle | 12 (11) | 3/4/5/0 | 33.3% |
| Native far | 121 (35) | 31/23/60/7 | 19.0% |
| ReDocRED near | 706 (39) | 271/290/132/13 | 41.1% |
| ReDocRED middle | 46 (22) | 14/22/10/0 | 47.8% |
| ReDocRED far | 646 (39) | 142/325/158/21 | 50.3% |

| Cohort / character gap | Gold | S / E / C / D | EMPTY share |
|---|---:|---|---:|
| Native 0 | 3 | 1/1/0/1 | 33.3% |
| Native 1–24 | 81 | 39/23/16/3 | 28.4% |
| Native 25–128 | 124 | 50/21/43/10 | 16.9% |
| Native 129–512 | 63 | 13/13/35/2 | 20.6% |
| Native >512 | 16 | 4/4/8/0 | 25.0% |
| ReDocRED 1–24 | 313 | 107/145/59/2 | 46.3% |
| ReDocRED 25–128 | 521 | 209/196/101/15 | 37.6% |
| ReDocRED 129–512 | 384 | 88/202/84/10 | 52.6% |
| ReDocRED >512 | 180 | 23/94/56/7 | 52.2% |

| Cohort / sentence alternatives | Gold | Selected | EMPTY | EMPTY share |
|---|---:|---:|---:|---:|
| Native unavailable | 229 | 91 | 37 | 16.2% |
| Native cross | 30 | 9 | 7 | 23.3% |
| Native same | 28 | 7 | 18 | 64.3% |
| ReDocRED cross | 737 | 181 | 355 | 48.2% |
| ReDocRED same | 661 | 246 | 282 | 42.7% |

Sentence boundaries are available only for prepared ReDocRED records whose `text_origin` states released tokens joined by spaces and sentences by newlines. “Same” means any mention alternative pair shares a source sentence; “cross” means none does. Other sources remain unavailable, not automatically split.

### Frequent-relation distance contrasts (descriptive)

Five most frequent relations with≥20 gold; require≥10 targets in both extreme bins. These are not additional registered verdicts.

| Cohort / relation | Near / far gold | Far−near [95% CI], pp |
|---|---:|---|
| Native sredfm:country | 23/16 | -2.45 [-26.09, 10.00] |
| Native wikidata:P131 | 21/6 | Unavailable: insufficient extreme-bin count |
| Native wikidata:P161 | 1/20 | Unavailable: insufficient extreme-bin count |
| ReDocRED wikidata:P131 | 135/164 | 16.45 [5.94, 27.63] |
| ReDocRED redocred:P17 | 89/136 | 3.87 [-6.83, 15.16] |
| ReDocRED wikidata:P800 | 41/24 | 23.88 [-17.55, 51.98] |
| ReDocRED wikidata:P150 | 38/13 | 34.62 [12.39, 61.77] |
| ReDocRED wikidata:P577 | 29/14 | 1.48 [-41.18, 34.53] |

## 3. Other cheap descriptors

Top-frequency row per descriptor/cohort below; all bins, types and per-target numeric values are in JSON. Mentions count distinct annotated spans. Position=earliest alternative’s token start/document tokens. Fixed mention bins1/2/3–4/5+; position quartiles; document-token bins≤256/257–1024/1025–4096; document-gold bins1–4/5–16/17–64/65+.

| Cohort / descriptor | Most frequent value | Gold | Selected | EMPTY | EMPTY share |
|---|---|---:|---:|---:|---:|
| Native subject mentions | 1 | 280 | 102 | 62 | 22.1% |
| Native object mentions | 1 | 260 | 96 | 52 | 20.0% |
| Native subject type | LOC | 85 | 35 | 11 | 12.9% |
| Native object type | LOC | 146 | 65 | 17 | 11.6% |
| Native earliest subject position | 0–25% | 168 | 81 | 16 | 9.5% |
| Native earliest object position | 0–25% | 146 | 64 | 21 | 14.4% |
| Native document tokens | ≤256 | 197 | 81 | 44 | 22.3% |
| Native document gold | 5–16 | 161 | 59 | 31 | 19.3% |
| ReDocRED subject mentions | 1 | 858 | 208 | 431 | 50.2% |
| ReDocRED object mentions | 1 | 915 | 269 | 400 | 43.7% |
| ReDocRED subject type | LOC | 429 | 163 | 153 | 35.7% |
| ReDocRED object type | LOC | 774 | 298 | 276 | 35.7% |
| ReDocRED earliest subject position | 0–25% | 687 | 296 | 232 | 33.8% |
| ReDocRED earliest object position | 0–25% | 954 | 365 | 346 | 36.3% |
| ReDocRED document tokens | 257–1024 | 965 | 284 | 442 | 45.8% |
| ReDocRED document gold | 17–64 | 1286 | 392 | 582 | 45.3% |

## 4. How far below EMPTY

| Cohort / missed gold | n | Best log odds median [p10,p90] | Within0.5 /1 /2 /4 nats of0 |
|---|---:|---|---|
| Native EMPTY losses | 62 | -4.161 [-12.188,-1.264] | 3 (4.8%) / 6 (9.7%) / 13 (21.0%) / 30 (48.4%) |
| ReDocRED EMPTY losses | 637 | -4.892 [-12.814,-0.803] | 40 (6.3%) / 82 (12.9%) / 156 (24.5%) / 273 (42.9%) |

Gold scores maximize exact raw gold-alternative event log odds across all supported H026 oracle slots. They are not the complete-alternative union likelihood at the training slot.

| Cohort / actual emitted judgement | Raw slots | Own-slot log odds min / p10 / median / p90 / max |
|---|---:|---|
| Native right | 110 | 0.101 / 4.642 / 14.439 / 20.957 / 30.980 |
| Native wrong | 50 | 0.134 / 0.643 / 5.100 / 7.996 / 11.449 |
| ReDocRED right | 553 | 0.001 / 1.640 / 6.840 / 10.639 / 17.077 |
| ReDocRED wrong | 880 | 0.007 / 0.549 / 4.006 / 8.986 / 14.040 |

These are baseline step4 right-only/wrong-only judged **raw emitted slots**, not deduplicated native triples. Mixed rows=0; unknown/unjudged rows excluded. Only their own-selected-slot probabilities were saved, so unsaved best-over-slot raw-event odds are not invented. All emitted odds are positive; their within-negative0.5/1/2/4 counts are all0. Right and wrong positive-score ranges overlap heavily; every recorded missed-gold maximum is below every recorded emitted-wrong own-slot score. A threshold cannot recover these missed gold while rejecting these wrong emissions. This is conditional on selection and is not an unbiased global ROC.

| Cohort / emitted native triples | Right n / median best odds | Wrong n / median best odds | Missing right / wrong |
|---|---|---|---|
| Native | 107 / 15.098 | 44 / 5.100 | 0/0 |
| ReDocRED | 427 / 7.172 | 837 / 4.347 | 0/0 |

This second population deduplicates baseline-emitted judged native triples per exposure, then maximizes legal saved H026 raw candidate odds mapping to each triple. Gold alternatives were exhaustive; wrong alternatives were only sampled/retained. Missing coverage is0, but wrong alternatives were not exhaustively offered: unequal candidate coverage prevents treating this as an equivalent threshold-separability experiment. Full quantiles/CDF counts are in JSON.

## 5. Splitting the final relation factor

Means at each target’s fixed training slot, using H026 factors and the same slot’s saved final EMPTY logP. Ordered `sweep_slots` omits unrated slots in source; all52 native/39 ReDocRED target-bearing documents retain every slot, so index recovery is exact. Stable `log1p`/`expm1` arithmetic computes the requested split without approximation/clipping.

| Cohort / outcome | n | R | log(1−P(EMPTY)) | R−log(1−P(EMPTY)) |
|---|---:|---:|---:|---:|
| Native Selected | 107 | -0.348 | -0.004 | -0.344 |
| Native EMPTY | 62 | -4.525 | -0.625 | -3.900 |
| Native Other fact | 102 | -2.763 | -0.075 | -2.689 |
| Native Selection | 16 | -0.670 | -0.003 | -0.667 |
| ReDocRED Selected | 427 | -0.191 | -0.039 | -0.152 |
| ReDocRED EMPTY | 637 | -3.543 | -1.720 | -1.823 |
| ReDocRED Other fact | 300 | -1.539 | -0.435 | -1.104 |
| ReDocRED Selection | 34 | -0.393 | -0.103 | -0.290 |

The first split says “this slot holds a fact”; the second “the gold relation given a fact.” They do not isolate cause. Full distributions are in JSON.

## 6. Five saved chain factors at all four steps

Mean natural log probabilities at the immutable step-one training assignment. Columns follow the nested gold prefix:R,SS,SE,OS,OE. Endpoints include token and byte jointly. This is order-dependent accounting, not independent causal attribution.

| Cohort / outcome | Step | R | SS | SE | OS | OE |
|---|---:|---:|---:|---:|---:|
| Native Selected | 1 | -0.447 | -0.188 | -0.120 | -0.174 | -0.151 |
| Native Selected | 2 | -0.400 | -0.165 | -0.104 | -0.156 | -0.130 |
| Native Selected | 3 | -0.361 | -0.136 | -0.092 | -0.140 | -0.104 |
| Native Selected | 4 | -0.348 | -0.130 | -0.093 | -0.133 | -0.091 |
| Native EMPTY | 1 | -4.375 | -2.374 | -1.289 | -2.114 | -1.575 |
| Native EMPTY | 2 | -4.251 | -2.396 | -1.297 | -2.101 | -1.586 |
| Native EMPTY | 3 | -4.378 | -2.488 | -1.389 | -2.150 | -1.667 |
| Native EMPTY | 4 | -4.525 | -2.592 | -1.439 | -2.248 | -1.752 |
| Native Other fact | 1 | -2.558 | -0.859 | -0.802 | -0.819 | -0.524 |
| Native Other fact | 2 | -2.569 | -0.849 | -0.790 | -0.810 | -0.490 |
| Native Other fact | 3 | -2.666 | -0.911 | -0.845 | -0.854 | -0.515 |
| Native Other fact | 4 | -2.763 | -1.009 | -0.919 | -0.941 | -0.599 |
| Native Selection | 1 | -0.727 | -0.410 | -0.160 | -0.401 | -0.203 |
| Native Selection | 2 | -0.667 | -0.382 | -0.123 | -0.357 | -0.157 |
| Native Selection | 3 | -0.660 | -0.334 | -0.095 | -0.324 | -0.134 |
| Native Selection | 4 | -0.670 | -0.312 | -0.085 | -0.300 | -0.102 |
| ReDocRED Selected | 1 | -0.573 | -0.201 | -0.123 | -0.147 | -0.101 |
| ReDocRED Selected | 2 | -0.358 | -0.173 | -0.109 | -0.130 | -0.089 |
| ReDocRED Selected | 3 | -0.248 | -0.148 | -0.093 | -0.109 | -0.073 |
| ReDocRED Selected | 4 | -0.191 | -0.136 | -0.084 | -0.095 | -0.062 |
| ReDocRED EMPTY | 1 | -3.424 | -1.722 | -1.147 | -1.096 | -0.676 |
| ReDocRED EMPTY | 2 | -2.996 | -1.716 | -1.147 | -1.102 | -0.697 |
| ReDocRED EMPTY | 3 | -3.247 | -1.766 | -1.178 | -1.122 | -0.707 |
| ReDocRED EMPTY | 4 | -3.543 | -1.826 | -1.213 | -1.158 | -0.730 |
| ReDocRED Other fact | 1 | -1.658 | -0.899 | -0.512 | -0.500 | -0.239 |
| ReDocRED Other fact | 2 | -1.433 | -0.921 | -0.526 | -0.508 | -0.252 |
| ReDocRED Other fact | 3 | -1.462 | -1.002 | -0.582 | -0.534 | -0.262 |
| ReDocRED Other fact | 4 | -1.539 | -1.108 | -0.645 | -0.594 | -0.287 |
| ReDocRED Selection | 1 | -0.974 | -0.559 | -0.182 | -0.290 | -0.128 |
| ReDocRED Selection | 2 | -0.685 | -0.540 | -0.170 | -0.261 | -0.113 |
| ReDocRED Selection | 3 | -0.519 | -0.516 | -0.169 | -0.229 | -0.093 |
| ReDocRED Selection | 4 | -0.393 | -0.518 | -0.180 | -0.225 | -0.071 |

## First/last context and limits

| Cohort / report | F1 step1→4 | Fixed gold logP step1→4 |
|---|---|---|
| Native baseline | 0.473282→0.488584 | -5.018110→-5.306086 |
| Native oracle | 0.473282→0.471132 | -5.018109→-5.306086 |
| ReDocRED baseline | 0.292316→0.320811 | -4.893730→-4.961760 |
| ReDocRED oracle | 0.292316→0.316899 | -4.893758→-4.961796 |

One checkpoint; judged facts only; unknown pairs remain unknown. Relation/source/document length and distance are confounded. The saved H026 intervention and measured numerical drift (maximum ReDocRED fixed-target difference.036887) are not removed by this analysis. No causal encoder diagnosis, new inference, training, GPU use, production restart, merge or deployment.

## Three informative facts

1. ReDocRED EMPTY share rises41.1%→50.3%, but its−0.21 to19.14 percentage-point interval includes zero: the registered guess is dropped.
2. Only40/637 ReDocRED EMPTY losses are within0.5 nat of winning; their median best odds is−4.892 nats, while wrong emitted raw facts have median+4.006.
3. At fixed training slots, ReDocRED EMPTY losses have mean fact-presence logP−1.720 and conditional-relation logP−1.823, versus−.039/−.152 for selected gold: both parts are low.

## Registration, commands, evidence and failures

- Separate tested metric commit`96e81d79`; preregistered entry+analysis`e0903fad` (18:43:43Z); pinned exact feature loader+critic approval`326976e4` (18:50:24Z); native-schema correction`f7095839` (18:52:56Z), all before the completed result. Independent critic approved, retaining canonical support, gap-boundary, exact-offset, hybrid-population and unequal-coverage cautions.
- Checks:`bun test experiments/tools/decide.test.mjs`64pass/0fail; `bun test experiments/tools/gold-target-features.test.mjs` initially13pass/0fail, then14pass/0fail after the native-alias regression. No broad suite/build/inference.
- CPU dependency:`/home/christos/.bun/bin/bun add --cwd /home/christos/dre-scratch/experiments/H027-lost-gold/node-deps --exact @sctg/sentencepiece-js@1.3.3`. The package entry SHA pins its embedded WASM. Pinned upstream SentencePiece0.2.1 and Rust Unicode17 tables reproduce NFC/offset mapping; no whitespace token approximation. All91 unique frozen source records bind original canonical line bytes to report hashes, all27 source-file hashes match, and every94 exposure token count matches. Synthetic tests cover outward NFC mapping, zero-width byte fallback, literal▁and Unicode scalars.
- SentencePiece upstream comparison:[WASM d8f74185→Rust31646a46](https://github.com/google/sentencepiece/compare/d8f741853847553169444afc12c00f4bbff3e9ce...31646a467d2051eb904e0b45de3a73e91fe1c1e3). Selected unigram code unchanged; normalizer changes concern inactive precompiled-map/user-defined-prefix paths for this pinned identity model. Exact-token reproduction is code/source-based; no separate Rust tokenizer dump was saved.
- Registered execution command, in remote isolated`/home/christos/dre-scratch/experiments/H027-lost-gold/source`:`/usr/bin/time -p /home/christos/.bun/bin/bun experiments/tools/analyze-lost-gold.mjs experiments/ledger/H027-lost-gold.json ../measurements.json >../analysis.stdout.log 2>../analysis.stderr.log`. The reviewed runner deviation calls`decide()` on in-memory derived counts and never rewrites evaluator reports.
- Successful analysis:2026-11-14T18:53:20.016Z–18:53:24.878Z,4.862s measured internally; external process5.26s. Entire repair/test/transfer/analysis SSH command29.02s. Earlier failed analysis3.79s. Preparation/review is separate from those measured CPU walls.
- What went wrong:the initial bundle clone requested a nonexistent branch(the bundle exposes`HEAD`); corrected before analysis. The first CPU analysis rejected a native annotation alias(`sredfm:instance of`→`wikidata:P31`) before publishing any tables. Fixed through the pinned output-schema mapping, added a regression, preserved failed stdout/stderr, then completed once. No bins, populations or decision rule changed. The ledger’s initially mistaken created-clock string is corrected to the observed registration-commit time in the result commit; original decision provenance retains the exact pre-analysis entry SHA.
- Remote evidence:`/home/christos/dre-scratch/experiments/H027-lost-gold/{measurements.json,analysis.stdout.log,analysis.stderr.log,analysis-native-alias-failure.stdout.log,analysis-native-alias-failure.stderr.log,node-deps/}`. Immutable H026 raw reports/sidecars remain at`/home/christos/dre-scratch/experiments/H026-gold-proposal-headroom/test-{0,1}/`; baseline paths and every SHA are in the ledger/measurements. Raw reports parsed read-only, never reserialized or copied locally.
- [Computed decisions](H027-lost-gold.json); [full tables, exact target descriptors/factors and provenance](H027-lost-gold-measurements.json). Not available:per-label training frequencies; non-ReDocRED sentence boundaries; unsaved raw-event best-over-slot emitted scores; checkpoint/seed uncertainty or causal attribution.

# End-to-end checkpoint referee

> **Historical A3 evaluation record.** The policies, controller, commands and results below describe their recorded revisions, not deployment instructions. Current architecture and acceptance are in [the whole-triplet design](../triplet_diffusion_design.md) and [SPEC](../SPEC.md). No historical result qualifies the continuous-evidence model.

The historical source target used EXP-004 boundary queries, learned output heads, an eight-call controller and a supplied-entity diagnostic. Those modules and identities are not selectable current runtime paths. Preserve the measured rows below as historical evidence only; current tuple decoding has no inventory/commit phase or remasking.

## Reproducible command

Build and sync with `./scripts/remote.sh env CARGO_BUILD_JOBS=12 cargo build --release --features cuda --bin eval_modes --bin compare_modes`. On the Spark, after reserving its sole GPU with the training owner:

```sh
cubecl_environment="dre-exp004-eval-$(node -p 'require("node:crypto").randomUUID()')"
systemd-run --user --scope -p MemoryHigh=74G -p MemoryMax=80G -p MemorySwapMax=0 \
  timeout --signal=TERM --kill-after=120 14400 \
  env CARGO_BUILD_JOBS=12 CUBECL_ENVIRONMENT="$cubecl_environment" \
  target/release/eval_modes --bundle runs/exp/NAME/latest \
  --output runs/exp/NAME/eval-native216.json --documents 216 \
  --bootstrap 2000 --bootstrap-seed 20261016 --threads 4
```

Replace NAME for each evaluation. `CUBECL_ENVIRONMENT` is a fresh namespace name, not a JSON filename; the runtime writes its precision-specific database under `target/environment/`. Do not point experimental writers at `runs/prod/latest`, `best`, or preserved production bundles. The evaluator only reads its bundle. Use a bundle built for the current EXP-004 architecture; importing legacy training weights is a separate explicit production-start operation.

For the larger cohort use `--documents 1000` and a different report filename. `--prepared-root` relocates the native prepared-data directory (default `$HOME/data/dre/relations/prepared`). Neither invocation requires a production resume/optimizer file; any deployable checkpoint bundle with the native ontology can be evaluated. Phase-1 bundles are rejected by the existing extraction API because their denoiser is untrained.

Validation remains the default (`--split validation`). The explicit `--split test` action is a separate frozen report, never a source of fitting or model selection. Neither evaluator action accepts shortlist-cap or alternate terminal-head options.

## Cohorts and uncertainty

- `native-216-v1`: the existing bottom-eight-per-native-validation-shard cohort, fixed seed 20261015. The evaluator requires exactly 216 usable records rather than silently accepting a changed small cohort.
- `native-1000-v2`: retains the exact 216 referee rows, then selects 784 unique extension records ordered by canonical-record SHA256 from bottom-128-per-native-validation-shard pools. Extension rows are deduplicated by canonical hash **before** taking784 and are hash-disjoint from the referee. This is a larger validation diagnostic, not an untouched final test.
- Every native shard row is checked for `split: validation`. Checked diagnostics, training data, and test paths are never opened. Overlength exclusions are recorded.
- Reports include the ordered cohort inventory and its SHA256, canonical record hashes, checkpoint manifest/model hash, evaluator hash and complete posterior-policy hash. Compare cohort hashes as well as commands.
- The frozen native-216 referee has **216 rows but213 unique canonical record hashes**: SREDFM/en IDs `58016323`, `1769247`, and `20769600` each occur twice. These historical rows/order and cohort SHA256 `ab2f3dff7d5194e6399e418325b40d92970731b04c20b94b1b52cd3abe7357fb` are preserved for comparability, not silently repaired. Thus native-1000-v2 contains1,000 rows and997 unique records. Reports expose row/unique/duplicate counts. An initial pre-encoding study attempt failed because the selector incorrectly required216 unique referee hashes; the corrected selector instead enforces784 unique selection hashes disjoint from the complete referee hash set. Historical bootstrap intervals use the original row exposures.
- Counts are micro-aggregated. Current format3 reports use deterministic 2,000-replicate canonical-record-cluster percentile bootstrap95% intervals for counts, precision, recall, F1, mention recall and pair coverage, retaining the format2 sampling method. All repeated rows of one canonical record travel together. Identical canonical draws are used across modes; slices resample their own canonical clusters. Historical format1 absolute intervals retain their original row-resampling method. Zero denominators are zero; small slices remain descriptive.

For a matched training comparison, run the CPU-only command:

```sh
target/release/compare_modes --control CONTROL.json --treatment TREATMENT.json \
  --output COMPARISON.json --bootstrap 2000 --seed 20261016
```

It requires current format3 reports, the same evaluator executable, identical native216 record inventory and the same measured query-count rule. It verifies per-document sums against reported totals, resamples canonical record clusters jointly, and reports treatment-minus-control confidence intervals. A positive point estimate alone does not pass its F1 screen: the paired interval's lower95% endpoint must be strictly positive. Model and posterior-policy hashes are retained separately; matching training order and budget still requires experiment evidence.

## Metric semantics

Scoring reuses production `extraction_counts`: deduplicated gold-entity-pair-label triples on **source-rated pairs only**, preserving multi-label gold sets and the exact mention-alias matcher. Each predicted fact maps its **selected subject/object raw spans**, not the union of all aliases in a learned entity group. A wrong large group therefore cannot lend another member's gold identity to the selected mention. Unknown pairs and unmatched decoded spans are never manufactured into negatives. These precision figures are **not annotation-complete deployment precision**. Reports expose positive slots whose endpoints are unmapped or unrated as unscored, not false positives.

`span_recall` measures unique exact raw gold mentions represented among valid BoundaryPairScorer choices, including mention alternatives. A valid subject span is retained for this diagnostic even if its object is NONE, and vice versa. `relation_pair_coverage` measures unique positive ordered gold entity pairs with at least one exact decoded mention alternative for both endpoints. It is not squared mention recall. Provided-input coverage is a diagnostic, not end-to-end name-finding.

The error breakdown partitions **false-negative triples** in order:

1. **Missing span:** either gold endpoint has no exact mention alternative among decoded endpoints.
2. **Wrong boundary or no answer:** both gold endpoints occur somewhere, but no query has both correct endpoints together.
3. **Wrong relation given correct endpoints:** a query has the endpoints but the required gold label is not emitted, including learned fact rejection or a hard-rule repair.

Duplicate queries can rescue a gold triple. Separate query counters record boundary no-answer, learned fact rejection, learned duplicate removal and hard-rule repairs; these do not get added to false-negative counts. There is no blanket self-span rejection. Source byte spans and input token IDs are checked after every refinement round. Served `fact_probability` is the raw learned sigmoid and is explicitly uncalibrated; old relation temperatures are diagnostic only and are neither applied to that decision nor fitted by the referee.

Timing reports per-document extraction mean/p50/p95 and total per-mode wall time/tokens per second/GPU-hours. Four document workers run within one GPU process; per-document latency includes contention, tokenization, encoding, denoising, and grounding. Mode wall excludes bootstrap aggregation; cold/JIT work is retained. Total evaluator wall includes bundle loading, cohort construction, and reporting. GPU-hours here are GPU-reservation wall time, not utilization-integrated device time.

Validation records strict proposed F1 for rounds1–8 from cached states, with decoder heads batched across the actually executed rounds and a globally settled tail reusing its last readout. No extra encoder or denoiser pass is performed. Reports retain actual per-round/per-field remask numerators and active/unobserved denominators, settling counts and mean round, and extraction tokens per wall second counting each source token once. Training always uses all8 rounds; learned settling truncates inference only.

## Boundary and incomplete-mention diagnostics (not primary metrics)

The strict exact-byte score remains primary. Alongside it, each mode reports independently named, document-bootstrap-scored variants for IoU ≥ 0.5, containment in either direction, and equal overlapping source text after stripping Unicode non-alphanumeric edges (punctuation/quotes/whitespace) and English `a`, `an`, `the` at either edge. The article list is deliberately explicit, not an undocumented multilingual heuristic. Trimming does not merge repeated strings at different positions.

The relation variants apply the same respective rule to both endpoints, preserve source-rated pair masking and label sets, and report TP/FP/FN, precision/recall/F1, span recall, and pair coverage. These are permissive, potentially many-to-many **diagnostics**: broad proposals can match several gold entities, so a gain is not proof that the model found the right names.

Every missed unique exact gold mention retains its three nearest decoded spans (descending byte IoU, then distance, then offsets), source slices and boundary-normalization flags. Exclusive categories use this precedence: endpoint inside a source token piece; same exact string at an unannotated non-overlapping decoded occurrence; any overlapping decoded span; no overlap. In-piece positions are representable under EXP-004, so that category describes an error, not an architectural ceiling. A same-string occurrence does not establish entity identity.

## EXP-004 inference and production selection

Queries scale as `max(64, ceil(10*T/29))`, selected from the exact-tokenizer training-only relation-count distribution. There is no fixed maximum query count or candidate shortlist. Each query refines subject start/end, object start/end, relation and evidence over the full source. Four token-plus-NONE heads and token-conditioned UTF-8 byte-offset heads can identify boundaries inside a token piece; no source-token square is formed.

Output mentions are keyed on exact byte intervals, not strings. Triples are deduplicated only when subject span, object span and relation all match. Distinct occurrences of the same name remain distinct; no learned coreference is supplied. Hard Wikidata factors and energy edges are formed from actual decoded intervals before final label selection. Provided inputs use the same four-boundary mechanism with their endpoints fully observed and fixed, retain supplied IDs and mention alternatives, and retain trusted supplied facts.

Terminal energy receives document-conditioned features from the existing pretrained pair encoder, pooling the actual decoded raw intervals from cached final source states. Only unique decoded ordered pairs are projected, then gathered back to every original query; duplicate queries are not dropped. Invalid queries have zero energy features and are forced to `NO_RELATION`. This neither creates all ordered pairs over decoded mentions nor reruns the encoder. Mention pooling shares the provided-input raw-cover alignment, including byte-fallback pieces.

Production reports contain provided and proposed results on the same validation records. Top-level F1/counts select strict proposed-mode F1, never the better of the two modes. The live validator reports counts, source/language/split slices, decoded-span recall, pair coverage, FN partitions, emitted/unscored totals and timing; the standalone fixed-cohort referee supplies bootstrap intervals. There is no dual-cap selection or separate serving-cap calibration.

Posterior-policy fingerprint version5 binds the query formula, full-source token/NONE plus in-piece pointer semantics, exact interval-and-label deduplication, model sections, ontology, refinement, guidance, constraints and sampling seed. Calibration collection reuses actual extraction, accepts validation records only, and includes only explicit native gold label sets on mapped rated pairs. Unmatched endpoints and unknown pairs receive no calibration targets. Separate relation temperatures exist for provided and proposed modes; optional pointer temperatures cover each of the four token distributions, not byte-offset distributions. The product of selected boundary probabilities is report metadata only: it does not veto a relation or modify its distribution. Empty fitting collections leave confidence explicitly uncalibrated.

The source changes are awaiting central verification and the EXP-004 smoke/launch report; no EXP-004 quality or throughput result is inferred from the historical tables below.

## Historical measurements before EXP-004

Everything below records the removed proposer/shortlist architecture and its immutable experiment artifacts. It is historical evidence, not current runtime configuration or operating instructions.


## Production step-2428 baseline (2026-10-16)

Bundle: Spark `runs/exp/e2e-baseline-2428/bundle`, copied from stopped `runs/prod/latest`; manifest step 2428. This is **not** the historical step-2401 candidate and must not be presented as a weight-identical comparison to it.

- Model SHA256: `4f58f891f0c98e2a2941823e02e42bfd8f6c44a75c59eb3de453c04fa0f34f5a`.
- Cohort SHA256: `ab2f3dff7d5194e6399e418325b40d92970731b04c20b94b1b52cd3abe7357fb`; 216 documents, 45,879 tokens, no exclusions.
- Posterior-policy SHA256: `96be7ca7815ba46c7a8bea57c2e722156f30b5236632ec9605b955fcc93e499e`; cap 64.
- Full report: Spark `runs/exp/e2e-baseline-2428/eval-native216.json`. All three deployment modes plus the gold-bank masked control completed; evaluator wall 726.53 seconds (0.202 GPU-reservation hours).

Intervals below are document-bootstrap 95% CIs.

| Mode | TP / FP / FN | Precision [CI] | Recall [CI] | F1 [CI] | Span recall | Gold-pair coverage | tok/s | GPU h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Provided | 390 / 739 / 1019 | .3454 [.2985,.3928] | .2768 [.2323,.3208] | .3073 [.2633,.3477] | 3299/3299 | 1340/1340 | 182.5 | .0698 |
| Proposed | 44 / 74 / 1365 | .3729 [.2525,.4886] | .0312 [.0196,.0438] | .0576 [.0365,.0799] | 829/3299 = .2513 | 289/1340 = .2157 | 231.7 | .0550 |
| Masked pointer | 36 / 129 / 1373 | .2182 [.1553,.3051] | .0256 [.0165,.0368] | .0457 [.0304,.0638] | 829/3299 = .2513 | 289/1340 = .2157 | 285.1 | .0447 |
| Gold-bank masked control | 259 / 640 / 1150 | .2881 [.2491,.3289] | .1838 [.1536,.2177] | .2244 [.1928,.2567] | 3299/3299 | 1340/1340 | 410.1 | .0311 |

Proposed/masked span-recall CI: [.2160,.2902]; pair-coverage CI: [.1395,.2928]. Provided/gold-bank coverage and span intervals are [1,1].

| Deployment-mode FN breakdown | Missing span | Wrong pointer / NONE / self | Wrong relation at decoded endpoints |
|---|---:|---:|---:|
| Provided | 0 | 0 | 1019 |
| Proposed | 1070 | 0 | 295 |
| Masked pointer | 1070 | 180 | 123 |

Masked inference made 870,912 seed-slot endpoint decisions: 0 NONE and 21,040 self-pairs (2.42%). The gold-bank control made 76,874 decisions: 0 NONE and 2,350 self-pairs (3.06%). These are seed-slot rates, not endpoint accuracy. The absence of NONE decisions does not establish calibrated rejection.

**Precision limitation was substantial:** proposed mode emitted708,058 positive slots, of which707,937 did not map to source-rated pairs; masked mode emitted654,605, with652,497 unscored. Annotation incompleteness prevents counting these as false positives, and source-rated precision alone did not establish deployment precision.

### Is this mainly strict-boundary scoring?

| Proposed-mode diagnostic | TP / FP / FN | Precision | Recall | F1 [95% CI] | Mention recall | Pair coverage |
|---|---:|---:|---:|---:|---:|---:|
| Strict primary | 44 / 74 / 1365 | .3729 | .0312 | .0576 [.0365,.0799] | .2513 | .2157 |
| IoU ≥ .5 | 120 / 412 / 1289 | .2256 | .0852 | .1236 [.0970,.1512] | .4192 | .4060 |
| Either-direction containment | 155 / 957 / 1254 | .1394 | .1100 | .1230 [.0989,.1482] | .5565 | .5172 |
| Edge punctuation/quotes/articles | 45 / 79 / 1364 | .3629 | .0319 | .0587 [.0377,.0812] | .2570 | .2187 |

Masked-mode relaxed F1 is .0910 for IoU, .1017 for containment, and .0468 for edge trimming, versus strict .0457. The full report contains their counts and intervals.

Of 2,470 unique missed exact mentions, the exclusive cause categories are 1,269 no overlapping proposal, 1,029 overlapping boundary near-miss, 121 gold endpoints inside canonical token pieces, and 51 same-string proposals at unannotated positions. Boundary scoring therefore matters, but punctuation/article cleanup recovers only 19 mentions and one relation TP. Even permissive containment leaves mention recall at 55.7%, while relation recall remains 11.0%. This is not primarily a harmless scoring artifact.

**Historical recommendation:** retain strict proposed-mode F1 for selection, compare proposer-weight ablations using mention recall and directly measured pair coverage, and address downstream relation/pointer failures separately. Neither end-to-end mode was ready for deployment on these figures.

### Proposed-mode source and language slices

These are validation diagnostics, not fitted operating thresholds. Zero-bootstrap intervals in a slice with no observed TP do not prove the true population F1 is zero.

| Source | Docs | TP / FP / FN | F1 [95% CI] |
|---|---:|---:|---:|
| klue | 8 | 0 / 0 / 2 | .0000 [.0000,.0000] |
| redfm | 56 | 8 / 25 / 132 | .0925 [.0231,.1818] |
| redocred | 8 | 12 / 3 / 320 | .0692 [.0125,.1173] |
| sredfm | 144 | 24 / 46 / 911 | .0478 [.0260,.0734] |

| Language | Docs | TP / FP / FN | F1 [95% CI] |
|---|---:|---:|---:|
| ar | 16 | 2 / 10 / 84 | .0408 [.0000,.1412] |
| ca | 8 | 1 / 6 / 33 | .0488 [.0000,.1395] |
| de | 16 | 4 / 3 / 60 | .1127 [.0250,.2425] |
| el | 8 | 1 / 0 / 32 | .0588 [.0000,.1875] |
| en | 24 | 16 / 12 / 389 | .0739 [.0203,.1231] |
| es | 16 | 3 / 4 / 75 | .0706 [.0000,.2000] |
| fr | 16 | 2 / 10 / 60 | .0541 [.0000,.1409] |
| hi | 8 | 1 / 2 / 76 | .0250 [.0000,.0706] |
| it | 16 | 0 / 6 / 63 | .0000 [.0000,.0000] |
| ja | 8 | 1 / 1 / 57 | .0333 [.0000,.0984] |
| ko | 16 | 0 / 5 / 46 | .0000 [.0000,.0000] |
| nl | 8 | 5 / 5 / 39 | .1852 [.0000,.3583] |
| pl | 8 | 3 / 3 / 39 | .1250 [.0000,.2581] |
| pt | 8 | 5 / 3 / 47 | .1667 [.0488,.3556] |
| ru | 8 | 0 / 1 / 46 | .0000 [.0000,.0000] |
| sv | 8 | 0 / 2 / 42 | .0000 [.0000,.0000] |
| vi | 8 | 0 / 0 / 45 | .0000 [.0000,.0000] |
| zh | 16 | 0 / 1 / 132 | .0000 [.0000,.0000] |

### Thirty missed-span examples for human inspection

Sampling: seed 20261016; one missed span per source/language stratum, then three uniformly sampled remaining misses. These are raw source slices, not model-decoded strings. The table does **not** adjudicate whether the gold or model is correct. For example, the Russian markup-containing gold mention and numeric Chinese mentions deserve annotation review; many other proposals visibly truncate names or append unrelated text. Each row lists the three nearest bank spans under the documented ranking.

| # | Source/language and document | Gold raw span | Category | Nearest proposals |
|---|---|---|---|---|
| 1 | klue/ko `klue-re-v1_dev_06105` | `[13,25) 명성운수` | boundary near-miss | `[13,22) 명성운` (.75); `[16,22) 성운` (.50); `[3,22) 에서는 명성운` (.41) |
| 2 | redfm/ar `8074955-0` | `[57,69) كويتية` | no overlap | `[31,48) كاتبة ورو` (0); `[37,48) بة ورو` (0); `[42,48) ورو` (0) |
| 3 | redfm/de `916035-1` | `[164,173) Tanzsport` | boundary near-miss | `[164,169) Tanzs` (.56); `[164,181) Tanzsport, Tennis` (.53); `[153,162) Schwimmen` (0) |
| 4 | redfm/en `16477368-2` | `[805,809) 2018` | no overlap | `[747,771) Perry also began serving` (0); `[660,664) quel` (0); `[603,615) voiced Smurf` (0) |
| 5 | redfm/es `87074-0` | `[210,220) Fórmula 1` | inside canonical piece | `[225,233) haber ob` (0); `[148,151) ño` (0); `[133,140) vilismo` (0) |
| 6 | redfm/fr `5024726-0` | `[214,227) Russell Crowe` | boundary near-miss | `[214,240) Russell Crowe et Elizabeth` (.50); `[199,212) sorti en 2008` (0); `[231,240) Elizabeth` (0) |
| 7 | redfm/it `642264-1` | `[108,111) 715` | boundary near-miss | `[108,115) 715 a.C` (.43); `[109,115) 15 a.C` (.29); `[97,107) il periodo` (0) |
| 8 | redfm/zh `1425150-0` | `[3,16) 生化奇兵2` | boundary near-miss | `[6,16) 化奇兵2` (.77); `[12,16) 兵2` (.31); `[15,25) 2》（"Bi` (.05) |
| 9 | redocred/en `Fyllingen Fotball` | `[675,690) Second Division` | boundary near-miss | `[675,700) Second Division from 1997` (.60); `[659,700) 1996 and in the Second Division from 1997` (.37); `[696,700) 1997` (0) |
| 10 | sredfm/ar `7980401` | `[79,83) 1967` | boundary near-miss | `[72,83) ريل 1967` (.36); `[68,83) أبريل 1967` (.27); `[65,83) 26 أبريل 1967` (.22) |
| 11 | sredfm/ca `273072` | `[784,790) Temple` | boundary near-miss | `[784,800) Temple per Titus` (.38); `[795,800) Titus` (0); `[795,810) Titus, l'any 70` (0) |
| 12 | sredfm/de `9621991` | `[334,350) 11. Oktober 2017` | no overlap | `[315,322) ttbewer` (0); `[371,378) 11. Ma` (0); `[371,384) 11. Mai 2018` (0) |
| 13 | sredfm/el `493465` | `[739,743) 1941` | no overlap | `[724,736) Ντάμπο` (0); `[750,760) Αλίκη` (0); `[768,788) Χώρα των Θα` (0) |
| 14 | sredfm/en `58016323` | `[1087,1095) andesite` | no overlap | `[748,756) Otmanliy` (0); `[592,600) Ropotamo` (0); `[553,565) ast it reach` (0) |
| 15 | sredfm/es `4392999` | `[57,76) serie de animación` | no overlap | `[110,124) Action Studios` (0); `[0,13) Generator Rex` (0); `[126,136) grupo form` (0) |
| 16 | sredfm/fr `6013872` | `[45,64) construction navale` | no overlap | `[0,13) La Bremer Vul` (0); `[3,13) Bremer Vul` (0); `[126,128) é` (0) |
| 17 | sredfm/hi `7503` | `[1146,1217) भारतीय स्वतंत्रता संग्राम` | no overlap | `[1052,1079) पृष्ठभूमि` (0); `[953,992) स्तुस्थितियों` (0); `[911,965) वर्तमान समय की वस्तु` (0) |
| 18 | sredfm/it `3910257` | `[96,100) Agna` | boundary near-miss | `[88,100) muni di Agna` (.33); `[86,100) Comuni di Agna` (.29); `[82,100) nei Comuni di Agna` (.22) |
| 19 | sredfm/ja `441132` | `[740,746) 虐待` | no overlap | `[788,803) そのせいか` (0); `[788,815) そのせいかアルフレ` (0); `[788,827) そのせいかアルフレッド・ア` (0) |
| 20 | sredfm/ko `1071550` | `[301,307) 뉴욕` | boundary near-miss | `[301,314) 뉴욕의 할` (.46); `[297,314) 나 뉴욕의 할` (.35); `[297,304) 나 뉴` (.30) |
| 21 | sredfm/nl `5466118` | `[31,44) 12 maart 1501` | boundary near-miss | `[31,43) 12 maart 150` (.92); `[34,43) maart 150` (.69); `[31,39) 12 maart` (.62) |
| 22 | sredfm/pl `4832353` | `[2420,2421) 6` | boundary near-miss | `[2420,2427) 6 Armii` (.14); `[2422,2427) Armii` (0); `[2307,2314) 6 Armii` (0) |
| 23 | sredfm/pt `1375638` | `[59,66) Hylidae` | boundary near-miss | `[52,66) mília Hylidae` (.50); `[43,58) ura da família` (0); `[50,58) família` (0) |
| 24 | sredfm/ru `4823323` | `[176,234) thumb\|right\|250px\|Проект Яна Завейского` | boundary near-miss | `[194,234) Проект Яна Завейского` (.69); `[207,234) Яна Завейского` (.47); `[209,234) на Завейского` (.43) |
| 25 | sredfm/sv `8328725` | `[644,655) Västberlin` | boundary near-miss | `[652,655) lin` (.27); `[652,663) lin. Priset` (.16); `[652,678) lin. Priset bestod inte av` (.09) |
| 26 | sredfm/vi `2451949` | `[273,292) tháng 12 năm 2014` | no overlap | `[203,213) ần thứ` (0); `[192,206) âu lục lầ` (0); `[196,206) lục lầ` (0) |
| 27 | sredfm/zh `7039653` | `[271,272) 1` | boundary near-miss | `[271,287) 1波疫情的變` (.06); `[284,287) 變` (0); `[284,296) 變異株來` (0) |
| 28 | sredfm/ko `1071550` | `[122,131) 4월 3일` | no overlap | `[276,283) 턴 D.C` (0); `[280,283) D.C` (0); `[282,283) C` (0) |
| 29 | sredfm/zh `7039653` | `[976,977) 3` | boundary near-miss | `[976,983) 3月起` (.14); `[832,838) 3月11` (0); `[787,799) 當時政府` (0) |
| 30 | sredfm/nl `4570897` | `[31,39) parochie` | no overlap | `[9,23) Dråby-Handrup` (0); `[13,23) by-Handrup` (0); `[16,23) Handrup` (0) |

## EXP-002 scorer inference and evaluation policy

The user-approved joint-span scorer is enabled only when `span_proposer.joint` is present. Both the scorer arm and its legacy control enter `SpanProposer::propose` from extraction using the same already-computed `H_final`; no extra encoder pass or alternate evaluator proposal path is introduced.

For the historical scorer arm, the joint span logit's sigmoid supplied thresholding, top-cap ranking and proposal confidence. Its start/end/mean states, width, boundary logits and training length prior were learned inputs. The same confidence reached pair features and the former mention-existence adjustment; it was a raw score, not a calibrated probability. This path is no longer present.

The expanded scorer also receives six ordered context scalars: token-cover start whitespace, token-cover end whitespace, token-cover start “other”, token-cover end “other”, approximate sentence-separator crossing, and `log1p` of the number of other canonical candidates with positive token overlap. Edge characters are measured **before** canonical edge-whitespace trimming; “other” means neither Unicode alphanumeric nor whitespace. Sentence crossing examines the trimmed token cover for a nonterminal newline/CR or `。！？؟۔।`, or nonterminal ASCII `. ! ?` followed by whitespace. These are learned inputs, not hard filters, NMS, or hand-set corrections: every canonical candidate still receives a scorer prediction.

The architecture study compares hidden widths 128/256/512 and one/two hidden layers, with width embedding 16 and configured training dropout. Width, depth, dropout, and chunk size are serialized in the scorer policy fingerprint; dropout is disabled by extraction's existing validation-mode model. Six configurations select on native-784 only; native-216 is reserved for the chosen configuration and reference.

Posterior-policy version 4 binds the scorer configuration and explicit feature/ranking/confidence semantics, including the expanded token-cover/context feature policy revision `v3`. Pre-change calibration fingerprints are stale; enabling/disabling the scorer, changing architecture, or changing its prior input also changes the policy hash. No old temperature fit is silently reused. Evaluator JSON now includes `proposal_scoring` alongside the complete proposal configuration, model hash, policy hash, and evaluator executable hash.

The historical matched pair used one frozen evaluator executable identically for both arms. After the selected `h128-l1` head, attribution integration, shared threshold0 and joint-head warm start were fixed, local evaluator tests24/24 and guidance diagnostics3/3 passed; the Spark CUDA release build passed. Its retained executable is `runs/exp/e2e-evaluator-exp002/eval_modes-e7ec2cfa3d5d`, SHA256 `e7ec2cfa3d5df92e299ba972343465a59070199408d9644ae8e3e9528b867534`. Earlier A-arm comparisons retain their original immutable evaluator.

The measured architecture choice is `JointSpanScorerConfig { hidden:128, hidden_layers:1, dropout:0.1, width_features:16, chunk_size:1024 }`, with 200,577 parameters. Selection was on the disjoint 784 records: exact mention recall 2719/12061 = .225437 and pair coverage 1065/5097 = .208946. The frozen native216 chosen/reference comparison below was then read from Spark `runs/exp/span-head-study/referee.json`; all six selection reports are in `selection.json`, and the selected head is `h128-l1/head.bpk`. See the [full six-arm study methodology and resource evidence](span_head_study.md).

| Native216 bank-only referee | Exact mention recall@64 | Positive ordered pair coverage | Missed exact mentions with any overlap | Cached-head wall s | GPU reservation h |
|---|---:|---:|---:|---:|---:|
| Selected h128-l1 | 873/3299 = .264626 | 367/1340 = .273881 | 823 | 20.6862 | .005746 |
| Legacy reference | 829/3299 = .251288 | 289/1340 = .215672 | 1118 | .8078 | .000224 |

The original table is a **bank-only, top-64** comparison with zero relation/backbone forwards after cache: learned-head evaluation disabled its threshold while the legacy reference preserved `.05`. The subsequent controlled check below resolves that mismatch. Neither result establishes an end-to-end F1 improvement or deployment promotion. Full chosen/reference extraction must explicitly record its threshold policy and use one shared evaluator; inference continues to honor the bundle's threshold. The overlap counts here are independent “any overlap” counts, not the earlier exclusive missing-span categories. The referee retained its exact original 216 rows/213 unique records and identity `ab2f3dff7d5194e6399e418325b40d92970731b04c20b94b1b52cd3abe7357fb`.

**Same-policy threshold control:** Spark `runs/exp/span-head-study/policy-check.json` evaluates both learned and legacy ranking with threshold disabled, then both at `.05`, without fitting, reselection, relation forwards, or changing the original referee/selection files. Each condition returns 13,824 spans, and the exact aggregate counts are identical across the two thresholds:

| Shared threshold | Learned mention recall / pair coverage | Legacy mention recall / pair coverage | Differences |
|---|---:|---:|---:|
| 0 (both) | 873/3299 / 367/1340 | 829/3299 / 289/1340 | +1.33 pp recall / +5.82 pp pairs |
| .05 (both) | 873/3299 / 367/1340 | 829/3299 / 289/1340 | +1.33 pp recall / +5.82 pp pairs |

The historical ranking screen passed under both measured same-threshold policies; comparing learned threshold0 to legacy threshold.05 did not explain the gain. The subsequent matched pair used threshold0 in both arms and the verified selected warm-start head. The cached check took24.7836 seconds (.006884 GPU-reservation hours); cache/JIT timing is not full extraction latency.


## Terminal-policy attribution and cap-96 comparison

The removed attribution tool evaluated three terminal policies on one ordinary encoding, proposal bank, refinement episode and feasible candidate-graph set per document:

1. `current`: configured constrained energy selection and the existing mention veto.
2. `posterior_only`: select the feasible finished graph with the largest sum of posterior log probabilities, rather than the smallest soft energy; retain the same mention veto.
3. `no_mention_veto`: retain the current selected energy graph but omit only mention-confidence suppression.

These are separate one-axis diagnostics, not a combined deployment policy. In-chain hard masks, any configured step-energy guidance, candidate generation, source offsets and source/input-ID checks remain unchanged. Posterior ties retain the lowest candidate index. Alternative policies have distinct recorded fingerprints; calibration is neither fitted nor applied.

The report gives TP/FP/FN, precision/recall/F1, bank coverage, emitted positive slots and unscored positive slots for each policy, plus **paired 95% bootstrap differences versus current**. This new diagnostic bootstrap resamples canonical-record-hash clusters, preserving all repeated referee-row exposures together (213 clusters for the historical216 rows). Source/language slices use the same paired method.

Every gold triple with available endpoints records four hit indicators: final-chain base argmax, terminal constraint projection, energy selection, and mention veto. The reported final-loss bucket identifies the last stage that lost a recoverable label; a later rescue is not incorrectly blamed on an earlier stage. All four indicators remain available for nonmonotonic loss/rescue inspection. “Base” here is before **terminal** projection, not an unguided encoder/denoiser control: earlier in-chain constraints remain fixed.


The historical comparison required identical weights, evaluator, ontology, cohort and ordered records, with only the cap changing. Fresh processes separated allocator high-water measurements. Its JSON artifacts retain extraction-time ratios and separately scoped CUDA/Linux memory counters.

### Frozen decision-head inputs

Each cap directory contains `slots.jsonl` and `graphs.jsonl`:

- Slot inputs are written for source-rated mapped native pairs, plus **all proposed pairs in Re-DocRED documents as context**. Unmatched endpoints remain unsupervised even there; no missing endpoint or unknown pair is converted to NONE/NO_RELATION.
- Inputs include relation distributions before/after terminal masking, entropy and top-two margin, subject/object span scores and mention product, stage and alternative-policy labels, per-label local energies, per-candidate incident-edge energy sums, graph energy/posterior scores, soft-rule counts, constraint component status and forbidden labels, actual distance bucket/direction, and optional model entity types.
- Graph records preserve the bank, candidate label graphs, hard-constraint reports, energy and posterior scores, soft-rule weights/counts, selected candidate IDs, record/bank/source hashes, and slot endpoints.
- Incident-edge energy is assigned fully to each endpoint; halve its sum over slots to reconstruct graph pair energy. Null posterior log scores denote negative infinity, not an imputed finite feature.
- Native label sets are retained per mapped entity pair, including ambiguous mention aliases. Each slot explicitly carries relation eligibility and its original split.
- **These fixed-cohort captures are validation diagnostics/selection data, not decision-head fitting data.** Future head-only fitting must collect equivalent observed inputs on training records, keep these referee records reserved, and preserve the same eligibility discipline. The report marks this restriction.

The historical disabled/enabled capture regressions compared terminal decisions, constrained posteriors and categorical energy bits. Observed CUDA cap64 runs reproduced aggregate decisions and emitted/unscored totals exactly. No unmeasured GPU tensor-bit comparison is implied.

CPU implementation checks: evaluator tests24/24 passed; guidance diagnostics3/3 passed (including actual ndarray disabled/enabled terminal decision and posterior bit parity); span-study metrics/cohort tests5/5 passed; categorical energy capture bit-parity test1/1 passed. Local release `eval_modes` build passed. These CPU checks do not execute the encoder on a GPU; completed guarded GPU results and resource accounting are reported below.

## H070: the registered cross-policy exception

`compare_modes --h070 PINNED_COMPARISON.json --output RESULT.json` reads the six strict proposed-mode endpoint reports on CPU. It does not invoke either decoder or run a tier. The regular two-report command still rejects different query policies.

The admission JSON has exactly these fields:

- `cohort_sha256`, `trusted_inventory_sha256`: the frozen native216 ordered inventory digest and scoring manifest digest.
- `deadline_ns_by_record`: positive integer ceiling in nanoseconds for every canonical hash, from the frozen cost profile. `trusted_count_by_record`: only the frozen trusted intersection, mapping each hash to its distinct reference count. Omission here means unknown, not zero.
- `control`, `treatment`: each contains `evaluator_sha256`, `posterior_policy_sha256` and the **complete** `query_policy` object pinned from that arm. Control uses the original faithful-run-2 fixed-slot policy, not a treatment run with a disabled residual. Treatment specifies `canvas: "adaptive slot births from zero; local EMPTY"`, `max_slots` (operational limit) and `max_calls: 320` (registered comparison only).
- `checkpoints`: three objects in +24, +48, +72 order, each with integer `offset` and `control`/`treatment` report paths relative to the admission JSON. The reader checks each report's actual `manifest.optimizer_steps` against 8064 plus its offset.

Both pinned evaluators must report the actual cap, deadline map, ordered cohort, trust, elapsed extraction time, legal endpoint counters and explicit no-readout records in the same scoring schema. A pre-H070 aggregate-only historical report cannot be substituted. The historical cost calibration is not a quality arm. Evaluator/policy hashes, matched training, historical replay parity and physical resource limits must be established **before** the tier; the reader does not establish that provenance from quality measurements.

The result separates package quality from the `q_theta`–`q0` comparison on the treatment's own prestates. It reports all five sources and the pooled result. Each paired bootstrap draw keeps a canonical document's repeated exposures, both endpoints, both arms and all three checkpoints together. It pools micro counts within a checkpoint and averages the three checkpoint estimates equally. Trusted no-readout rows contribute to exact-count denominators but not absolute-error denominators. A missing count subset or missing pressure evidence is never a zero score.

## Paired full-run F1 referee

The CPU-only `compare_modes` command compares standard reports produced by the **same frozen evaluator**, using strict `proposed_entities` per-document counts:

```sh
cargo build --release --bin compare_modes
target/release/compare_modes \
  --control CONTROL/eval-native216.json \
  --treatment JOINT/eval-native216.json \
  --bootstrap 2000 --seed 20261016 \
  --output runs/exp/paired-strict-proposed.json
```

It requires the fixed native-216 validation protocol, exact ordered record identities in both inventories/documents, the same cohort and evaluator hashes, and equal non-joint proposal settings (including cap, threshold, prior and enumeration). It checks that document counts sum to each report's overall counts. Model and posterior-policy hashes may intentionally differ between trained arms and are retained. Large boundary examples and unrelated modes are skipped while reading; the command does not load a model or initialize a GPU.

Each bootstrap replicate resamples canonical-document clusters and aggregates micro TP/FP/FN **inside** the replicate, using identical draws for both arms. The historical 216 rows contain 213 unique documents, so repeated exposures stay together. The report gives treatment-minus-control precision/recall/F1, coverage and emitted/unscored count differences with paired 95% percentile intervals—not an overlap test on independent F1 intervals.

The primary statistical F1 gate is `go` only when the paired difference's lower 95% bound is strictly positive. An interval including zero is `no_go` because a gain has not been demonstrated, **not** proof of equivalence. A wholly negative interval is a regression. This screen is not deployment approval: experiment journals must still establish matched training budgets/order, source-rated precision excludes unknown outputs, and bank-mechanism evidence remains separately inspectable.

Implementation evidence: the four paired-comparison CPU regressions passed (positive/zero/negative interval decisions, matched identities/settings/evaluator, aggregate-count agreement, duplicate clustering, and typed report reading); release `compare_modes` build passed. This is a separate CPU executable and does not rebuild or replace the matched pair's frozen `e7ec2cfa…` evaluator. The real matched-pair verdict follows.

## EXP-002 matched warm128 continuation: full extraction referee

Source: copied step2428 model `4f58f891…`; both arms continue for245 updates /1,977,934 actual tokens, with8,192-token batches, proposal cap64 and threshold0. The treatment additionally starts from the selected h128-l1 head, whose earlier head-only pretraining consumed20,000 exposures /2,439,226 tokens; that extra head pretraining is not concealed as part of the equal continuation budget. Encoder and pair encoder remain frozen; bank-aware adaptation is disabled.

Spark `runs/exp/exp002-matched-warm128-design.json` records equal ordered committed batches and physical shapes, common batch-sequence hash `b911ad11e0c757a72dce18479c43f6f1d9337c919068ee0ba41b8d09ea950c94`, common journal hash `844cc77af758158568928b45956edac161df62da149b6929bf4a210fc0b218a8`, and zero new recovery splits/skips. Both use trainer `6239343b…` and evaluator `e7ec2cfa…`. Final model hashes: control `016bb13c2513db90e0cd7ccf368a3cf6d5eb7a2b945be9ff9649f18695be3e1a`, joint `93fb231533b57a9989e5ede62a6ebbce1c13b36b4b972d2550b45cfe7c88c69c`.

Reports are at Spark `runs/exp/exp002-matched-warm128-{control,joint}-2428/eval-native216.json`; complete precision/recall/count/coverage intervals and source/language slices are retained there. The F1 intervals below are those reports' row-bootstrap intervals; the promotion decision instead uses the paired canonical-document-cluster interval.

| Arm / mode | TP / FP / FN | Precision | Recall | F1 [reported95% CI] | Span recall | Pair coverage | tok/s | Mode GPU h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control / provided | 472 /686 /937 | .4076 | .3350 | .3677 [.3210,.4112] | 1 | 1 | 217.0 | .0587 |
| Joint / provided | 472 /686 /937 | .4076 | .3350 | .3677 [.3210,.4112] | 1 | 1 | 184.5 | .0691 |
| Control / proposed | 56 /68 /1353 | .4516 | .0397 | .0731 [.0493,.0982] | 811/3299 = .2458 | 292/1340 = .2179 | 275.2 | .0463 |
| Joint / proposed | 77 /125 /1332 | .3812 | .0546 | .0956 [.0635,.1320] | 835/3299 = .2531 | 314/1340 = .2343 | 224.3 | .0568 |
| Control / masked | 47 /179 /1362 | .2080 | .0334 | .0575 [.0395,.0766] | .2458 | .2179 | 190.1 | .0670 |
| Joint / masked | 66 /264 /1343 | .2000 | .0468 | .0759 [.0525,.1007] | .2531 | .2343 | 243.1 | .0524 |
| Control / gold-bank masked | 359 /609 /1050 | .3709 | .2548 | .3021 [.2630,.3420] | 1 | 1 | 434.9 | .0293 |
| Joint / gold-bank masked | 363 /621 /1046 | .3689 | .2576 | .3034 [.2649,.3426] | 1 | 1 | 405.8 | .0314 |

**Paired primary verdict: NO_GO for promotion.** Joint-minus-control strict proposed F1 is **+.02253344**, paired95% CI **[-.00762937,+.05563142]**, from2,000 resamples /seed20261016 /213 canonical clusters preserving216 exposures. This is an inconclusive gain, not evidence of equivalence or a demonstrated regression. The exact CPU artifact is retained both locally and on Spark at `runs/exp/exp002-matched-warm128-referee/paired-proposed.json`. Independent interval overlap was not used.

Post-continuation bank gains are smaller than the frozen head study: mention recall +.007275 (CI[-.007083,.020863]); pair coverage +.016418 (CI[-.007718,.040011]), below the3-point practical mechanism screen. Missing-span FN improve1068→1045, while wrong-relation-at-available-endpoints FN change285→287; no pointer errors occur in proposed mode. Thus21 additional TP accompany57 additional rated FP. Proposed emitted/unscored positive slots are799,848 /799,724 for control and804,964 /804,744 for joint; these unscored outputs remain unknown, not asserted false positives.

Resource scope: training reservation control2,856.47s (.79346h), joint3,170.67s (.88074h); training wall throughput692.44 vs623.82 tok/s. Full four-mode evaluator wall is729.931s for control and759.765s for joint, excluding the small enclosing scope overhead. Per-mode times above are wall-reservation times, not summed concurrent document latencies.

Recommendation: do not promote the warm scorer as a demonstrated end-to-end winner or extend unchanged production phase2 on these results. Retain it for inference attribution and bank-aware adaptation diagnosis. The actual observed veto counts below distinguish suppression from energy-selected NO_RELATION; simply subtracting all NO_RELATION decisions would be incorrect.

## Historical training-record capture limitation

The removed attribution runner captured the fixed **validation** referee only. Those files remain diagnostic inputs and must not fit future heads. This experiment did not generate training-split caches. The old span-bank feature schema and its proposed replay route are not operational under EXP-004.

## Observed terminal-policy attribution at cap64

Frozen `e7ec2cfa…` was run on both final matched checkpoints, one document at a time, with the exact native216 referee. Current-policy TP/FP/FN and emitted/unscored totals reproduced each standard report exactly. Each alternative reuses that same document's encoding, bank, posterior and feasible candidate graphs; no retraining, threshold change or simultaneous policy combination was introduced.

| Arm / policy | TP / FP / FN | Precision / recall | F1 | Emitted / unscored positive slots | Paired ΔF1 vs current [95% CI] |
|---|---:|---:|---:|---:|---:|
| Control / current | 56 / 68 / 1353 | .4516 / .0397 | .073059 | 799848 / 799724 | 0 |
| Control / posterior-only | 56 / 68 / 1353 | .4516 / .0397 | .073059 | 799848 / 799724 | 0 [0,0] |
| Control / no veto | 80 / 98 / 1329 | .4494 / .0568 | .100819 | 800511 / 800319 | +.027760 [.004901,.055703] |
| Joint / current | 77 / 125 / 1332 | .3812 / .0546 | .095593 | 804964 / 804744 | 0 |
| Joint / posterior-only | 77 / 125 / 1332 | .3812 / .0546 | .095593 | 805049 / 804829 | 0 [0,0] |
| Joint / no veto | 79 / 128 / 1330 | .3816 / .0561 | .097772 | 805121 / 804892 | +.002179 [-.000247,.007232] |

All intervals use the paired 2,000-resample / seed20261016 / 213-canonical-cluster protocol. Bank recall/coverage is unchanged within an arm: control811/3299 mentions and292/1340 pairs; joint835/3299 and314/1340.

| Current-policy attribution | Control | Joint |
|---|---:|---:|
| Gold triples with available endpoints | 341 | 364 |
| Final loss at base argmax | 261 | 285 |
| Final loss at terminal constraints | 0 | 0 |
| Final loss at energy selection | 0 | 0 |
| Final loss at mention veto | 24 | 2 |
| Recovered gold triples | 56 | 77 |
| Positive slot decisions actually suppressed by veto | 663 | 157 |
| Suppressed positives on unscored endpoints/pairs | 595 | 148 |

The veto count means **energy-selected positive slots changed to NO_RELATION**, not every invocation where NO_RELATION wins. Gold-label counts are deduplicated triple effects, not slot counts. “Base argmax” is the final chain before terminal projection; in-chain constraints remain held constant.

Interpretation: posterior-only selection provided no rated F1 gain. Removing veto improved the legacy control, while the scorer's gain remained inconclusive. Without veto, controlF1 was .100819 versus joint .097772 (joint-minus-control -.003047). Thus the current-policy scorer point gain largely reflected its smaller veto penalty, not improved unvetoed relation output. This is descriptive decomposition without a further cross-arm significance conclusion. Missing endpoints and base relation decisions remained dominant.

Reports: Spark `runs/exp/attribution/exp002-warm128-{control,joint}/cap-64/report.json`. Their `slots.jsonl` captures contain32,374 /32,397 rows (1,265,720,303 /1,266,912,639 bytes), respectively; each `graphs.jsonl` has216 rows. These are retained validation diagnostics, not fitting data.

Resource scope: control evaluator410.466s (.11402h), joint401.417s (.11150h); extraction-only throughput115.16 /117.80 tok/s. Peak tracked CUDA committed memory is2.640GiB for both; peak Linux RSS .745 / .761GiB. Timing includes observation inside extraction but excludes later JSONL writes; file-writing/bootstrap overhead remains in total evaluator wall. Fresh guarded processes/environments were used sequentially.

## Joint checkpoint cap96 versus cap64: measured result

Both fresh processes used the same final joint model `93fb2315…`, evaluator `e7ec2cfa…`, threshold0, hard constraints, configured energy selection and mention veto. Only the proposal cap changed. Native216 identities/order and policy-without-cap fingerprints matched; no fitting or retraining occurred.

| Current proposed policy | TP / FP / FN | Precision / recall | F1 [paired-cluster absolute95% CI] | Mention recall | Pair coverage | Extraction tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Cap64 | 77 / 125 / 1332 | .3812 / .0546 | .095593 [.064331,.129360] | 835/3299 = .253107 | 314/1340 = .234328 | 117.80 |
| Cap96 | 99 / 155 / 1310 | .3898 / .0703 | .119062 [.084539,.157114] | 1028/3299 = .311610 | 391/1340 = .291791 | 53.95 |

**Cap96 improved quality on this historical fixed checkpoint:** paired ΔF1 **+.02346914**, 95% CI **[+.01280918,+.03581639]**. Pair-coverage difference was+.05746269 (CI[+.04003630,+.07673388]); mention-recall difference+.05850258 (CI[+.04794627,+.06909976]). TP increased22 (CI[12,35]), rated FP increased30 (CI[17,46.025]), and recall increased.01561391. Precision's +.00857566 point difference had CI[-.02857968,+.04359709], so neither improvement nor noninferiority was established.

| Measured cost | Cap64 | Cap96 |
|---|---:|---:|
| Sum of single-document extraction seconds | 389.476 | 850.350 |
| Mean / p50 / p95 document seconds | 1.803 / 1.249 / 3.187 | 3.937 / 3.269 / 5.455 |
| Total evaluator seconds / reservation h | 401.417 / .11150 | 873.874 / .24274 |
| Peak tracked CUDA committed GiB | 2.640 | 2.638 |
| Peak process RSS GiB | .761 | .972 |
| Emitted / unscored positive slots | 804964 / 804744 | 1815799 / 1815523 |

The measured extraction-time multiplier is **2.1833×**, not a forecast from the slot-count ratio. Memory is the separately recorded **process high-water**, not isolated per-bank activations; nearly equal CUDA peaks do not establish equal allocation at every stage. These single-stream, attribution-enabled timings are not directly comparable with the earlier four-worker standard evaluator throughput.

Cap96's available-endpoint gold triples total447:343 end as base-argmax losses,1 as energy-selection loss,4 as veto losses, and99 are recovered;962 triples lack bank endpoints. At the same cap96 bank:

| Diagnostic policy | TP / FP / FN | F1 | Paired ΔF1 vs current [95% CI] | Emitted / unscored |
|---|---:|---:|---:|---:|
| Posterior-only | 100 / 154 / 1309 | .120265 | +.001203 [0,.004208] | 1815962 / 1815686 |
| No veto | 103 / 158 / 1306 | .123353 | +.004291 [.000828,.008025] | 1816264 / 1815974 |

The cap96 veto suppresses465 positive slot decisions (451 unscored), losing4 unique gold triples. The small no-veto recovery is a diagnostic, not approval to hand-remove the rule or fit a head on the referee. Most error still comes from missing endpoints and base relation classification.

Artifacts: Spark `runs/exp/attribution/exp002-warm128-joint/cap-{64,96}/report.json` and `cap-comparison.json`. Cap96 retains73,150 slot rows (2,863,121,799 bytes) and216 graph rows (116,171,240 bytes). Across control64, joint64 and joint96,137,921 slot rows and648 graph rows were retained under `runs/exp/attribution/`, all marked validation-only. Total guarded-command wall was1,691.47s (.46985h), within the initial one-GPU-hour reservation; all processes ran sequentially and exited before GPU release.

**Recommendation:** keep cap96 as the measured quality-oriented inference comparison when its 2.18× latency is acceptable. This does **not** reverse the scorer-versus-control NO_GO, compare the scorer against an unmeasured legacy-cap96 control, or establish deployment readiness. Do not silently adopt96 for bank-aware training: its9,120 ordered slots exceed the existing4,096 execution budget (cap64 uses4,032). Main must explicitly choose the bank-arm cap, matching baseline and feasible graph budget. No training-split decision-head cache was generated; the required train-only route is documented above. GPU ownership was handed back to E2ETrain after these measurements.


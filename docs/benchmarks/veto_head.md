# Learned relation-existence head

> **Historical head/controller record.** The A3 source-policy description below is also superseded by native v6 A5; see [`../references/joint_circuit.md`](../references/joint_circuit.md). No controller or training-policy option is retained by this experiment log.

> **Historical record, before the19 October EXP-004 amendment.** This separate frozen capture/fitting
> experiment and its commands are not the deployed training path. Current EXP-004 uses the jointly
> trained FactOutputDecider with BoundaryPairScorer, DuplicateFactDetector, SameEntityLinker and
> RefinementDecider under source policy `learned_output_heads_v3`; it has no separate head capture/fitting pass.
> Native validation selects proposed strict F1 over eight live calls. The existing production run is unchanged.
> The source checkpoints, measurements and hashes below remain historical evidence.

## Purpose and fixed comparison

This experiment replaces only the fixed mention-confidence veto. It does not change the selected relation label, source encoding, mention bank, grounding, constraint solver, candidate graphs, or energy selection. A learned score below 0.5 suppresses the energy-selected label to `NO_RELATION`; a score at least 0.5 keeps that label. The ordinary extraction and validation defaults remain unchanged. No probability-plus-energy reranker is introduced.

All source forwards use the joint warm128 **step2673** bundle at Spark `runs/exp/exp002-matched-warm128-joint-2428/latest`. No production bundle is written. Artifacts belong to `runs/exp/veto-head/`.

## Training capture and annotation semantics

`veto_head capture-train` restores the copied checkpoint's `ProductionDataLoader` state, preserving its sampler, saved shard positions, pending records and exposure order, then calls `next_batch(2)`. It requests 2,048 training exposures and checks `split: train` on every record. Caps alternate 64/96 by exposure index; confidence threshold is zero, as in the source experiment. Every frozen forward enters the ordinary observed extraction path in validation mode. The source weights and existing heads are not trained.

The saved short-arm loader has its original stopping-token ceiling:5,888,442 delivered stage tokens against a5,888,356-token target, with pending documents still available. Capture extends only that **in-memory loader copy** to at least its current delivered tokens plus `requested_documents * encoder_max_tokens` (14,277,050 tokens for this capture); it does not reset sampler positions or modify checkpoint JSON. Both original and capture loader configurations are recorded. The first attempt drained244 pending records in779.86 seconds and is preserved as `failed-training244.jsonl` with an actual-executable manifest; it is excluded from fitting.

The compact JSONL retains per-document source/language/split, canonical-record and mention-bank hashes, cap, gold label-set triples, ordinary strict counts, extraction time, known mapped slot endpoints, and the complete input vector. Training manifests record the ordered exposure inventory, realized source/language counts, final copied loader state, executable/model/resume/data hashes and full extraction configuration. Unmapped slots are counted but do not consume fitting rows. Known mapped slots without an allowed target carry `target: null`; they have zero loss.

The exact existing alias matcher maps raw mention alternatives to native entities. A mapped slot is positive if any rated alternative has a positive relation. A negative requires an observed `NO_RELATION` label on every mapped alternative. **Explicitly rated negatives from any native source receive full weight**; only exhaustive Re-DocRED additionally supplies negative labels for every unannotated native pair. No unmatched mention, unknown pair, missing endpoint or unrated partial-source pair becomes a negative. The binary target is existence of any known positive relation, not correctness of the already selected predicate.

### Input schema `relation-existence-probabilities-v1`

Inputs use **probabilities, not relation logits plus probabilities**. In order:

1. The complete terminal relation probability vector in ontology order, including `NO_RELATION`.
2. Relation entropy, top-two margin, and the subject/object mention-score product used by the old veto.
3. For each endpoint: pointer entropy, maximum probability, top-two margin and NONE probability. Fixed endpoints have probability one and NONE mass zero; masked-pointer extraction uses its observed pointer posterior.
4. Subject/object raw span scores, raw span byte widths, bank entity count, graph slot count, distance bucket and direction.
5. Subject/object type-presence flags and observed type indexes, with a distinct absence flag.
6. The complete learned local-energy vector in ontology order. These are separate energy terms, not duplicate relation logits.
7. For every feasible candidate graph: its selected slot label, local energy, incident-edge energy, whole-graph energy, posterior log score and presence flag, all four soft-rule counts, and each namespace's fallback/component-presence/assignment-count/status inputs.
8. A per-relation forbidden-label indicator vector.

An absent graph posterior log score has a presence flag of zero and a zero numerical channel. It is not treated as an observed zero score. No fitting input contains source labels, gold targets, source/language IDs, the old veto decision, or alternative-policy decisions. Training-only normalization uses the supervised fitting rows; the same saved affine transformation is applied at extraction.

## Capacity and cap selection

Capacity is selected only on the exact **784-record complement** defined by the shared native-1000 selector. The selection cohort is canonical-hash disjoint from native216. It is not a test split. `capture-selection` captures these 784 records separately at64 and96; no native216 model forward is needed for capacity selection.

The declared arms are a linear baseline,32x1,64x1,32x2 and64x2 ReLU MLPs. All use seed20261017, 2,000 AdamW updates, minibatches of64 observed slots, learning rate0.001, weight decay0.0001 on weights and no bias decay. Each minibatch draws three quarters of its documents from exhaustive Re-DocRED and one quarter from the other sources' known-labelled documents when available. Documents are uniform within those groups; observed positive/negative classes within each document receive equal draw mass when both exist. Unknown slots are never drawn.

The deterministic capacity ordering is highest strict source-rated triple F1 on selection784 **at cap64**, then fewest parameters. There is no threshold, duration or learning-rate search. `selection.json` records all five arms and freezes the choice before the referee. Separate `cap-confirmation.json` compares96 against64 on selection784 for both the unchanged rule and the selected head.

## Once-only native216 referee

Only after `selection.json` exists, `finish` replays the preserved step2673 joint attribution observations in `runs/exp/attribution/exp002-warm128-joint/cap-{64,96}/`. These files are never passed to fitting or normalization. The importer checks their source model, ontology, record/bank identities and exact historical native216 cohort hash. It reconstructs the same head input vector from the observed raw signals, without a second encoder/denoiser forward.

At each cap, reports compare learned head, existing veto, and no veto on identical observations. Strict micro triple counts retain all gold positives, including missing-bank false negatives. Predictions are deduplicated source-rated entity-pair-label triples; unknown outputs remain unscored, not false positives. Paired95% intervals use2,000 canonical-record-cluster bootstrap draws, seed20261017, preserving repeated historical referee exposures together. Compact replay reports do not re-estimate the omitted unknown-output inventory. `finish` refuses to overwrite an existing completed `referee.json`.

## Explicit use and reproduction

```sh
./scripts/remote.sh cargo build --release --features cuda \
  --bin veto_head --bin extract --bin eval_modes

# Each capture uses a fresh CubeCL environment and runs sequentially on the Spark.
systemd-run --user --scope -p MemoryHigh=74G -p MemoryMax=80G -p MemorySwapMax=0 \
  timeout 14400 env CARGO_BUILD_JOBS=12 \
  CUBECL_ENVIRONMENT=runs/exp/veto-head/cubecl-training-UNIQUE.json \
  target/release/veto_head capture-train \
  --bundle runs/exp/exp002-matched-warm128-joint-2428/latest \
  --output runs/exp/veto-head --training-documents 2048

# Repeat capture-selection at64 and96, with separate fresh environments.
target/release/veto_head capture-selection --cap 64 \
  --bundle runs/exp/exp002-matched-warm128-joint-2428/latest --output runs/exp/veto-head

# Head fitting and all policy replay are CPU-only, even in a CUDA-linked executable.
target/release/veto_head study --output runs/exp/veto-head
target/release/veto_head finish --output runs/exp/veto-head

# Optional extraction or native validation, never the default.
target/release/extract --bundle BUNDLE --input document.txt \
  --relation-existence-head runs/exp/veto-head/CHOSEN/head.json
target/release/eval_modes --bundle BUNDLE --output REPORT.json --cap 64 \
  --relation-existence-head runs/exp/veto-head/CHOSEN/head.json
```

Attachment checks the model-weight hash, complete ontology order and extraction-policy fingerprint with the bank cap normalized to64. The same policy check runs on each extraction, so mutating other decoder settings after attachment cannot silently reuse a fit. Existing calibration is disabled because its temperature fits describe the fixed veto, not this learned decoder. Extraction reports record the attached head SHA256. CPU tests exercise zero-loss unknowns and explicit native negative eligibility, live/captured feature parity including null energy observations, linear/MLP fitting and serialization, malformed shapes, nonfinite inputs, training-split enforcement, policy binding and triple deduplication. No local GPU is used.

## Implementation checks

Executed locally with `RUST_TEST_THREADS=1`, the five `eval::veto_head::tests` regressions passed. The shared attribution capture regression also passed, including complete native/compact feature-vector parity and exhaustive-source zero-loss context handling. These are CPU checks, not GPU quality measurements. Initial toy optimizer checks with an unstudied four-unit model failed convergence assertions; the final regression exercises the declared32-unit capacities and the same2,000-update budget as the study.

The fresh Spark CUDA build passed for `veto_head`, `extract` and `eval_modes`. Frozen binaries are under `runs/exp/veto-head/executables/`:

- Capture executable `veto_head` SHA256: `27e80272ffb3edd15373c2875cab0317519fdf0e861a1c3e7d3756dfc8e7e291`.
- CPU fitting/referee executable `veto_head-study` SHA256: `1ebf759c0e6c5bf42ebba7133317a1bbd7ecd81dde81e361cdbe57efe56ef255`.
- Extraction executable SHA256: `243fdd4e338c065849292ecd81126740f3f03765571cd550ee084cbc437df93c`.
- Validation executable SHA256: `42af36c4947ed10512981a7ef333d1c74630f04a0e429d052cbe068117db95cc`.


## Completed training capture

The successful frozen capture contains **2,048 unique train records** and a consistent **2,913-input** vector across both caps. It took4,615.77 process-wall seconds (1.2822 GPU-reservation hours); enclosing guarded-command wall was4,622.58 seconds. The failed244-record attempt adds779.86 seconds. No source weight or production artifact was changed.

| Source | Training records | Positive slots | Negative slots | Unlabelled mapped slots |
|---|---:|---:|---:|---:|
| SREDFM |595|528|0|0|
| REDFM |349|264|0|0|
| KLUE |490|103|26|0|
| WebRED |421|131|219|0|
| Re-DocRED |193|8,515|81,049|10|
| **Total** |**2,048**|**9,541**|**81,294**|**10**|

Thus Re-DocRED supplies89.2% of observed positive slots and99.7% of negative slots, including all exhaustive absent-pair negatives. The capture counts13,297,133 unlabelled graph slots, including10 retained mapped rows with ambiguous alternatives; all have zero loss. Large numbers of slots sharing a document are not independent examples. Capacity selection therefore uses document-disjoint validation F1, not just fitting BCE.

- Model SHA256: `93fb231533b57a9989e5ede62a6ebbce1c13b36b4b972d2550b45cfe7c88c69c`.
- Final training JSONL SHA256: `5403eb04516a3d1aa0b657c9f23b0279b3929fe9ca82d1b2cb2e047352ee49df`.
- Full inventory: Spark `runs/exp/veto-head/training-summary.json` and `training-manifest.json`.

Before any fitting, a target-only CPU repair restored full weight to26 explicitly rated KLUE negatives and219 WebRED negatives. Original train-shard checksums and all compatible exact mention alternatives were checked; the10 ambiguous Re-DocRED slots stayed zero-loss. `retarget.ts` changes only the literal target-mask tokens and the corresponding unknown-slot counters, preserving every feature-value byte. The original data SHA256 is `6d729310b518f07f8ba2a1665d7679a4e183fd50906475aecd598379316300f8`; `retarget.json` records the transition, script SHA256, native shard hashes and per-source counts. No GPU re-capture or source-bundle edit was needed.



## Completed independent cohort captures

Both caps contain the same784 unique records, ordered-cohort SHA256 `f7c8ee6a480df060e11034a135fce2773252365ccd009aa1c806d5db9fdad8b1`, matching the earlier span-head study's separate selection cohort. Its source mix is530 SREDFM,202 REDFM,26 Re-DocRED and26 KLUE records. No native216 model forward was run for this study.

| Existing veto / cap | TP / FP / FN | Exact matched spans | Positive pair coverage | Extraction seconds | Complete capture seconds |
|---|---:|---:|---:|---:|---:|
|64|330 /438 /4,972|2,660 /12,061|994 /5,097|1,164.207|1,173.693|
|96|429 /590 /4,873|3,377 /12,061|1,276 /5,097|2,763.224|2,783.633|

These are strict source-rated counts on identical weights; unlabelled outputs are not scored. Cap96 extraction took2.3735x cap64 in this single-document-stream capture. Bootstrap cap confirmation appears in the final comparison below, rather than selecting a cap from native216.

- Cap64 JSONL SHA256: `c18b2f965ea5d31057c223766a9fd44a7a30063039c0732a6e64d9deb7744726`.
- Cap96 JSONL SHA256: `7e7171590c2231c88807a9bad18bbd22a670ba22f0d90d9e13d20e9e77ee7df9`.
- Source model and capture-executable hashes match the training capture. `selection-summary.json` records both inventories and measured times.

The GPU was released to the bank-adaptation run owner immediately after these forwards exited. Subsequent head fitting, selection and native replay are CPU-only. All successful capture commands plus the failed244-record attempt took9,363.21 guarded-command seconds, approximately2.6009 GPU-reservation hours. This excludes later CPU fitting and replay.


## Capacity study result

The fixed selection criterion chose **32 hidden units and two ReLU hidden layers**,94,337 parameters. Its strict selection784 F1 is0.110288, compared with0.108731 for the existing rule. The paired improvement is+0.00155660,95% CI[+0.00027766,+0.00303179]. This selection-cohort interval is descriptive after comparing five capacities, not the final adoption evidence.

| Head | Parameters | Selection784 TP / FP / FN | Strict F1 | Final minibatch BCE | Optimizer seconds |
|---|---:|---:|---:|---:|---:|
| Linear |2,914|335 /446 /4,967|0.110143|0.289449|0.934|
|32x1|93,281|334 /440 /4,968|0.109941|0.224777|18.963|
|**32x2**|**94,337**|**335 /438 /4,967**|**0.110288**|**0.235086**|**31.987**|
|64x1|186,561|334 /440 /4,968|0.109941|0.220436|37.642|
|64x2|190,721|334 /442 /4,968|0.109905|0.234721|75.806|

The linear baseline is very close; this study does not establish a general advantage for depth. The wider models do not improve selection F1. All five share the same slot draws, target policy, fixed0.5 operating point and2,000-update budget. Final minibatch BCE is not a full-training or validation loss estimate.

The complete CPU-only study command took214.66 seconds, including loading, normalization, fitting, selection inference and paired summaries. It ran after GPU release.

- Selected head: `runs/exp/veto-head/h32-l2/head.json`.
- **Head SHA256:** `ca7911f2dd107bef4d12b9e2b1d69f6adee5168f62f49792e6d20a3544536249`.
- Frozen `selection.json` SHA256 before the referee: `c11ba1113d20796ead5c0e55aade2392f222e314b98be354e9aaab15c7aaea1a`.
- Per-arm weights, reports and learning curves are retained under `h0-l0`, `h32-l1`, `h32-l2`, `h64-l1`, and `h64-l2`; `study-summary.json` collects their counts and provenance.


## Once-only native216 referee

The historical216 rows /213 canonical-record clusters and cohort SHA256 `ab2f3dff7d5194e6399e418325b40d92970731b04c20b94b1b52cd3abe7357fb` were preserved. The importer reproduced each document's original rule TP/FP/FN before comparing the selected head. The completed referee was not rerun, and its observations never entered fitting or normalization.

| Cap | Terminal policy | TP / FP / FN | Strict F1 [95% CI] | Paired ΔF1 against rule [95% CI] |
|---|---|---:|---:|---:|
|64|Existing veto|77 /125 /1,332|0.095593 [0.064323,0.130085]|0|
|64|Selected32x2|79 /126 /1,330|0.097893 [0.065858,0.133676]|+0.002301 [-0.000196,+0.007464]|
|64|No veto|79 /128 /1,330|0.097772 [0.065854,0.133489]|+0.002179 [-0.000267,+0.007371]|
|96|Existing veto|99 /155 /1,310|0.119062 [0.084146,0.159367]|0|
|96|Selected32x2|102 /157 /1,307|0.122302 [0.087440,0.161415]|+0.003240 [-0.001348,+0.007661]|
|96|No veto|103 /158 /1,306|0.123353 [0.088397,0.162716]|+0.004291 [+0.000894,+0.008122]|

Learned-minus-no-veto is+0.00012116,95% CI[0,+0.00031312], at64, and-0.00105114,95% CI[-0.00376602,+0.00018275], at96. At96 the head drops one correct triple and one false positive relative to no veto. At64 it preserves no-veto's correct triples while dropping two false positives. Neither result demonstrates that the MLP is preferable to the simpler no-veto comparison.

The CPU-only finish command took79.47 seconds, including cap confirmation, original capture reads, parity checks and bootstrap summaries.

- `referee.json` SHA256: `30ff24781d2619b02a4cf3fb064a485ca52a300ae7f45eae25a2e634202300c2`.
- `cap-confirmation.json` SHA256: `a9420b84f392a8a7b51846f3dae8daa58baf5a85de0a58a42b1d1ca831b05350`.
- `final-summary.json` collects the six policy/cap results, paired differences and the independent-cap comparison.

## Independent cap confirmation and recommendation

On selection784, cap96-minus64 strict F1 is **+0.02700655**,95% CI **[+0.02008980,+0.03518517]**, with the existing rule. The selected head gives+0.02746865,[+0.02034825,+0.03549936]. Exact mention recall increases+0.05944781,[+0.05438799,+0.06493006], and directly measured positive pair coverage increases+0.05532666,[+0.04568792,+0.06533377]. Thus the inference cap96 gain is confirmed outside native216, at the measured2.3735x extraction-time cost.

**Recommendation: do not adopt this learned head; use inference cap96 when that cost is acceptable.** The selected32x2 head has a small positive point difference against the rule at both caps, but both untouched-referee intervals include zero. Its tiny selection-cohort advantage does not establish a reliable adoption benefit. This is an inconclusive quality result, not evidence of significant harm.

The cap96 no-veto comparison does improve against the rule with a positive paired interval, and has the best native216 point F1. That simpler policy is available as evidence for a separate explicit decision; this task does not silently remove the fixed veto. Ordinary extraction defaults remain unchanged, and the MLP remains an explicit optional, exact-model/policy-bound artifact. Inference cap confirmation does not change the bank-adaptation training cap64 or its4,096-slot execution budget.

Selected head SHA256 remains **`ca7911f2dd107bef4d12b9e2b1d69f6adee5168f62f49792e6d20a3544536249`**. No production training was launched. All fitting, selection, referee, source-hash and configuration evidence is retained under Spark `runs/exp/veto-head/`.


## CPU-only information follow-up: protocol

The follow-up uses the existing selection784 captures and training cache only; native216 is reused solely to characterize the already reported mistakes. It runs one CPU thread, performs no encoder/denoiser forward and does not change the selected head, referee, operating point or production defaults.

Two error groups are measured as deduplicated document/entity-pair/label triples: **correct energy-selected triples suppressed by the gate**, and **wrong triples kept by the gate**. A correct triple is suppressed only when every supporting mention-slot is rejected. Wrong kept triples are further split into wrong predicates on known positive pairs versus predictions on explicitly negative pairs. Full source/language, native relation ID, recorded distance bucket, endpoint confidence, type and gold-mapping slices are written to the analysis artifacts. Feature buckets may overlap when different mention slots support the same triple; source/language/relation totals are additive. Confidence bins are fixed at0,.25,.5,.75,.9,.99,1 and are not fitted thresholds.

The keep/drop ceiling preserves the frozen energy-selected labels: it keeps every recoverable correct triple and removes every rated false positive. Missing-bank and wrong-label false negatives cannot be restored by that gate. A pure-correct-slot oracle checks whether ambiguous alias coupling prevents that triple ceiling from being attained. A separate existence-label oracle retains positive entity pairs regardless of whether the selected predicate is correct, exposing the difference between the fitting target and the evaluation target.

Nine leave-one-group-out32x2 heads are retrained for the same2,000 updates and seed, dropping relation probabilities/uncertainty, pointer scores, endpoint confidence, span/bank statistics, distance/direction, types, local energies, candidate-graph scores, or constraints. The dropped first-layer columns stay zero. A Re-DocRED-only fit uses only Re-DocRED normalization and labelled slots; its reference is the already trained mixed-data head. All ablations are evaluated on selection784 at64 and96; none is selected or evaluated on native216.

Discrimination diagnostics include frozen-score and existing scalar-feature AUROC, source/language-conditioned AUROC, input variation and contradictory labels on exactly equal feature vectors. They are descriptive, not an information-theoretic demonstration that no function of the current inputs could separate unseen examples.

The compact cache retains only rated mapped rows. Its omitted unmapped/unrated outputs have no correctness labels and cannot be called wrong outputs. Consequently the requested “both names map to gold” error slice is measured for `true`; the other stratum is explicitly unscored, with the original rule's aggregate unknown-output inventory reported separately. This is a capture/annotation coverage limitation, not evidence that those outputs are negatives.


### Error groups and keep/drop limits

Here **A** means a recoverable correct triple wrongly suppressed, and **B** means a rated wrong triple wrongly kept. “Wrong predicate” means the endpoints have a known positive relation, but not the emitted predicate. This distinction matters: the current fitting target is positive for that pair even when its selected predicate is wrong.

| Cohort / cap | Rule A / B | Head A / B | Rule B: wrong predicate / negative pair | Head B: wrong predicate / negative pair |
|---|---:|---:|---:|---:|
|Selection784 /64|5 /438|0 /438|336 /102|337 /101|
|Selection784 /96|8 /590|1 /592|469 /121|468 /124|
|Reused native216 /64|2 /125|0 /126|107 /18|107 /19|
|Reused native216 /96|4 /155|1 /157|136 /19|137 /20|

Thus77%/79% of the head's selection mistakes at64/96 are wrong predicates on positive pairs, not failures to recognize `NO_RELATION` pairs. The head recovers the rule's five/eight selection gold triples, but at96 introduces one different suppression: Italian REDFM `follows`. It does not materially reduce the much larger wrong-output inventory.

| Cohort / cap | Rule F1 | Head F1 | Perfect keep/drop F1 | Perfect existence-label gate F1 | Rule-to-perfect gap closed |
|---|---:|---:|---:|---:|---:|
|Selection784 /64|.108731|.110288|**.118858**|.112115|**15.4%**|
|Selection784 /96|.135738|.137757|**.152291**|.140718|**12.2%**|
|Reused native216 /64|.095593|.097893|.106183|.098936|21.7%|
|Reused native216 /96|.119062|.122302|.136243|.124848|18.9%|

The selection ceilings are335 /0 /4,967 and437 /0 /4,865 TP/FP/FN. These ceilings are actually attainable by a hypothetical slot gate on the rated subset: no mixed correct/wrong alias slot prevents them. They do not restore upstream wrong-label or missing-bank false negatives, and they say nothing about unscored outputs. Even a perfect **existence** classifier leaves339 /472 selection false positives at64/96, because those are wrong predicates on genuinely positive pairs. That objective is different from accepting the selected predicate.

### Source, language and relation slices

Each cell below is **rule A/B → head A/B**. The source/language rows are additive, and include every source/language represented by gate-eligible rated selection outputs.

| Source / language | Cap64 | Cap96 |
|---|---|---|
|KLUE/ko|0/3 →0/3|0/4 →0/4|
|REDFM/ar|0/10 →0/9|0/19 →0/18|
|REDFM/de|0/18 →0/18|0/24 →0/24|
|REDFM/en|0/13 →0/13|0/18 →0/18|
|REDFM/es|0/8 →0/8|0/10 →0/10|
|REDFM/fr|0/4 →0/4|0/5 →0/5|
|REDFM/it|0/6 →0/6|0/7 →1/7|
|REDFM/zh|0/2 →0/2|0/12 →0/12|
|Re-DocRED/en|5/128 →0/130|8/147 →0/153|
|SREDFM/ar|0/5 →0/5|0/8 →0/8|
|SREDFM/ca|0/14 →0/14|0/19 →0/19|
|SREDFM/de|0/18 →0/18|0/20 →0/20|
|SREDFM/el|0/5 →0/5|0/7 →0/7|
|SREDFM/en|0/21 →0/21|0/27 →0/27|
|SREDFM/es|0/8 →0/8|0/14 →0/14|
|SREDFM/fr|0/29 →0/29|0/43 →0/43|
|SREDFM/hi|0/6 →0/6|0/11 →0/11|
|SREDFM/it|0/19 →0/19|0/23 →0/22|
|SREDFM/ja|0/14 →0/13|0/15 →0/13|
|SREDFM/ko|0/3 →0/3|0/6 →0/6|
|SREDFM/nl|0/18 →0/18|0/24 →0/24|
|SREDFM/pl|0/11 →0/11|0/14 →0/14|
|SREDFM/pt|0/28 →0/28|0/42 →0/42|
|SREDFM/ru|0/11 →0/11|0/14 →0/14|
|SREDFM/sv|0/18 →0/18|0/29 →0/29|
|SREDFM/vi|0/11 →0/11|0/17 →0/17|
|SREDFM/zh|0/7 →0/7|0/11 →0/11|

All rule suppressions at64 are Re-DocRED `P131`(1),`P17`(1),`P27`(1),`P800`(2). At96 they are the same relations with counts2,3,1,2. The learned head removes all of those suppressions; its sole cap96 suppression is REDFM/it `follows`.

The complete per-relation A/B tables are in `selection-errors.json`, not only the following frequent wrong-output labels:

| Emitted relation | Cap64 B: rule → head | Cap96 B: rule → head |
|---|---:|---:|
|Re-DocRED P131|86 →82|101 →100|
|Re-DocRED P17|29 →31|29 →31|
|REDFM country|28 →28|34 →34|
|REDFM location|27 →27|34 →34|
|SREDFM located in the administrative territorial entity|25 →25|34 →34|
|SREDFM country|17 →17|31 →31|
|REDFM author|19 →19|21 →21|

### Distance, confidence, types and mapping

These feature slices may overlap when several mention slots support a single triple; therefore their sums need not equal the deduplicated A/B totals. Each entry remains rule A/B → head A/B.

| Recorded distance bucket / token distance | Cap64 | Cap96 |
|---|---|---|
|0 /0|0/0 →0/0|0/0 →0/0|
|1 /1|0/2 →0/2|0/3 →0/3|
|2 /2|0/5 →0/5|0/5 →0/5|
|3 /3|0/5 →0/6|0/5 →0/6|
|4 /4|0/12 →0/13|0/21 →0/21|
|5 /5–7|0/34 →0/33|0/58 →0/58|
|6 /8–15|1/59 →0/62|1/88 →1/90|
|7 /16–31|1/116 →0/115|1/147 →0/148|
|8 /32–63|1/111 →0/111|3/151 →0/152|
|9 /64–127|2/62 →0/64|2/77 →0/79|
|10 /128–255|1/33 →0/31|2/40 →0/39|
|11 /256–511|0/9 →0/10|0/12 →0/13|

No rated positive candidate occurs in buckets12/13 in these captures. Subject and object confidence are separately retained in the full artifact; the minimum-endpoint slice summarizes both:

| Minimum endpoint score | Cap64 | Cap96 |
|---|---|---|
|[.75,.9)|0/0 →0/0|1/3 →0/5|
|[.9,.99)|4/55 →0/58|7/74 →0/79|
|[.99,1]|1/385 →0/382|0/518 →1/515|

At96,515 of the head's592 wrong kept triples have a kept supporting slot with **both endpoint scores at least.99**. High mention confidence is not reliable evidence for the emitted relation. No lower-confidence rated gate candidates occur below.75.

The **model entity-type** slice is entirely `unknown/unknown`: rule/head A/B are5/438 →0/438 at64 and8/590 →1/592 at96. There is no observed model-type variation to assess; this is not a slice by unavailable gold-type annotations. All scored errors have both names exactly mapped to gold and a source-rated pair. The other mapping stratum remains unscored: the original rule emits2,918,577 /6,596,890 unscored positive slots at64/96. The cache cannot distinguish unmapped endpoints from mapped-but-unrated pairs within those aggregates, nor determine how many are actually wrong.

### Feature and training-source ablations

All changes below affect only the head inputs or fitting data. They do **not** disable upstream constraints or energy selection. Mixed reference F1 is.110288 / .137757 at64/96. Intervals are paired document-bootstrap differences against that frozen head, exploratory across ten comparisons.

| Dropped group / training data | Varying / total group inputs | F1@64 | F1@96 | ΔF1@96 [95% CI] |
|---|---:|---:|---:|---:|
|Candidate graph scores|27 /40|.109977|.137757|0 [-.000940,+.000903]|
|Constraints|0 /966|.110288|.137757|0 [0,0]|
|Distance / direction|2 /2|.109977|.137484|-.000273 [-.001350,+.000695]|
|Endpoint confidence|3 /3|.110104|.136687|-.001069 [-.002491,+.000278]|
|Entity types|0 /4|.110288|.137757|0 [0,0]|
|Local energies|942 /942|.110179|.137920|+.000163 [-.000307,+.000879]|
|Pointer scores|0 /8|.110288|.137757|0 [0,0]|
|Relation probabilities / uncertainty|944 /944|.109499|.135765|-.001991 [-.004201,-.000222]|
|Span / bank statistics|4 /4|.110215|.137735|-.000022 [-.000891,+.000830]|
|Re-DocRED-only training|All groups retained|.103093|.118625|**-.019132 [-.026006,-.012938]**|

The Re-DocRED-only cap64 difference is-.007195,95% CI[-.010859,-.004103]. At96 it yields364 /471 /4,938 TP/FP/FN, versus mixed436 /592 /4,866: it drops many correct outputs, not merely unwanted false positives. Mixed-source coverage matters. This comparison changes positive coverage and source-only normalization as well as negative diversity; it does not isolate a purely linguistic effect.

Constraints, pointer scores and model types are constant in the fitting data and their removal changes no decisions. Removing relation probabilities hurts at the primary cap96. More detailed energy information is not identified as the limiting input by these ablations.

### Is information missing?

The evidence points first to **target alignment and data coverage**, not to a demonstrated need for another neural capture:

1. **The fitting task is not predicate correctness.** Among gate-eligible selection wrong outputs, roughly four fifths are wrong labels on positive pairs. A perfect existence-label gate necessarily retains those. In the training cache,464 gate-eligible wrong-predicate slots are nevertheless positive existence targets. A further6,928 positive targets already have `NO_RELATION` upstream and cannot be rescued by a suppress-only head.
2. **Most raw negative rows are easy for the upstream decoder.** Of81,294 negative training rows,80,274 already produce `NO_RELATION`; only1,020 would reach a positive-output gate. These are raw row counts, not optimizer weight shares: document/class balancing changes their exposure mass.
3. **Negative support is highly concentrated.** Re-DocRED/en contributes81,049 negatives, WebRED/en219 and KLUE/ko26. Thus99.968% of negative rows are English; no other language has a negative target. The realized cache has no REDFM/ar or REDFM/zh training records, although both occur in selection784. Unknown pairs must not be filled in to repair this imbalance.
4. **Useful information already exists in the current probability vector.** Slot-level AUROC for selected-predicate correctness is:

| Existing scalar / frozen score | Selection64 | Selection96 | Reused native64 | Reused native96 |
|---|---:|---:|---:|---:|
|Frozen existence-head score|.509|.508|.584|.553|
|Probability of selected predicate|**.755**|**.763**|.681|.673|
|Negative relation entropy|.745|.754|.663|.656|
|Mention-score product|.424|.413|.510|.486|

The selected-predicate probability is a deterministic lookup in the **already captured** relation vector, not a missing model signal. Conditional examples at96 also retain discrimination: Re-DocRED/en head/selected-probability AUROC is.717/.718; REDFM/de.314/.699; SREDFM/fr.653/.820; SREDFM/nl.433/.783; SREDFM/vi.761/.955. Some other small strata have weak or undefined rankings, so these figures are descriptive rather than multilingual guarantees. The poor aggregate existence-score ranking is not evidence that every current feature is uninformative.

There are no exactly equal feature vectors with contradictory correctness labels and no mixed correct/wrong alias slots in the evaluated gate candidates. That rules out an observed exact-input contradiction here, but does not prove that the current inputs can perfectly generalize to unseen cases.

**No new GPU capture is recommended.** First use the existing cache for a CPU-only experiment that trains “accept this selected predicate” on known-rated label sets, emphasizes gate-eligible hard negatives, and explicitly exposes the selected-predicate probability already available by lookup. Do not change unknown pairs into negatives. A useful predeclared target for that next CPU experiment is at least+.005 absolute strict F1 at96 against the present mixed head, with paired95% CI lower bound above zero on selection784; native216 remains reused diagnostic evidence, not a fitting or retuning set. The current results do not identify a concrete unavailable signal whose capture is justified before trying those changes.

That recommendation was subsequently executed in the selected-predicate section below, using the explicitly approved comparison against the **fixed rule**. It failed that gate. The earlier recommendation is historical, not an outstanding request for another run.

All detailed slices, source/language-conditioned AUROCs, oracle counts, dropped-input indexes, fitted ablation weights and paired intervals are under `runs/exp/veto-head/information-study/`. Key files are `report.json`, `selection-errors.json`, `native-reused-errors.json`, `slice-summary.json`, and `training-gate-eligibility.json`. The original selection and referee reports remain unchanged.

The information study used **one CPU thread**, a100% CPU quota, the same memory guard, and `CUDA_VISIBLE_DEVICES` empty. It completed in753.28 process-wall seconds /757.17 guarded-command seconds; no new capture or GPU initialization occurred. Analysis executable SHA256: `8cd8732218deeddc5aa76de196b73a88f24aa10ade5189ddf2cc288207db110d`.

Executed command (the completed-report guard now prevents an accidental repeat):

```sh
systemd-run --user --scope -p MemoryHigh=74G -p MemoryMax=80G \
  -p MemorySwapMax=0 -p CPUQuota=100% timeout 3600 \
  env CUDA_VISIBLE_DEVICES= CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  runs/exp/veto-head/information-study/executables/veto_head-analysis \
  analyze --output runs/exp/veto-head
```


## Selected-predicate experiment: predeclared protocol

This is a separate CPU-only experiment using the same frozen mixed training cache, not another capture. Its target is whether the **frozen selected predicate matches a known gold label** on a rated mapped pair. The previous unknown/unrated mask remains zero-loss. Wrong selected predicates on known positive pairs are now negative targets. All already-decoded `NO_RELATION` rows receive zero suppress-only gate loss, concentrating the fit on reachable hard decisions.

Inputs retain the2,913 captured channels and append one deterministic lookup: the selected predicate's probability. There are2,914 inputs, still probabilities rather than an added set of relation logits. No encoder, proposal bank, graph constraint or energy-selected label changes. The new saved schema is `selected-predicate-probabilities-v1`; it cannot be attached with the existence-head option by mistake.

Capacity candidates are the same linear,32x1,64x1,32x2 and64x2 heads, each with seed20261017,2,000 AdamW updates,64 sampled slots/update, learning rate.001, weight decay.0001, mixed-source document sampling and observed-class balancing. Normalization uses only eligible training rows. The primary size choice is maximum strict F1 on selection784 **at96**, ties fewest parameters. The threshold is fixed at.5.

The predeclared adoption gate is **at least+.005 strict F1 against the fixed rule at96**, with a **strictly positive paired95% interval lower bound** on selection784. The selected architecture and gate result are frozen before one additional native216 replay, explicitly labelled **reused diagnostic evidence**, not a fresh referee or a fitting/threshold set. Its results cannot select another architecture. Production defaults remain unchanged regardless of the study outcome.

Explicit extraction/validation attachment is `--selected-predicate-head HEAD.json`; `--relation-existence-head` continues to mean the original existence target. The options are mutually exclusive, check the saved target, model, ontology and source policy, and disable temperatures fitted for the fixed rule. Artifacts are separate under `runs/exp/veto-head/selected-predicate/`.

The requested local checks passed with `RUST_TEST_THREADS=1`: seven `eval::veto_head::tests` and the shared capture regression. They include wrong-predicate negatives on positive pairs, unchanged unknown masks, zero-loss decoded-NR rows, selected-probability live/cache parity, both saved target schemas and invalid lookup/shape rejection. The Spark release build passed for all three explicit-option executables.

Frozen executable SHA256s under `selected-predicate/executables/`:

- `veto_head`: `00f4ae30fe688c6fae50dd73a075a5b5a1d2c8f196e8acf38538a1ec3e5e9844`.
- `extract`: `8766c760b13263bb17fa62c6f35d814c074eb2a74a9735ee1766cf2c261797d9`.
- `eval_modes`: `e5966d6e4df207c4df93cf6488f9529a240f85d9d47df1d84bdfd51e612e5a14`.

### Selected-predicate fitting population

The transformation leaves the cached feature bytes and original files intact. Of90,845 retained mapped rows, the fit uses **2,149 selected-correct positives and1,484 selected-incorrect hard negatives**. Another87,202 decoded-NR rows have zero gate loss, as do the10 previously unknown/ambiguous rows. There are150 non-English predicate-error negatives, versus26 non-English `NO_RELATION` negatives in the earlier existence fit; these additional negatives come from known-rated wrong predicates, not invented unlabelled pairs.

| Source | Correct predicate | Incorrect predicate | Decoded-NR zero loss | Unknown zero loss |
|---|---:|---:|---:|---:|
|Re-DocRED|1,401|1,210|86,953|10|
|SREDFM|422|106|0|0|
|REDFM|193|71|0|0|
|KLUE|86|24|19|0|
|WebRED|47|73|230|0|
|**Total**|**2,149**|**1,484**|**87,202**|**10**|

The actual per-source/language masks are retained in `selected-predicate/selection.json`. As before, many rows share a document and are not independent observations.

### Selected-predicate capacity result and predeclared gate

The cap96 selection criterion chose **32x2**,94,369 parameters and2,914 inputs. Every tested capacity is worse than the fixed rule at the primary operating point:

| Head | Parameters | Cap64 TP / FP / FN | F1@64 | Cap96 TP / FP / FN | F1@96 | ΔF1@96 against rule [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
|Linear|2,915|239 /152 /5,063|.083963|312 /215 /4,990|.107051|-.028687 [-.037249,-.020836]|
|32x1|93,313|233 /146 /5,069|.082028|319 /218 /4,983|.109265|-.026473 [-.033966,-.019430]|
|64x1|186,625|233 /135 /5,069|.082187|321 /219 /4,981|.109894|-.025844 [-.033302,-.019460]|
|**32x2**|**94,369**|**232 /149 /5,070**|**.081647**|**325 /230 /4,977**|**.110978**|**-.024760 [-.032292,-.017915]**|
|64x2|190,785|243 /170 /5,059|.085039|324 /265 /4,978|.109998|-.025740 [-.033205,-.018364]|

The declared requirement was at least+.005 against rule F1.135738 at96, with a positive paired lower bound. The observed best difference is **-.02475970**,95% CI **[-.03229176,-.01791540]**. **The adoption gate fails.**

The selected model's final sampled-minibatch BCE is.006397; this is not a full fitting or validation loss. Despite reducing rule false positives by360 at96, it also loses104 rule true positives. Relative to no veto it retains only325 of437 recoverable correct triples at96, and232 of335 at64. At the fixed.5 point the observed precision/recall tradeoff is too aggressive for strict end-to-end F1. Low fitting minibatch loss does not establish useful extraction quality.

The study completed in235.67 process-wall seconds /238.23 guarded-command seconds on one CPU thread. No post-result threshold sweep, loss change, extra architecture search or new capture was performed.

- Selected head: `runs/exp/veto-head/selected-predicate/h32-l2/head.json`.
- **Head SHA256:** `5e41a0beacfc77d590d2466a1ed984fba913ebd64c4b9f3e45ddf8ae4d22a002`.
- Frozen capacity-decision SHA256: `d95b780175c92b6f9f875d74afe7e6c340cf4d0ab4079125fa6a0e64fb9ff132`.

### One reused native216 diagnostic

Only after the capacity decision was frozen, the selected32x2 head was replayed once on the preserved native216 observations. This is **reused diagnostic evidence, not a fresh referee**. No architecture or threshold changed afterward.

| Cap | Fixed rule F1 | Selected-predicate TP / FP / FN | Selected-predicate F1 [95% CI] | Paired ΔF1 against rule [95% CI] |
|---|---:|---:|---:|---:|
|64|.095593|59 /40 /1,350|.078249 [.044842,.116688]|-.017343 [-.030539,-.005889]|
|96|.119062|80 /68 /1,329|.102762 [.066925,.144600]|-.016300 [-.029726,-.004886]|

The no-veto reference remains.097772 /.123353 at64/96. Selected-predicate-minus-no-veto is-.019523,95% CI[-.031523,-.008735], at64, and-.020592,[-.034210,-.008493], at96. The diagnostic is consistent with the selection failure: many wrong outputs are removed, but too many correct triples are suppressed.

This CPU-only diagnostic took21.02 guarded-command seconds. `native-reused-diagnostic.json` SHA256 is `21c11968cb022ef0f97cadcd0c3667bed57ab73a8b748613ee648983891cc550`; it records the frozen capacity-decision hash and original capture provenance. The original existence-head selection, original referee and all production bundles remain unchanged.

**Recommendation: do not adopt this selected-predicate head.** Both the predeclared primary gate and the reused diagnostic are negative. Keep production defaults unchanged. The explicit option and fully recorded failed experiment remain available for reproducibility; no new GPU capture is justified by this result. This conclusion rejects the tested fit and operating point, not all possible uses of the already captured information.

Executed CPU commands, each with `CUDA_VISIBLE_DEVICES` empty, one-thread runtime settings, the same memory guard and100% CPU quota:

```sh
systemd-run --user --scope -p MemoryHigh=74G -p MemoryMax=80G \
  -p MemorySwapMax=0 -p CPUQuota=100% timeout 3600 \
  env CUDA_VISIBLE_DEVICES= CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  runs/exp/veto-head/selected-predicate/executables/veto_head \
  predicate-study --output runs/exp/veto-head
systemd-run --user --scope -p MemoryHigh=74G -p MemoryMax=80G \
  -p MemorySwapMax=0 -p CPUQuota=100% timeout 1800 \
  env CUDA_VISIBLE_DEVICES= CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  runs/exp/veto-head/selected-predicate/executables/veto_head \
  predicate-diagnostic --output runs/exp/veto-head
```

Opt-in examples (not enabled in production):

```sh
target/release/extract --bundle BUNDLE --input document.txt \
  --selected-predicate-head runs/exp/veto-head/selected-predicate/h32-l2/head.json
target/release/eval_modes --bundle BUNDLE --output REPORT.json --cap 96 \
  --selected-predicate-head runs/exp/veto-head/selected-predicate/h32-l2/head.json
```


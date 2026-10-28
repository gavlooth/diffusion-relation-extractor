# Cached span-head capacity study

## What the experiment measures

This study compares six trainable span scorers: hidden width 128, 256, or 512, each with one or two hidden layers. All use dropout 0.1, width embeddings of size 16, and score chunks of 1,024 candidates. AdamW uses learning rate 0.0003 and weight decay 0.01. The common seed is 20261016. Each arm runs 2,500 optimizer steps with eight document exposures per step, in the unchanged cached sampler order. No backbone, boundary-head, relation-head, or denoiser forward is run during head training or head evaluation.

The source is the copied production step-2428 bundle at Spark `runs/exp/e2e-baseline-2428/bundle`. Its model SHA256 is `4f58f891f0c98e2a2941823e02e42bfd8f6c44a75c59eb3de453c04fa0f34f5a`. Production bundles are never written.

## Data and annotation semantics

The training cache requests 20,000 document exposures from the copied step-2428 loader continuation. Saved shard positions, pending documents, sampler RNG, source weights, and language balancing are preserved. The delivered-token ceiling is 8,192, matching the experimental continuation. Repeated physical documents share a cached encoding but remain repeated training exposures. `cache.json` reports the realized source/language strata, unique records, total tokens, ordered exposure indexes, and the first exposure crossing two million tokens. Every training record is checked for `split: train`. No test shard is opened.

The binary `sources.f32` contains little-endian FP32 `H_final` followed by start and end boundary logits for each unique document. The JSON index retains source text, raw token offsets, complete gold mention groups, canonical record hashes, byte offsets, source checkpoint hashes, and cohort identities. Text and offsets allow the shared scorer to reconstruct its token-edge whitespace/other-character flags, sentence-separator flag, and overlap-count feature without a second feature convention. The unchanged training-derived length prior is also retained. Boundary logits, not duplicated boundary probabilities, are scorer inputs.

All gold mentions from all training sources supply positive supervision. Covering token spans are retained even when a gold byte endpoint cannot be represented by the tokenizer; aliases are deduplicated by the shared target constructor. These raw-unrepresentable mentions are counted, not removed from the exact-recall denominator. Only Re-DocRED's exhaustive inventories supply non-gold candidate negatives. Unknown spans from partial sources have zero weight (they are absent from the supervised target list). Gold spans longer than the proposal width cap remain positive loss examples. The loss is the existing count-balanced document mean; documents, rather than the number of exhaustive candidates, determine document weight.

## Selection is separate from the referee

Model size is selected on **784 native-validation documents outside native-216**: the native-1000 extension defined by the evaluator. The cohort helper shares the evaluator's extension selector, uses seed 20261015, and checks exact cohort sizes and disjoint canonical record hashes. It does not use checked diagnostics or test data.

All six heads are evaluated on those 784 documents. The deterministic selection order is highest exact mention recall@64, then directly measured positive ordered entity-pair coverage, then fewest parameters, then lowest loss. `selection.json` freezes this decision before any native-216 head evaluation. Native-216 is evaluated only for the selected head and the existing non-learned ranking, once. `finish` refuses to repeat an existing completed referee run. Native-216 results do not determine capacity, learning rate, training duration, or thresholds.

Learned-head proposal evaluation calls the production scorer's cached-source `propose` method, with cap 64 and no confidence threshold. This is a top-64 diagnostic, not a fitted deployment threshold. The reference preserves the source bundle's independent-boundary ranking, training-derived length prior, and configured threshold, with cap 64. There are no relation forwards in either evaluation.

Exact recall counts unique raw gold mention spans. Pair coverage counts unique positive ordered gold entity pairs for which both endpoints have at least one exact mention alternative in the bank; it is not squared mention recall. A near miss is a missed exact gold mention that overlaps any retained proposal by at least one byte. The report includes final train loss, selection loss and their gap; the chosen head also has referee loss. Reference loss is not applicable because it is not a jointly trained scorer.

## Reproduction and resource accounting

Reserve the Spark's sole GPU with `E2ETrain` before running any of these commands. Sync and build with:

```sh
./scripts/remote.sh cargo build --release --features cuda --bin span_head_study
```

Run commands on the Spark, one at a time. Each invocation must use a fresh CubeCL environment and a timeout. For example:

```sh
systemd-run --user --scope -p MemoryHigh=74G -p MemoryMax=80G -p MemorySwapMax=0 \
  timeout 14400 env CUBECL_ENVIRONMENT=runs/exp/span-head-study/cubecl-cache-UNIQUE.json \
  target/release/span_head_study cache \
  --bundle runs/exp/e2e-baseline-2428/bundle --output runs/exp/span-head-study \
  --training-documents 20000

systemd-run --user --scope -p MemoryHigh=74G -p MemoryMax=80G -p MemorySwapMax=0 \
  timeout 7200 env CUBECL_ENVIRONMENT=runs/exp/span-head-study/cubecl-h128-l1-UNIQUE.json \
  target/release/span_head_study train --output runs/exp/span-head-study --hidden 128 --layers 1
```

Repeat the second command for every width/layer combination, with a distinct environment path. After all six reports exist:

```sh
systemd-run --user --scope -p MemoryHigh=74G -p MemoryMax=80G -p MemorySwapMax=0 \
  timeout 3600 env CUBECL_ENVIRONMENT=runs/exp/span-head-study/cubecl-finish-UNIQUE.json \
  target/release/span_head_study finish --output runs/exp/span-head-study
```

`cache.json` reports disk bytes, source and binary hashes, cache wall time, and memory. Each arm directory contains the saved head, training loss trace, parameter count, unique supervised positive/negative counts, supervised exposure counts, final train/selection losses, exact proposal counts, wall time, and memory. GPU hours mean reserved wall seconds divided by 3,600, not utilization-integrated time. Memory includes process RSS high-water and CUDA allocator live/reserved snapshots; it is not claimed to be sampled peak live activation memory. `selection.json` compares the six arms, and `referee.json` records the chosen head and reference on untouched native-216.

CPU regressions cover binary/metadata cache round trips, truncated binary reads, Re-DocRED-only negative masking for all five sources, exact mention alternatives, direct pair coverage, near-miss semantics, additive micro counts, cohort identity, and the shared disjoint selection-cohort ordering.

Executed CPU check: `cargo test --lib span_head_study -- --nocapture` passed all seven tests (zero failed). The reported dependency warnings concern existing attention spike/oracle helpers and the GDN2 reversal helper, not the study module.

Caching packs up to 8,192 source tokens per encoder call with the existing first-fit document placement and document-separated `BatchLayout`. It does not construct relation slots. Progress reports include the initial block's observed throughput and remaining-time estimate; the estimate excludes bundle/cohort setup but includes cold encoder/JIT work. A separate canonical-endpoint CPU regression also passed, distinguishing valid whitespace trimming from unavailable inside-token endpoints.

Fresh Spark CUDA build: `./scripts/remote.sh cargo build --release --features cuda --bin span_head_study` completed successfully (release build 27.41 seconds). No earlier scorer executable was reused.

The first guarded cache attempt stopped before encoding because the new cohort guard incorrectly assumed that native-216 contained 216 unique canonical records. Inspection of the preserved baseline report found 213 unique records: SREDFM/en IDs `58016323`, `1769247`, and `20769600` each occur twice. The fixed referee must retain all 216 rows and its original cohort hash. Selection records must be unique and disjoint from the referee's hash set; referee multiplicity is not a reason to alter that established cohort.

The corrected shared extension passed `cargo test --lib native_extension_is_hash_ordered_disjoint_and_input_order_independent -- --nocapture`, including inherited base duplicates, repeated extension candidates, insufficient unique candidates, and preserved base identity/order. The study executable was then rebuilt successfully on the Spark before caching was restarted with a fresh CubeCL environment. The unique extension follows the evaluator's `native-1000-v2` protocol.

## Completed cache

The cache completed on the Spark with **20,000 unique training documents, 20,000 ordered exposures, and 2,439,226 training tokens**. Exposure 16,349 crosses two million tokens. All five training sources occur. The 26 realized source/language strata are retained in `cache.json`; this is the copied source/language-balanced sampler continuation, not a uniform language sample.

| Source | Training documents |
|---|---:|
| KLUE | 4,942 |
| REDFM | 3,516 |
| Re-DocRED | 1,687 |
| SREDFM | 5,428 |
| WebRED | 4,427 |

The FP32 binary is 5,470,705,544 bytes (5.095 GiB), including 784 unique selection documents and the 216-row/213-unique referee. Cache wall time was 902.67 seconds (0.2507 process-wall GPU hours); the guarded remote command including wrapper overhead took 907.18 seconds. Process RSS high-water was 1.247 GiB; final CUDA allocator snapshots were 287.03 MiB live and 783.31 MiB reserved. These are measured snapshots, not a peak GPU-memory claim.

- Binary SHA256: `3291208200bbd1b15037416429fc42b41c7c3421158e07a131c9b8598f5e3163`.
- Copied resume SHA256: `bc12eb915286fe487572636ba0f55b98d73ae64375f5d8b752c1c8875642d69a`.
- Selection784 SHA256: `f7c8ee6a480df060e11034a135fce2773252365ccd009aa1c806d5db9fdad8b1`.
- Preserved native-216 SHA256: `ab2f3dff7d5194e6399e418325b40d92970731b04c20b94b1b52cd3abe7357fb`.

## Capacity results and choice

Each arm saw **158,891 unique positive covering-token spans and 11,728,120 non-gold canonical negative spans**, from the same 20,000 training documents. Those correspond to 159,084 unique raw gold mentions; token aliases account for the count difference. There are 4,319 raw mentions with unavailable canonical endpoints, and they were still retained as covering-token positive loss examples. Only the 1,687 exhaustive Re-DocRED training documents supplied negatives. Document/class balancing prevents the eleven million correlated candidates from overwhelming the positive or partial-source documents.

| Hidden × layers | Parameters | Selection exact recall@64 | Selection pair coverage | Near misses | Final train / selection loss | Selection − train | Arm wall s / GPU h | Training RSS high-water GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **128 × 1** | **200,577** | **0.225437** | **0.208946** | 2,810 | 0.009079 / 0.003951 | −0.005129 | 222.16 / 0.0617 | 0.613 |
| 128 × 2 | 217,089 | 0.189371 | 0.187169 | 2,489 | 0.009262 / 0.004056 | −0.005205 | 241.33 / 0.0670 | 0.623 |
| 256 × 1 | 400,641 | 0.177266 | 0.179517 | 2,405 | 0.010338 / 0.004433 | −0.005905 | 228.50 / 0.0635 | 0.622 |
| 256 × 2 | 466,433 | 0.165078 | 0.157347 | 2,262 | 0.011612 / 0.004993 | −0.006619 | 259.35 / 0.0720 | 0.610 |
| 512 × 1 | 800,769 | 0.154133 | 0.143614 | 2,226 | 0.015547 / 0.006428 | −0.009119 | 286.61 / 0.0796 | 0.619 |
| 512 × 2 | 1,063,425 | 0.131498 | 0.124191 | 2,196 | 0.014321 / 0.005994 | −0.008328 | 350.81 / 0.0974 | 0.640 |

The selection cohort has 12,061 unique gold mentions and 5,097 positive ordered entity pairs. The selected 128 × 1 head recovers 2,719 mentions and covers 1,065 pairs. Parameters per supervised positive span increase from 1.26 for 128 × 1 to 6.69 for 512 × 2; every arm has the same supervised example inventory. The large negative inventory does not make these independent examples: candidates share documents, tokens, and gold entities.

**Choose hidden 128, one hidden layer.** Validation stops improving immediately beyond the smallest tested head: either a second layer or a wider layer reduces exact recall and direct pair coverage under the common budget. The smaller head also has the lowest final train and selection loss. This is a capacity choice for this seed, frozen encoder, data order, and 2,500-step budget—not proof that larger heads can never work under a different training regime. No duration, loss weight, cap, threshold, or learning rate was retuned after looking at the results.

All selection-minus-training loss gaps are negative. This is not evidence of a positive overfitting gap or proof of calibration: train and selection contain different source mixes, with exhaustive negatives only from Re-DocRED and positive-only supervision on partial inventories. Bank recall and directly measured coverage, not the small BCE values alone, determine the choice.

Selected configuration:

```text
JointSpanScorerConfig {
    hidden: 128,
    hidden_layers: 1,
    dropout: 0.1,
    width_features: 16,
    chunk_size: 1024,
}
```

Saved head: Spark `runs/exp/span-head-study/h128-l1/head.bpk`, SHA256 `a83833130268fb639dfdbc76692241598fbb395eff7d4136316d9ab6959d2ba8`. The chosen configuration was sent to `E2ETrain` and the evaluator owner.

## Once-only native-216 referee

The size decision was frozen in `selection.json` before these results were computed. Only the chosen learned head and current non-learned reference were evaluated. The reference reproduces the existing baseline's 829/3,299 exact mentions and 289/1,340 covered pairs.

| Ranking | Exact recall@64 | Positive pair coverage | Overlapping near-miss mentions | Final loss |
|---|---:|---:|---:|---:|
| Selected 128 × 1 head | 873 / 3,299 = **0.264626** | 367 / 1,340 = **0.273881** | 823 | 0.004742 |
| Current non-learned reference | 829 / 3,299 = 0.251288 | 289 / 1,340 = 0.215672 | 1,118 | Not applicable |

The learned ranking gains 44 exact mentions (**+1.33 percentage points**) and 78 directly covered pairs (**+5.82 percentage points**). Its referee-minus-training loss gap is −0.004337. Both banks contain 13,824 retained spans (64 per document). Near-miss counts here use the independent any-positive-overlap definition; the reference's 1,118 must not be confused with the older end-to-end report's 1,029 *exclusive* boundary-error category, which removed other precedence categories first.

The improvement supports using the smallest tested learned head for the subsequent matched scorer experiment. It is not a deployment promotion: exact mention recall is still only 26.5%, there are no relation forwards in this study, and unknown spans/pairs do not establish deployment precision.

## Total resources and artifacts

The six complete arms took 1,588.76 process-wall seconds / 0.4413 GPU hours in total, including final train-loss and selection evaluation. Their largest recorded training RSS high-water was 0.640 GiB; the largest post-training CUDA reserved snapshot was 476,693,240 bytes. Chosen-head referee scoring took 20.69 seconds / 0.00575 GPU hours; the boundary-ranking reference took 0.81 seconds / 0.000224 GPU hours. The learned evaluation includes cold scorer compilation; these are not matched warmed latency measurements.

Successful cache, six arms, and referee scoring sum to approximately **2,512.92 seconds / 0.6980 process-wall GPU hours**. The three guarded remote command groups, including sync/wrapper overhead, took 907.18 + 1,615.42 + 26.49 = **2,549.09 seconds**. The failed pre-encoding cohort attempt added 11.87 seconds. Idle coordination, CPU compilation, and documentation time are not counted as GPU computation.

All experiment files remain under Spark `runs/exp/span-head-study/`: `cache.json`, `sources.f32`, six `h*-l*/head.bpk`, `training.jsonl` and `report.json` files, frozen `selection.json`, final `referee.json`, and generated `results.md`. Each run used its own CubeCL environment, the requested systemd memory guard, and a timeout. GPU processes ran sequentially on the Spark only. The GPU was released back to the main owner's sequencing after the referee completed.

## Fixed-policy comparison requested before matched training

The original referee deliberately used threshold-off for the learned top-64 head and preserved the old 0.05 threshold for the legacy reference. That preserves the existing reference but is not a threshold-controlled ranking comparison. Before matched-arm training, the user requested an additional cheap cached check: both rankings with threshold off, and both with the old threshold 0.05. These two policies are fixed diagnostics, not a threshold sweep or a second capacity selection.

The `policy-check` command loads the already-selected head and the same native-216 cached sources, runs the four conditions at cap 64, and writes a separate `policy-check.json`. It never rewrites `selection.json` or `referee.json`; their checksums are included in the new report. There is no training, fitting, encoder forward, or relation forward. The matched experiment uses threshold-off by user direction; 0.05 remains a diagnostic baseline setting.

```sh
systemd-run --user --scope -p MemoryHigh=74G -p MemoryMax=80G -p MemorySwapMax=0 \
  timeout 600 env CUBECL_ENVIRONMENT=runs/exp/span-head-study/cubecl-policy-check-UNIQUE.json \
  target/release/span_head_study policy-check --output runs/exp/span-head-study
```

The controlled check completed successfully on the Spark with a fresh CUDA build and environment, the same memory guard, and a 600-second timeout. It took **24.78 process-wall seconds / 0.006884 GPU hours** (28.46 seconds including the remote wrapper). No policy was fitted or chosen from these results.

| Fixed policy | Ranking | Exact recall@64 | Pair coverage | Near misses | Retained spans |
|---|---|---:|---:|---:|---:|
| Both threshold-off | Legacy | 829 / 3,299 = 0.251288 | 289 / 1,340 = 0.215672 | 1,118 | 13,824 |
| Both threshold-off | Learned 128 × 1 | **873 / 3,299 = 0.264626** | **367 / 1,340 = 0.273881** | **823** | 13,824 |
| Both threshold 0.05 | Legacy | 829 / 3,299 = 0.251288 | 289 / 1,340 = 0.215672 | 1,118 | 13,824 |
| Both threshold 0.05 | Learned 128 × 1 | **873 / 3,299 = 0.264626** | **367 / 1,340 = 0.273881** | **823** | 13,824 |

The reported metrics are unchanged by these two fixed thresholds for either ranking on this cohort. The **+1.33-point exact-recall and +5.82-point pair-coverage gains therefore persist in both same-policy comparisons**, including the threshold-off policy specified for matched training. This check does not establish that the thresholds are interchangeable on other documents or checkpoints.

Artifact: Spark `runs/exp/span-head-study/policy-check.json`. The original selection report checksum is `9149fdd70c75287d52bf8c2f872a5479e56bb796490fb9766dfe29dab25f808d`; the original referee report checksum is `8be0f58d2cd44d967b83fed39fb10370396ae4c70083321047ee80b92a9d7b71`. Neither original file was overwritten. The selected architecture and saved head remain unchanged. GPU ownership was returned to `E2ETrain` immediately after this screen.

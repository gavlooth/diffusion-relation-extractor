# Final native-test evaluation

> **Historical record (pre-EXP-004).** Everything from "Frozen protocol" onward documents the single test run of
> 18 October 2026 on `runs/prod/e2e-20261017b/best` (step 5250), made with the span proposer and its cap-96 bank.
> EXP-004 (user approved, 18 October 2026; `PLAN.md` §3) removed the span proposer, the 64/96 candidate cap, the
> mention-adjusted `NO_RELATION` veto and the masked-pointer mode, so that protocol's command and operating
> instructions (`--cap 96`, proposer, veto) do not apply to current code. Do not rerun or reinterpret it: it was
> a once-only evaluation, and its protocol, results, cohort and hashes are kept exactly as recorded.

## Historical A3 use of `eval_modes --split test`

Validation remains the default split. `--split test` evaluates the given native
`learned_output_heads_v3` bundle in proposed/source-boundary and provided-entities modes,
with the canonical-hash sample, metadata checks, overlength exclusion without replacement
and document bootstrap described in the historical protocol. The four output heads and
eight-live-call retained-answer/outcome-remasking policy are the default source architecture,
not optional attachments. Explicit final-test evaluation has no per-round validation curves or attribution
passes. There is no fitting, operating-point change, calibration fitting or model selection
on test. A final test of an EXP-004 checkpoint needs its own predeclared protocol and report;
the diagnostic-overlap disclosure below still applies.

Current native v6 A5 admission, call layouts and confidence semantics are specified in [`../references/joint_circuit.md`](../references/joint_circuit.md). Neither historical protocol authorizes a new test-set run or supplies verification evidence for that cutover.

## Frozen protocol (historical, pre-EXP-004)

The final checkpoint is `runs/prod/e2e-20261017b/best`, optimizer step **5250**. Its manifest is checked before model loading. The bundle is read-only.

The approved final scope is **cap96 only**, in **proposed** (headline) and **provided** (diagnostic control) modes. Cap64 and masked pointer were explicitly removed before evaluation. Use the exact bundle configuration, unchanged fixed mention veto, and no optional learned terminal heads. The bundle's trained joint span proposer remains part of the deployed model. No fitting, threshold changes, calibration fitting, or checkpoint selection occurs on test.

Before any metric is inspected, select the **40 lowest distinct canonical-record SHA256 documents per native test shard**, ordered by prepared shard path. Duplicate canonical records do not consume sample positions. Canonical bytes are `serde_json::to_vec(Record)`, matching the evaluator's record hashes. Check every native test row's split/source/language metadata. Tokenize selected rows, exclude rows above the bundle encoder limit, and do not replace exclusions.

Time proposed plus provided extraction on the first shard, including initial kernel work. Project total extraction time as that wall time multiplied by shard count. If it exceeds **7,200 seconds**, use the already predeclared **25 lowest hashes per shard** instead. The first shard's retained results are reused, never reevaluated; any discarded ranks26–40 do not enter the final metrics. This timing-only choice cannot inspect metrics. The evaluator prints timing before continuing; no quality metrics are printed during extraction.

Run exactly one `eval_modes --split test` invocation. Validation remains the CLI default; test rejects validation document-count options, optional terminal-head attachments, and attribution actions. Report strict source-rated triple micro F1 / TP / FP / FN, exact span recall and positive ordered-pair coverage, source/language slices, and a 95% percentile document-bootstrap interval (2,000 samples, seed20261018). Unknown pairs are not negatives, so precision is not annotation-complete deployment precision. Small slices are descriptive.

## Test-document diagnostic overlap

Native test shards were not opened by training or native-validation checkpoint selection. However, some native test documents supplied the **LLM-checked diagnostic sets**. Those filtered-silver diagnostics were scored as side reports and **never used for selection**, stopping, thresholds, hyperparameters, or fitting. Consequently, the full test population must not be described as wholly unseen in every diagnostic sense. See [relation data](../relations_data.md) and [end-to-end methodology](e2e.md).

## Execution and provenance

Output: `runs/exp/final-test/report.json`. This single report contains ordered cohort records and their hash, exact native shard hashes, binary SHA256, model SHA256, the original bundle manifest, and bundle SHA256 defined as the hash of the exact manifest bytes (whose entries identify constituent file hashes).

```sh
systemd-run --user --scope -p MemoryHigh=74G -p MemoryMax=80G -p MemorySwapMax=0 \
  env CARGO_BUILD_JOBS=12 CUBECL_ENVIRONMENT=runs/exp/final-test/cubecl-final-20261018.json \
  timeout 10800 target/release/eval_modes \
  --bundle runs/prod/e2e-20261017b/best --split test --cap 96 \
  --bootstrap 2000 --bootstrap-seed 20261018 --threads 4 \
  --output runs/exp/final-test/report.json
```

This protocol was recorded before evaluation. Results and exact provenance are transcribed below only after the one invocation completes; no experimental policy changes follow the result.

## Observed execution

The first shard was **REDFM/ar**, with 40 usable selected documents. Both modes took **252.758 seconds**; multiplying by 27 shards projected **6,824.463 seconds (113.74 minutes)**. This is below the predeclared two-hour cutoff, so the run retained **40 documents per shard**. No extraction metrics were printed or inspected for that decision.

Before extraction, the CPU fixture test `explicit_native_test_sample_is_canonical_hash_ranked_and_rejects_wrong_split` passed on the final selector (1 passed). It covers canonical ranking, duplicate removal, line-order invariance, isolation from train/validation/checked paths, wrong-split rejection, and overlength exclusions without replacements. The CUDA release `eval_modes` build succeeded. The read-only source manifest recorded optimizer step5250. The GPU was idle before the single evaluation process started.

## Final results

The single invocation completed successfully in **2861.886 seconds (47.70 minutes)**. The cohort contains **1,080 documents / 27 native test shards**, 229,612 tokens, and **zero overlength exclusions**. This equal-per-shard sample is not a population-weighted estimate over all native test rows. There is no public labelled KLUE test shard; Korean here is SREDFM.

All rates below are percentages.

| Mode, cap96 | Strict F1 | TP | FP | FN | Span recall | Pair coverage |
|---|---:|---:|---:|---:|---:|---:|
| proposed_entities | 22.41 | 1021 | 893 | 6177 | 25.63 | 28.82 |
| provided_entities | 47.63 | 3322 | 3430 | 3876 | 100.00 | 100.00 |

**Headline proposed F1: 22.41%, document-bootstrap 95% CI [19.23%, 25.56%]** (2,000 resamples, seed20261018). Provided F1 CI: [45.41%, 49.85%]. Proposed span recall is 4,018/15,675; pair coverage is 1,984/6,883. Provided entities have complete mention/pair banks by construction.

Proposed outputs contain 9,266,419 unscored positive slots out of 9,268,579 emitted positive slots; provided outputs contain 332,171/338,923. These unknown/unmapped pairs are **not counted as false positives** under native source-rated semantics. The reported F1 must not be interpreted as exhaustive real-world extraction quality.

### Per-source slices

| Slice | Mode | Documents | F1 | TP | FP | FN | Span recall | Pair coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| redfm | proposed | 280 | 16.74 | 74 | 90 | 646 | 30.56 | 22.81 |
| redfm | provided | 280 | 46.45 | 334 | 384 | 386 | 100.00 | 100.00 |
| redocred | proposed | 40 | 41.87 | 523 | 465 | 987 | 91.30 | 88.04 |
| redocred | provided | 40 | 42.34 | 547 | 527 | 963 | 100.00 | 100.00 |
| sredfm | proposed | 720 | 14.71 | 419 | 330 | 4530 | 18.36 | 15.22 |
| sredfm | provided | 720 | 49.14 | 2430 | 2511 | 2519 | 100.00 | 100.00 |
| webred | proposed | 40 | 31.25 | 5 | 8 | 14 | 76.09 | 73.68 |
| webred | provided | 40 | 57.89 | 11 | 8 | 8 | 100.00 | 100.00 |

### Per-language slices

| Slice | Mode | Documents | F1 | TP | FP | FN | Span recall | Pair coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ar | proposed | 80 | 13.02 | 28 | 37 | 337 | 20.13 | 17.81 |
| ar | provided | 80 | 43.56 | 159 | 206 | 206 | 100.00 | 100.00 |
| ca | proposed | 40 | 23.08 | 30 | 7 | 193 | 16.62 | 16.59 |
| ca | provided | 40 | 56.50 | 126 | 97 | 97 | 100.00 | 100.00 |
| de | proposed | 80 | 17.13 | 34 | 30 | 299 | 23.98 | 19.52 |
| de | provided | 80 | 45.95 | 153 | 180 | 180 | 100.00 | 100.00 |
| el | proposed | 40 | 11.86 | 21 | 7 | 305 | 13.46 | 8.59 |
| el | provided | 40 | 52.76 | 172 | 154 | 154 | 100.00 | 100.00 |
| en | proposed | 160 | 38.65 | 585 | 544 | 1313 | 64.29 | 75.57 |
| en | provided | 160 | 44.89 | 754 | 707 | 1144 | 100.00 | 100.00 |
| es | proposed | 80 | 13.46 | 29 | 31 | 342 | 24.17 | 16.22 |
| es | provided | 80 | 55.06 | 204 | 166 | 167 | 100.00 | 100.00 |
| fr | proposed | 80 | 19.91 | 43 | 51 | 295 | 28.99 | 28.11 |
| fr | provided | 80 | 45.56 | 154 | 184 | 184 | 100.00 | 100.00 |
| hi | proposed | 40 | 4.92 | 15 | 13 | 567 | 15.03 | 4.81 |
| hi | provided | 40 | 41.03 | 238 | 340 | 344 | 100.00 | 100.00 |
| it | proposed | 80 | 13.26 | 23 | 38 | 263 | 28.40 | 21.33 |
| it | provided | 80 | 41.26 | 118 | 168 | 168 | 100.00 | 100.00 |
| ja | proposed | 40 | 13.40 | 25 | 18 | 305 | 18.87 | 13.03 |
| ja | provided | 40 | 52.12 | 172 | 158 | 158 | 100.00 | 100.00 |
| ko | proposed | 40 | 6.93 | 8 | 9 | 206 | 12.15 | 7.94 |
| ko | provided | 40 | 45.75 | 97 | 113 | 117 | 100.00 | 100.00 |
| nl | proposed | 40 | 28.76 | 44 | 27 | 191 | 22.76 | 30.21 |
| nl | provided | 40 | 61.70 | 145 | 90 | 90 | 100.00 | 100.00 |
| pl | proposed | 40 | 21.28 | 30 | 12 | 210 | 18.57 | 17.50 |
| pl | provided | 40 | 62.08 | 149 | 91 | 91 | 100.00 | 100.00 |
| pt | proposed | 40 | 19.08 | 31 | 14 | 249 | 13.81 | 16.07 |
| pt | provided | 40 | 55.36 | 155 | 125 | 125 | 100.00 | 100.00 |
| ru | proposed | 40 | 14.11 | 17 | 14 | 193 | 13.09 | 14.76 |
| ru | provided | 40 | 43.33 | 91 | 119 | 119 | 100.00 | 100.00 |
| sv | proposed | 40 | 17.93 | 26 | 19 | 219 | 16.34 | 18.37 |
| sv | provided | 40 | 47.76 | 117 | 128 | 128 | 100.00 | 100.00 |
| vi | proposed | 40 | 6.90 | 8 | 3 | 213 | 7.53 | 4.98 |
| vi | provided | 40 | 65.61 | 145 | 76 | 76 | 100.00 | 100.00 |
| zh | proposed | 80 | 8.82 | 24 | 19 | 477 | 20.47 | 8.58 |
| zh | provided | 80 | 34.53 | 173 | 328 | 328 | 100.00 | 100.00 |

## Exact provenance

| Artifact | SHA256 |
|---|---|
| Evaluator executable | `f2e0890d7a4084e115cb6747568893902b808990ef6fee3527a74b5348ddff49` |
| Bundle (exact manifest bytes) | `4e0cd758e3eb47be39a2fc2c9fb9108f5930feb511a23bd6c0d4d0f0093fb293` |
| Model weights | `e56c82ee3877598879f24bc1902b09bc4ea4a34d34500498a15c498ebaa5b942` |
| Ordered usable cohort | `a5ccd3e0d11b156f7ba049f2ccfffffa7c566089e97a7ee9979f994a62385fc5` |
| Posterior policy | `fcb1bd164ff1cae0440f73a583608478034078d210182c5252b9718281a88349` |

The single JSON report retains the complete manifest, per-shard input hashes and selected hashes, ordered document inventory, per-document additive counts, all bootstrap intervals, and both source/language slice sets. It exists at the same relative path locally and on Spark. No model, threshold, sample, cap, or mode was changed after metrics were available, and no test extraction was repeated.

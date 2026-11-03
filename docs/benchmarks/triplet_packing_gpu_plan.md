# Historical triplet token/slot packing GPU measurement

**Completed experiment, not a current launch plan or GPU authorization.** This file retains measured evidence from the six-saved-update packing window at candidate `32e5c86e`. Its old v10 import, service-control, deadline and restart commands are superseded and removed. Current runtime text-conditioned relation architecture, supplied ontologies, native mappings and the sole semantic checkpoint converter are specified in [the production design](../triplet_diffusion_design.md#7-file-layout-tensor-migration-and-one-model-cutover) and [SPEC](../SPEC.md). This experiment used fixed neural relation labels, not the semantic model.

The requested six-update target was **missed: three finite optimizer updates were saved**, and the fixed minute-24 deadline interrupted update4. Historical v10 resumed and saved checkpoint9787 within the30-minute stop-to-active limit. Do not rerun or reuse this output. Full result analysis is in [the historical head-cost report](triplet_head_cost.md#combined-candidate-gpu-result-at-32e5c86e).

## Source and evidence

- Combined candidate: `32e5c86e`; coordinated signed-strength revision: `e20e603e`.
- Raw run root: `/home/christos/dre-scratch/triplet-runs/packing-20261030/`, including `results.md`, `workload-summary.json` and `train/phases.jsonl`.
- Earlier rate window: `train-rate-20261030`, source `bbf0e799`; original evidence `local://gpu-window-train-rate-20261030.md` and extracted `local://triplet-packing-analysis.json`.
- CPU preparation evidence: `local://triplet-packing-cpu-results.json` and `local://triplet-packing-plan-tests.json`.

These paths identify the completed historical artifacts, not fresh output locations. Local artifacts were recorded in the original measurement session; the tracked head-cost report preserves the extracted results.

## Historical workload identity

The experiment used row budgets `row_tokens=512`, `row_slots=2048`, physical padded budgets `max_padded_tokens=4096`, `max_padded_slots=8192`, loader/draw bound `batch_documents=128`, logical valid-token cap `batch_tokens=8192` and `accumulation=1`. There was no normal-path `max_documents_per_microbatch` cap. The CUDA allocation limit was80,000,000,000bytes with27,000,000,000bytes reserved headroom.

Recorded schedule settings were `steps:10000`, `warmup_steps:212`, base LR0.0002 and `train_indefinitely:true`; the observer bounded the measurement rather than replacing the inherited schedule with a four- or six-step schedule. The six-update target meant one priming plus five post-priming updates. No quality conclusion follows from this short throughput window.

The combined candidate also changed signed-strength weights (`6*softsign(z-1)+3`, SiLU networks with exactly zero initialized outputs) and removed the contextual-feedback switch. Its historical import transferred628tensors exactly, initialized38 and dropped91. Thus this was **not a matched packing-only comparison** with the earlier rate window, and those tensor counts are not the current semantic-model inventory.

## Prior measured rates

The earlier `bbf0e799` window saved four updates:

| Update | Kind | Actual docs | Valid tokens | Executed queries | Physical microbatches | Unsynchronized seconds/update | Process-lifetime committed/reserved high-water bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Priming | 15 | 8128 | 7168 | 2 | 209.429 | 15,871,384,576 / same |
| 2 | Post-priming | 29 | 8170 | 7424 | 4 | 143.778 | 15,871,384,576 / same |
| 3 | Post-priming | 29 | 8105 | 7424 | 4 | 252.494 | 15,871,384,576 / same |
| 4 | Post-priming | 188 | 8188 | 48128 | 24 | 600.552 | 15,871,384,576 / same |

`batch_documents:128` was a loader/draw bound, not a guarantee of128actual logical documents. The188-document update already filled the8192valid-token budget; it must not be relabeled a128-document update. Timing was host wall through optimizer/parameter synchronization and loader snapshot, excluding checkpoint/validation. The allocator maximum persisted across updates; it was not a reset per-step peak or physical-device residency measurement.

With `profile_phase_sync:false`, phase times were host wall/enqueue plus encountered readbacks, not isolated GPU kernel latency, and nested phase totals overlapped. The188-document update attributed105.013s to round1 and480.863s to rounds2–10. First-round matching totals across updates1–4 were38.795,10.458,89.752 and22.003s (58.6%,25.9%,74.1%,21.0% of round1). Individual event-message observations16.551,15.596,14.834,14.066,10.511 and5.627s occurred inside first-round matching with zero wrapped readbacks. Those observations are workload-specific, not portable kernel costs.

## Executed combined-candidate result

The exact named byte, categorical and shared-root CUDA admissions each passed. The stopped native bundle was checksum-valid at optimizer clock3. Every saved loss, gradient norm and learning rate was finite; there was no nonfinite retry or recorded OOM/refusal/recovery. Update4 ended at the runtime limit, not because of a numerical failure.

| Saved update | Actual docs / valid tokens | Physical microbatches | Seconds/update | Tokens/s |
|---|---|---:|---:|---:|
| 1, priming | 15 / 8128 | 4 | 317.971218 | 25.562 |
| 2 | 29 / 8170 | 4 | 133.044819 | 61.408 |
| 3 | 29 / 8105 | 4 | 237.166173 | 34.174 |

The4096padded-token budget split update1 into four B4/T768/Q512 microbatches instead of the earlier two B8 rectangles. Updates2–3 retained four B8/T512/Q256 microbatches and took7.46%/6.07% less wall time than the historical run. Signed-strength weights also changed and exact historical per-step batch hashes are unavailable: these observations do not establish causal packing speedup or stable throughput improvement.

The sampled process-lifetime committed/reserved high-water after saved updates was9,584,855,040bytes. Partial update4 later logged13,382,054,912bytes committed, so the saved-update value is not the whole-window peak. Static rectangle-scaling estimates in the original plan were not measured peaks or fit guarantees and are not current memory evidence.

Short-document update4 reached B4/T512/Q2048 with32logical documents per objective. Three complete objectives covered96documents/5233tokens in139.370,102.028 and110.914s; a fourth was interrupted. This is not a completed188-document update. Completed sibling regions attributed167.085s to backward,101.984s to advance and23.000s to matching. These unsynchronized host-wall/readback regions do not isolate device work. Fewer physical microbatches did not prove lower update time.

The24-minute work allowance included223.376s draining v10,100.577s of CUDA admissions,9.087s importing,688.182s at the three saved-update boundaries and380.068s in unsaved update4. Triplet processes stopped before minute24. Guarded restoration reused native checkpoint9786 with the installed previous pin9778; both v10 processes matched the refusal-fix executable. First new checkpoint9787 was observed1628.157s after the conservative pre-stop clock, inside1800s.

Source-rated quality was unmeasured. This historical result does not establish semantic-model throughput, memory, quality or saved-update acceptance, and does not authorize a new experiment or restore a removed model path.

## Exercised historical CPU preparation

The combined source passed83exact targeted Rust CPU tests, including19signed-strength tests and all three full CUDA-admission bodies on CPU CubeCL/LLVM Fusion. The assembled remote shell blocks passed `bash -n`; the observer and eight embedded Bun snippets parsed. Eight deterministic file-response fixtures covered stable checkpoint clocks, directory exchanges, exchange-time missing files and stable corruption. Five controlled cleanup-callback fixtures covered success, failures, refusal and termination.

These checks exercised the historical plan's code, not service/GPU execution or proof of a live restart. The independently observed CUDA passes, saved updates and checkpoint9787 restoration above are separate evidence. Retired scripts/importers and their fixture results are not supported current commands.

## Attribution boundary

The original workload records attributed circuit events to matching using enclosing `round.matching` time intervals, not round1 context alone. `byte_aliases` counted deduplicated coherent byte alternatives replicated across candidate groups, not globally unique byte points. Zero-group event calls could omit a circuit-workload row while matching still emitted its zero-group counter row. B/T/Q alone did not determine byte width, target groups, alternate aliases or pair density. Preserve these meanings when reanalyzing the archived phase/count records.

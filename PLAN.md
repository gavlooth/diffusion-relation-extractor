# GPU execution cutover plan

## Decision and current state

Replace the inefficient execution paths in the existing implementation. Keep one production implementation; superseded source belongs in Git history, not selectable modes, duplicated helpers or unused modules. This document replaces the obsolete chosen-tuple plan.

At saved745, training was stopped after validation744 took92.72minutes and F1 fell from22.34% at720 to11.72%. Exact requested-pair checks now replace eager whole-inventory comparisons. On the same native54cohort, read-only GPU evaluation reproduced720's exact61/198/226 counts in160.86seconds;732 scored15.78% in122.14seconds and745 scored11.67% in153.56seconds. These measurements include temporary diagnostic reductions. The quality decline was already substantial before the two GPU followups in80ed3d09. The user authorized joint resumption from745 after the clean repair check, preserving the current learning-rate schedule and optimizer state; scorer changes are deferred. Preserve best720, latest745 and saved732 without automatic rollback.

The executable specifications are `docs/triplet_diffusion_design.md` and `docs/SPEC.md`; update both with implementation changes. This plan authorizes no service restart by itself.

## 1. Architecture that must not change

- Encode the source once per physical microbatch; train encoder and head together using the existing schedule and optimizer state.
- Ten circuit refinement rounds, with signed evidence soft masking and circuit-derived marginal feedback. No intermediate MLP score or tuple-mixture dependency.
- Preserve positive-branch endpoint/byte evidence, exact raw-alias unions, UTF-8/source legality, supplied-span behavior, EMPTY semantics, document-root coupling and current evidence limits.
- Keep sixteen positive-conditioned proposals per slot per round, complete retained candidate history, and EMPTY. Compact invalid/duplicate storage; do not prune distinct candidates, reduce slots/rounds/draws, or change source support.
- Score complete tuples only at the end with the shared MLP, including current own-circuit log-probability. The log-probability feature stays read-only; the circuit still learns through its likelihood losses.
- Preserve correct>ownEMPTY and known-false<ownEMPTY supervision, unknown masking, alias normalization and per-logical-document weighting. No invented negatives or absolute score threshold.
- Keep the initial circuit assignment for all-round circuit/evidence/auxiliary losses and scheduled supervised relation conditioning. Keep separate final scorer matching. Training gold must not enter own-circuit recurrence or candidate history.
- Preserve one optimizer update per logical token batch, round-local backward and exact encoder/source-prior adjoint accumulation. No gradient truncation or detach added merely to reduce cost.
- Preserve deterministic source identities and keyed sampling. GPU sorting/packing must not make physical row order change logical candidate ownership or tie behavior.

## 2. Design alternatives and choice

| Design | Expected benefit | Cost and decision |
|---|---|---|
| Compact GPU records, share event/span work, replace repeated tensor-operation chains with batched custom operations and exact backward | Removes demonstrated wasted event evaluations and host submissions without weakening the model | Substantial but localized engineering; selected |
| Rewrite the backend or capture the entire training graph | Could remove broader scheduling overhead | Large integration surface; dynamic candidate/alias shapes and current memory behavior complicate capture; not justified before eliminating known waste |
| Reduce rounds, proposals, candidate coverage or supervision | Directly reduces arithmetic | Changes the requested model and may reduce recall; excluded |

The selected design replaces existing functions rather than wrapping them with an optional fast path. GPU numerical execution is the only implementation being developed. Small CUDA reference comparisons belong in tests, not a second production path. No CPU-first model implementation or CPU training test programme.

### Approved followup: repeated message inputs and direct leaf sampling

| Design | Expected benefit | Cost and decision |
|---|---|---|
| Share message-plus-emission preparation inside the indexed GPU kernel | Removes repeated reads and compensated additions across output-state lanes in a kernel measured at2.75seconds of an earlier30second capture | Local shared-memory/synchronization work; selected, preserving ordered output accumulation |
| Prepare scores more cheaply but retain full per-draw normalization buffers | Removes gathered-table and masking intermediates while preserving the existing reduction path | Smaller change and smaller memory gain; not selected |
| Normalize and sample full-support leaf scores directly on GPU | Removes per-draw score banks with67million/123million elements at captured token/relation geometry | More kernel and numerical-testing work; selected by the user with explicit permission for FP32-reduction rounding differences in boundary-sensitive draws |

Preserve compensated per-class score formulas, supplied-coordinate masks, all legal classes, strict inverse-CDF comparisons, fallback/residual behavior and keyed uniforms. The direct sampler need not reproduce the old autotuner's reduction ordering; probability-boundary draws can differ in their last-bit-sensitive decisions. No support pruning, reduced proposal count or alternative runtime path is allowed. Remove replaced materialization helpers and verify targeted CUDA cases plus the actual ten-round training/extraction path once after integration. Prior capture timings identify costs; they do not establish either followup's achieved speedup.

### Validation cost and quality repair

| Design | Expected benefit | Cost and decision |
|---|---|---|
| Tile all retained-inventory pairs on GPU | Removes CPU text-comparison work | Still computes quadratically many mostly unused neural pair scores; rejected as the complete fix |
| Prepare only the exact pairs required by selection trials, reuse values, and compute pair features on GPU | Avoids unused comparisons while retaining every candidate and every required entity/duplicate check | Moderate extraction-cache and GPU-feature work; selected |
| Truncate candidates, suppress entity checks or validate fewer documents | Reduces work directly | Changes coverage or semantics and conceals the defect; rejected |

Replace eager whole-inventory link/duplicate caches with exact request-driven caches. Reuse mention features and duplicate unary projections. Preserve Unicode text features and selected-induced entity components: unselected spans must not connect selected entities. A trial may request missing GPU values, but never recompute cached values or require a full source/denoiser pass.

Quality diagnosis compares fixed checkpoints on the same implementation and native54cohort. First compare best720 against its existing61/198/226 reference counts; then evaluate latest745, explicitly distinguishing it from the744weights that produced the earlier report. Capture already-materialized pool scores, own EMPTY scores and final choices to separate missing proposals, ranking failures and final projection losses. Do not tune validation thresholds or change the learning schedule on chronology alone. Run a formerly slow large document before a full cohort; do not repeat the unchanged92minute path. A faster validator does not by itself fix F1.

Completed attribution:720→745 lost41previously correct facts and gained8. Of the41losses,28correct tuples remained available but lost to another tuple in their slots,12were absent from the retained pool, and1was lost in final projection. No gold fact's first failure was the own-EMPTY threshold or unary legality. Valid draws fell from1,597,284 to1,042,143 out of2,498,560, primarily from subject start/end ordering;732 already had815,726subject-order rejections versus333,806at720. No endpoint-order implementation defect was established. Do not describe a lower learning rate or a new loss as a verified F1 repair; changing the training policy is a separate decision.

## 3. Complete work breakdown

### A. GPU record selection and exact event indexing

Primary files: `crates/dre-relations/src/gpu_pool.rs`, `gpu_sampling.rs`, `joint_circuit.rs`; `src/train/production_triplet.rs`.

1. Introduce a compact device record representation with owner IDs, stable logical candidate IDs, raw tuples, group offsets and alias offsets. Reuse it for retained candidates and selected likelihood event groups: this is actual shared use, not a general-purpose abstraction.
2. Compute validity, duplicate elimination and retained-negative membership on GPU. Prefix-scan/select the live records before expensive event work. Keep EMPTY and every distinct valid tuple; preserve stable mapping back to owner groups and public records.
3. Prefer device counts with dispatch limits; if the backend requires a host size for allocation, allow one aggregate count synchronization per inventory, never one per candidate/owner. Do not copy candidate values to CPU to select them.
4. Pack every selected event's complete alias group and weights. Retain exact event unions, not just one endpoint encoding. Handle no selected records without constructing an expensive zero-contribution graph.
5. Build immutable source/alias metadata once per physical microbatch; do not cache round-dependent probabilities across rounds.

Delete/replace: dense invalid-hole execution in final pool scoring; partial-negative likelihood evaluation before retained filtering; repeated copies of invariant alias tables. Dense output reconstruction, if a consumer needs it, happens only at that consumer boundary.

Acceptance: same candidate set and owner mapping; same retained-only negative loss and gradients, including empty inventories, duplicate aliases, impossible events and padding. Expensive event kernels receive live records only.

### B. One GPU scorer implementation for pool, matching and supervision

Primary files: `triplet_head.rs`, `gpu_scorer_replay.rs`, `gpu_pool.rs`, `src/train/production_triplet.rs`.

1. Replace the separate512-record supervised scorer implementation with the same compact scorer used by the final candidate pool. Preserve public complete-tuple feature semantics and logP values.
2. Construct the final record union needed by pool scoring and source-known supervision/matching. Deduplicate exact `(owner, raw tuple)` records, with inverse maps for each consumer. Gold-only rows must remain distinguishable and cannot enter inference proposals or recurrence.
3. Compute canonical source-span representations once for the union, across both roles and all tiles. Raw-byte geometry remains per tuple; shared token covers must not collapse distinct byte spans.
4. Share exact current own-circuit event indexing/logP computation across identical final records. Cache source-invariant data across calls; cache probabilities only within the same round and evidence state.
5. Match using detached views of the shared score values, then gather assigned differentiable scores for the loss. Never substitute a detached matching cache for the training graph. If matching's all-owner gold set makes an attached graph too large, reuse immutable feature/event preparation and use exact GPU recomputation for assigned records rather than retain that graph.
6. Keep tiled exact backward with one source-span gradient reduction. Factor owner/document/relation affine terms outside candidate loops where algebra permits.

Delete/replace: separate supervised512-row neural scorer, tile-local-only source dedup, repeated matching/supervision event assembly, and scorer implementations used only by removed callers. Do not add a scorer mode flag.

Acceptance: pool and supervised consumers produce equal scores for equal records; final ordering against EMPTY and logP sensitivity preserved; exact source/head/parameter gradients within established FP32 tolerances; source-known masking unchanged.

### C. Circuit event likelihood and backward execution

Primary files: `joint_circuit.rs`, `circuit_message.rs`, `circuit_leaf_domain.rs`, `gpu_sampling.rs`, byte-factor operations and `production_triplet.rs`.

1. Feed compact event groups from A into the existing indexed event evaluators. Share prepared circuit banks and owner-grouped transitions; avoid per-event K-by-K copies.
2. Batch byte-point addressing, legality, normalization and alias reductions across selected events. Replace repeated small tensor chains with custom GPU operations where they create repeated graph nodes or launches. Preserve supplied-span and wide-offset behavior.
3. Reuse prepared messages/normalizers within a round and retain only necessary backward state. Use exact recomputation where storing intermediates would exceed the existing memory allowance.
4. Implement grouped adjoints that reduce repeated owner/source contributions on GPU. No per-candidate Rust dispatch or per-candidate host gradient accumulation.
5. Cover full document likelihood, selected negative complements, coverage/evidence losses and shared-root event terms. Do not optimize one event caller while leaving another on the superseded implementation.
6. Keep round-local backward, accumulating source/prior adjoints before the single encoder/prior backward. Fuse repeated event derivative operations rather than rewrite the whole autodiff engine speculatively.

Delete/replace: superseded small-operation forward/backward chains, repeated invariant preparations and obsolete event helper callers. Preserve the mathematically required computations and existing finite/error checks.

Acceptance: GPU forward/all participating gradients for branch/alias/root cases; no expanded per-candidate transition gradient banks; measured operation counts show grouped submission rather than candidate-count Rust dispatch. Attribute total backward time separately from host traversal and kernel time when a short trace is needed.

### D. Encoder layout reuse and operator submissions

Primary files: `dre-core` layout code; `dre-wavelet/src/lib.rs` and `smoothing.rs`; `dre-kron-hola/src/layer.rs`; `dre-lngram/src/lib.rs`.

1. Build wavelet tap and inverse-index tables once per packed layout and share them among relevant layers. Eliminate repeated host construction and upload for identical layout/level combinations.
2. Build Kron reversal indices once per layout and reuse them. Keep the existing GPU scans and gradients.
3. Batch Lngram address/counterfactual lookup work across configured orders/lags where independent. Preserve hashed addresses, surrogate gradients and sampling semantics; do not change the routing estimator.
4. Keep source/layout lifetime local to the physical microbatch, avoiding a global cache that retains old GPU buffers. Truly shape-dependent tables may be reused only with exact layout identity.
5. Leave dependent encoder layers sequential; layer ordering is not removable CPU work. Existing GPU attention/Kron/wavelet numeric kernels stay unless a measured dispatch problem requires their replacement.

Delete/replace: per-layer duplicate layout-index builders/uploads and superseded per-order address operation chains. No CPU numerical fallback.

Acceptance: packed-document isolation, uneven lengths and index boundaries; same forward/adjoints; index tables built/uploaded once per required layout form. Reuse must not extend consumed autodiff graphs across rounds or updates.

### E. Training orchestration, clipping and optimizer

Primary files: `production_gradient.rs`, `production_recovery.rs`, `production_loop.rs`; relevant Burn autodiff/fusion integration.

1. Count and consolidate repeated parameter/gradient traversal introduced by the changed paths. Accumulate grouped gradients without unnecessary copies or scalar synchronizations.
2. Retain existing GPU AdamW arithmetic, stable norm/clipping behavior, scalar finite checks and allocation recovery. Do not port filesystem or discrete scheduling work to CUDA.
3. Remove obsolete gradient splitting or traversal only if all current callers prove it unnecessary. Do not alter optimizer clocks, accumulation order contracts or failure handling for convenience.
4. Keep backward scheduling on the host where required by Burn, but reduce the graph submitted to it via B/C/D. A wholesale framework rewrite is not part of this cutover.

Intentionally unchanged: loader/tokenizer, deterministic packing, checkpoint serialization and CPU assignment search. The measured704 objectives account for719.086 of720.525seconds; these outer paths are not the leading throughput problem. Any changes here must address concrete repeated work, not just the presence of Rust loops.

### F. Extraction and final selection

Primary files: `src/extract.rs`, `src/extract/selection.rs`, `src/extract/rounds.rs`, final probability/public evidence code.

1. Consume the same compact final inventory and scorer as training. Keep final score, circuit probability and source-grounded public evidence distinct.
2. Batch final selected-record probability evaluation and learned duplicate/link checks. Avoid recomputing identical neural checks inside CPU assignment search; precompute reusable device results and transfer once per necessary inventory.
3. Keep ontology validation and discrete compatible-assignment search on CPU. Preserve search-limit reporting and candidate alternatives; no greedy replacement disguised as optimization.
4. Preserve required diagnostic outputs but consolidate small readbacks where possible. Do not remove finite/error checks to improve timing.

Delete/replace: duplicate final neural scoring/event helpers, per-trial repeated learned checks when reusable, and obsolete dense-inventory adapters. Training and extraction must use the same one scorer/event implementation.

## 4. Integration order and ownership

One integration owner controls GPU runs, checkpoints and builds. Implementation slices may proceed concurrently after interfaces are agreed:

- A owns compact records/group offsets and exact mapping contracts; B and C consume these interfaces.
- B owns scorer consolidation and final training matching/loss integration.
- C owns event likelihood and grouped backward operations.
- D owns encoder layout/operator work and is independent of A/B/C.
- Integration owner handles E/F consumer closure, checkpoint compatibility and documentation, coordinating any actual shared edits.

Workers do not independently build, run training or change services. No intermediate implementation is deployed as the new trainer. Integrate the complete source cutover, then run the focused CUDA checks and production acceptance once; rerun only checks affected by a discovered defect.

## 5. Old-code removal and checkpoint policy

For each replacement above, list all callers before editing, migrate them in the same change, and delete the old implementation, unused exports, configuration selectors, obsolete tests and stale documentation. No `legacy`, `fast_path`, compatibility mode or duplicated runtime algorithm. Independent mathematical test oracles may remain; copies of the superseded production implementation may not.

The expected cutover changes execution, not learned parameter shapes. Load saved704 with the same parameter IDs, weights, Adam moments/clocks, RNG, loader position, learning-rate schedule, encoder training state and logical batch settings. Do not reset F1 history for a purely equivalent execution change. If a genuinely necessary schema change appears, require an explicit exact transfer inventory before implementation; no permissive loader or random initialization of missing tensors.

Keep current704 and its matching executable outside the new artifact directory as preserved evidence. Do not automatically revert code or checkpoints on a speed/correctness miss: stop the run, retain new source and saved progress, diagnose and fix. Restoring an older saved bundle/executable or commit requires an explicit user request; never enable a dormant branch in the new binary. Historical conversion utilities needed for a supported import remain standalone; superseded runtime paths do not survive inside them.

## 6. Verification and performance acceptance

### Focused CUDA correctness

- Use small independent CUDA comparisons for compact-vs-mathematical event values and gradients: empty groups, aliases, invalid/duplicate records, signed evidence, EMPTY, K64 root coupling and supplied spans.
- Check scorer invariance of intermediate recurrence, final logP/EMPTY ordering, unknown-label exclusion and exact preservation of candidate support.
- Verify the actual ten-round production objective/backward and extraction entrypoint, not a rewritten test-only rollout. Include encoder and head gradient participation.
- Check exact checkpoint/resume identities and one real saved optimizer update. No CPU model runs, broad CPU suite, whole historical gate programme or repeated full validation.

### Production-size throughput

Use the real production shape: H512, SP2 width1024, K64, Z16,942 labels, ten rounds,16 proposals/round, existing token/slot packing and approximately8192tokens/logical update. Do not substitute tiny shapes or fewer candidates for admission. Preserve all documents and existing memory limits; no OOM-driven skipping.

The historical reference is approximately90seconds/update. After observing116.675seconds for update720, the user accepted that this is close and requested further optimization only where expected return justifies the work, not a rewrite to satisfy an arbitrary target. Record startup/JIT and physical microbatch count separately. The prior three-update timing experiment remains incomplete; do not describe it as passing the original90second requirement. Do not repeat it merely to enforce that superseded requirement.

Report per-update tokens, physical microbatches, peak memory where measured, phase times, readback counts/time, model/Adam advancement and numeric/recovery failures. Existing wall phases are asynchronous; do not present them as exclusive kernel timings. Use the existing measured kernel costs to assess localized improvements before requesting another profile. Preserve model behavior and candidate support.

Resume joint training with the verified implementation and latest saved checkpoint. Performance misses do not authorize rollback. Do not apply an update-duration or whole-experiment deadline to scheduled validation: update timing excludes validation and checkpoint saving. Numerical failures still require diagnosis; speed is not a reason to suppress them.

False-positive performance is separate from execution equivalence: no quality gain follows merely from faster kernels. Preserve the final scorer and supervision fixes, and keep routine validation at its existing cadence rather than launch an additional full cohort replay.

## 7. Completion checklist

- A–F implemented or explicitly retained as specified; every production caller uses the replacement path.
- Superseded implementations/configuration/tests/docs removed; current plan and specifications agree.
- Focused CUDA numerical/gradient checks and actual training/extraction smoke pass.
- Preserved native checkpoint continues with model and optimizer advancement, no document skipping, no numerical failures and no unintended reset.
- Production-size timings are reported honestly; further speed work is chosen by expected benefit and cost rather than the superseded90second admission requirement.
- Exact source/build/checkpoint identities and measurements recorded locally; temporary comparison/deployment scaffolds removed.
- Source changes committed separately with descriptive messages; local session reports stay ignored. No push or history rewriting is implied.

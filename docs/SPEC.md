# Current production specification

The one current extraction model is whole-triplet diffusion with the retained source encoder. The architecture and all acceptance gates are specified in [triplet_diffusion_design.md](triplet_diffusion_design.md). Historical source/measurements named there are provenance, not executable model options.

## Implementation map

- `src/model.rs`: source encoder, all-source prior/span encoder, TripletDenoiser and terminal SameEntity/Duplicate modules.
- `crates/dre-relations/src/triplet.rs`: raw tuple identity, matching, source-known supervision and logical random identities.
- `crates/dre-relations/src/span_prior.rs`: retained H2 source transform and full-source token priors, with no decoder/admission policy; reused span representations for tuple input.
- `crates/dre-relations/src/triplet_head.rs`, `gpu_pool.rs`, `gpu_byte_evidence.rs`, `gpu_scorer_replay.rs`: GPU retained complete-tuple pools, final-only shared-MLP scoring, read-only final own-circuit logP feature, signed field-evidence recurrence and exact tiled GPU scorer replay/VJP.
- `crates/dre-relations/src/joint_circuit.rs`, `circuit_leaf_domain.rs`: the single weighted five-field Codpula, legal-domain leaf contractions/adjoints, shared document Z16, exact event partitions/batched draws and exact supplied-span union observations.
- `src/train/production_triplet.rs`: circuit-only first assignment fixed for all-round circuit/evidence/auxiliary supervision; separate final scorer assignment and own-EMPTY-relative scorer loss; source-known alias unions, partial-negative complements and round-local backward.
- `src/extract.rs` and `src/extract/terminal.rs`: encode once, ten tuple rounds, final grounded triplets deriving entities, aliases and deduplication.
- `src/train/triplet_import.rs`, `gpu_pool_conversion.rs`, `checkpoint_bundle.rs`, `production_checkpoint.rs`: explicit historical tensor transfer, GPU-pool v3 to final-only scorer migration with obsolete parameter/Adam removal and contextual-gate slicing, and strict native save/resume.

Native identity, objective, schema, tensor shapes and random identity are checked at load. Historical bundles are import-only. There is no dormant old extraction switch.

Remasking, top-eight feedback, epsilon-floor evidence, SLERP, exhaustive raw-tuple search and MLP-weighted tuple recurrence are removed, not optional policies. The self-only graph does not communicate between slots; document-root circuit coupling does. Each round samples sixteen complete positive-conditioned proposals through a shared document-root draw and retains distinct valid tuples on GPU (EMPTY once, at most161 per owner). Only round ten evaluates retained-history raw-event logP and scores the complete pool. No per-round candidate/marginal/feedback download, per-round argmax, proposal pruning or independent-field synthetic tuple is used.

The final tuple MLP receives the current own-circuit complete raw-event log probability summed across equivalent encodings, local states and roots, not a proposal-path probability. The explicit migration removes `tuple_output` and `chosen_gate` model/Adam entries and slices `feedback_context_output` to nine columns/biases/moments under the same ParamIDs/clocks. Trained `[5H+9,H]` tuple-input values, all retained tensor values, optimizer clocks, RNG/loader/schedule and freeze setting survive. Native loading rejects old policy/shape identities; no CPU model initialization or implicit tensor repair occurs.

The logP feature remains read-only: detach the probability-evaluation branch before the GPU raw-event evaluator, not merely its output afterward. No gradient or duplicate raw-message tape flows through that feature branch. The MLP's feature projection remains learnable, all-round likelihood still trains the circuit/encoder, and final MLP source-feature gradients remain attached.

GPU validity selection packs live candidate records before scoring. Pool, final matching and supervision share an owner/raw-tuple inventory and one scorer, with gold-only records excluded from inference support. Global canonical source-span grouping shares neural span computation across roles and score tiles; each record keeps its own raw-byte geometry. Aggregate counts may size GPU allocations, but candidate values do not move to CPU for packing. Assignment uses detached score views; supervised gathers retain gradients. Exact tiled replay reduces source-span adjoints on GPU; logP stays read-only.

Retained partial-negative event groups are selected before likelihood evaluation. Batched indexed leaves, owner-transition contractions, byte factors and alias reductions preserve complete event unions and shared-root gradients without per-event transition copies. The separate supervised512-record scorer and dense masked-hole likelihood execution are removed.

Byte probabilities select live points before sorting and normalize each unique `(owner, field, token)` once for the complete inventory. End-alias contractions are reused across coherent start/end pairs without changing arbitrary supplied membership. Initial matching and final scoring share the complete-raw-event evaluator and annotation inventory; initial matching requests only root ratios without neural scoring. Final matching reuses those ratios with exact alias log-sum-exp, preserving distinct token-only pointer terms. Known event metadata suppresses impossible branch graphs without changing partial-event support. Indexed normalizer gradients reuse transition adjoints when available.

Mask-strength and feedback-context metadata use the mean of the existing nine circuit field-marginal maxima as certainty, not MLP confidence or joint-event probability. Signed evidence strengths and contextual field gates remain trainable. Recurrence uses circuit-derived detached probabilities/byte evidence and hidden state only; no prior MLP score or tuple mixture enters hidden state. Scheduled gold-relation conditioning stays in the supervised fork; proposals, recurrence, final logP and scorer matching use the own circuit. Circuit assignment remains fixed, avoiding conflicts between old conditioned owners and final scorer rematching. Final scorer loss averages gold/known-false groups against each owner's EMPTY once per logical document, without the all-round1/10 coefficient; intermediate scorer-loss metrics are zero and unknown annotations remain masked.

Leaf normalizers, marginals and adjoints iterate immutable schema/document hard domains while keeping global IDs, dense public shapes and exact support. Within each round, own and supervised forks share endpoint computations; their relation weights and partitions remain separate, including zero-exposure replacement behavior. Read-only decisions view already-prepared tensors. Hard-domain caches contain only integer layouts; prepared autodiff graphs remain round-local.

Leaf categorical sampling evaluates indexed class scores on GPU without per-draw full-class score/probability banks. Full support, signed evidence, supplied-coordinate masks, keyed uniforms and inverse-CDF fallback rules remain unchanged. The user-approved direct normalization can change FP32 summation rounding relative to the previous autotuned reduction; draws at cumulative-probability boundaries and subsequent training trajectories need not be bit-identical. This is not a temperature, support or proposal-count change. State/root/span categorical consumers retain the shared generic operation where their inputs are already materialized.

Pointer token scores, pointer-conditioned source embeddings, marginal-feedback
source expectations and public-evidence token scores use document-grouped GPU
products. Immutable integer maps pack token-length buckets for native batched
GEMM and restore the original dense query/token axes before their existing masks.
No query, source token, NONE value or proposal is removed. Exact input adjoints
use the same document groups; the shared row-level NONE adjoint is one whole-row
native reduction, preserving FP32/BF16 accumulation without rounded per-document
partials. The source/query maps contain no round-dependent values or AD graphs.
Packing and scattering honor allocation strides, including padded row pitches.

## Retained source encoder

Tokenizer, embedding, backbone schedule, early/final document-local reads and parameter tensors are retained. Every local source-attention path, including hybrid relay-local attention and the H2 span prior, uses `dre_attention::LOCAL_ATTENTION_RADIUS=24`, not a configurable radius: each source query sees at most49 own-document source keys, plus all16 own-document relays at hybrid stages in one softmax. Exact per-query distance and document masks apply in forward and Q/K/V backward, including tile32 halos; physical padding has zero outputs/gradients even when its stored values are nonfinite.

Source/relay projections, eight heads of width64, rotary4096 and mixed-precision boundaries are unchanged. Radius24 deliberately changes pretrained encoder/prior outputs relative to radius128; fixed-source head arithmetic checks do not establish full-model output parity. Legacy radius128 checkpoints must undergo explicit native metadata conversion into preserved copies, with weights, optimizer, RNG, loader and schedule state unchanged. Combined decoder-plus-radius rescoring must be identified as such. No quality, latency or memory gain is asserted without new measurements.

Component descriptions remain in `references/{tokenizer,ohc,local_attention,relay_attention,lngram,kron_hola,wavelet}.md`; historical radius128 measurements are provenance, not current runtime alternatives.

Packed-layout tables are immutable shared device data: wavelet taps/inverse maps and Kron reversals are reused across layers. Lngram address generation and counterfactual value/gradient operations are batched on GPU. Parameter shapes, estimator semantics and source isolation are unchanged; caches never retain consumed autodiff graphs.

Integer ranges are created directly on GPU through Fusion/native CubeCL operations, with exact integer arithmetic and runtime start/step arguments. Range creation no longer uses fill/scan/affine operations or host value arrays.

Compact selections, inverse permutations and first representatives use parallel GPU writes to caller-proven unique destinations. Masked entries are skipped before reading their addresses; no invalid-row sink is processed. Restoring live byte values uses the same unique-destination rule, with an exact gather for its gradient. These operations replace rank-one scatter loops that serialized all updates in one GPU worker.

Integer metadata prefixes use hierarchical parallel block scans and GPU block-total recursion, including partial and strided inputs. Floating-point source prefixes retain left-to-right FP32 addition. No scan performs a host tensor calculation or an allocation-count readback.

When local-normalizer backward needs both input and table gradients, one fused GPU producer computes the input gradient and caches upstream-weighted adjoint terms in a temporary tile of at most64MiB. The table gradient adds those exact terms in original owner order, without repeating owner, support-statistic or upstream lookups. Tiles accumulate sequentially, without floating atomics or sums of partial sums. Absence produces a literal zero before upstream multiplication; supported zero coefficients still multiply NaN or infinite upstreams.

CUDA executes generic elementwise operations and matrix multiplication through native GPU kernels instead of compiling graph-specific programs and tuning compound matrix kernels. Native matrix autotuning retains its existing shape/layout/dtype keys, supported candidates and precision. Reduction, broadcast-reduction, NHWC relayout and custom circuit fusion remain enabled; Vulkan keeps its existing fusion choices. This changes execution, not model arithmetic or gradients, and may increase launches and intermediate memory traffic.

CubeCL kernel and tuning caches are Turso databases. Inspect mutable caches only through the native environment API: an external SQLite connection can truncate the WAL without updating Turso's separate shared-memory state. A read-only cache after a WAL error cannot save new tuning results; preserve the database and all sidecars before repair, and verify persistence across processes without changing model checkpoints.

## Public behavior

Source bytes and IDs are immutable. Every emitted endpoint/evidence interval slices the original UTF-8 document. EMPTY means NO_RELATION with all endpoints marginalized. Supplied spans are hard observations inside the same normalized circuit. Unknown annotations do not become negative labels. Capacity follows source length, never gold or an entity count.

Only final triplet endpoints produce entities; isolated entities are not emitted. Alias grouping cannot change a relation's selected grounding. Raw event probability is a model score, not calibrated correctness. Mandatory ontology repair is reported.

Final entity-link and duplicate checks evaluate only pairs requested by actual selection trials, retaining all candidate alternatives. Mention vectors and Unicode lexical metadata are prepared once; requested text-pair features and learned pair scores execute on GPU. Pair results and touched-fact duplicate projections are reused. Alias connectivity is recomputed on the selected induced graph, so an unselected mention cannot create a connection. Do not expand the retained inventory into all possible mention pairs before selecting outputs.

Optional extraction diagnostics include retained raw tuples, unary legality, shared scores, own EMPTY scores and final pool indices. These are existing host-side values, not another inference pass. Quality attribution must compare fixed checkpoints on the same cohort and distinguish proposal coverage from ranking and projection; faster validation and passing numerical tests alone do not establish F1 preservation.

## Verification and measurements

The GPU execution cutover uses a serialized CUDA build, focused value/gradient checks for changed operations, and the actual ten-round training/extraction path. Joint training preserves inherited batch/model settings with `freeze_encoder=false`. Record production timings and startup/JIT separately; the historical90second rate is a reference, not an automatic stop requirement. Choose further optimization by measured cost and expected return. Performance misses never restore older code or checkpoints, and update-timing deadlines must not interrupt scheduled validation. No CPU model run or full historical suite is required. Quality-regression diagnosis uses fixed-checkpoint native54 comparisons only after a formerly slow document verifies that the expensive validation path is repaired; do not repeat the unchanged hour-long path. Earlier benchmark files describe historical weights/policies, not current measurements.

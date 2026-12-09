# Soft-masked diffusion specification

> **Status (2026-11-15).** The owner said “ok implement the diffusion”, authorizing implementation of the [true soft diffusion design](true_soft_diffusion_design.md), not deployment or long training. No runtime verification or quality improvement is implied. H016's `KILLED` result and frozen evidence remain unchanged; the binding [soft-diffusion contract](references/soft_diffusion.md), its sources and D1–D10 take precedence.

The model predicts five annotation variables per slot over immutable source text: relation, subject start/end and object start/end. Token/byte components are representations of those endpoints, not nine independent circuit variables. EMPTY is an ordinary relation value with endpoints marginalized. Positive NONE support and inactive EMPTY mass are distinct.

## Implementation map

- `src/model.rs`: retained shared source/definition encoder, RMS0.02 definition pooling followed by learned bias-free H→H projection, H2 source priors, denoiser and SameEntity/Duplicate modules.
- `src/ontology.rs`, `src/schema_domain.rs`: semantic definitions, native mappings, per-document relation domains and validation.
- `crates/dre-relations/src/field_state.rs`: `FieldReference`, `FieldState`, corruption/constraints and the exact Gaussian observation likelihood of a state.
- `crates/dre-relations/src/triplet_head.rs`, `graph.rs`, `plan.rs`: shared state-conditioned `step`, full within-document graph and exact circuit readout.
- `joint_circuit.rs`, leaf/message kernels and `gpu_sampling.rs` in the relation crate: normalized Codpula, shared document Z16, exact raw-event queries and source-legal sampling.
- `gpu_pool.rs`, `pair_context.rs` and span features in the relation crate: deduplicated circuit proposals and tuple features retained only for public evidence, not a final learned scorer.
- `src/train/production_triplet.rs`: gold facts in fixed source-order prefix slots, direct Gaussian corruption with one-lag self-conditioning, and one attached denoising pass with separately valid auxiliary objectives; partial documents show only their labelled facts.
- `src/extract.rs`, `src/extract/inclusion.rs`, `src/extract/selection.rs`, `src/extract/terminal.rs`: twelve reverse calls along `readout_trajectories` independent trajectories, inclusion-probability readout averaged over them, and grounded constrained output.
- `src/bin/convert_bundle.rs`, checkpoint conversion/bundle modules: the one checkpoint converter (count network, exact evidence and self-conditioning, readout identity) with strict native identities.

## State, step and evidence


The state uses centered Gaussian coordinates and finite full-support log distributions on canonical legal relation and raw-boundary supports; endpoints distinguish positive NONE from inactive EMPTY. Exact supplied fields remain fixed with visibility one, while the terminal erasure gives free fields uniform legal probabilities and visibility zero. A shared step mixes mask and state embeddings, conditions a fresh normalized circuit with soft evidence, and receives actual per-field time and schedule values. Slots exchange states within their document and retain the shared circuit root; source and padding boundaries remain isolated.

## Reverse process and output


Start free fields at the erasure atom and run K=12 calls. At each nonfinal call, draw one unrestricted whole-document clean assignment from the fresh circuit and sample the analytic Gaussian bridge to the next time; the last call supplies the discrete clean reconstruction. Predictions never become absorbing commitments. Separately allocate 160 positive output proposals per slot across the calls (13 on calls 1–8 and 14 on 9–12), plus EMPTY and a legal modal candidate; proposal rejection never alters the reverse law.

Evaluate the whole pool under the final circuit. Slot candidate scores are exact event logP; compare them against that slot's EMPTY logP. A fact's ranking value is the maximum event-versus-EMPTY log odds over slots, and its public probability comes from that winning slot. Do not sum repeated proposals or label log odds/document maxima as calibrated probabilities. Source/schema legality, supplied-span constraints, duplicate removal and reported solver limits remain. Public evidence features never feed fact ranking or reverse state.

## Corrupted-state training


Gold facts take the prefix slots in a fixed source order; no model read enters the assignment. Uniformly sample time `j=1..K`. On an exhaustive document draw one canonical completion over its gold alternatives (count fixed at `L`) from the frozen conditional law, keep `log r(X)`, corrupt the whole document including its count directly to `S_j` and score `K·NLL(X|S_j)+log r(X)`. On a partial document draw nothing: only its `L` labelled slots carry a state, the count stays at H, and the loss is the observed-event term `K·NLL(B|S_j)` (design §24.2). On half of the documents the attached pass also reads, as a separate query input, the detached count-view marginals of extraction's call at `S_{j+1}` (one-lag self-conditioning, design §7); on partial documents only the labelled slots read them. One attached pass is averaged by logical document with coefficient `K/N`; auxiliary objectives are separate.

Pointer, negative, coverage, evidence, alias and duplicate objectives retain their own valid masks and coefficients; they are separate from the direct bound.

The old source-false masks now feed exact normalized circuit tuple-complement `source_false_tuple_loss`, not a scorer. Preserve rated/checked negatives, wrong-boundary and exhaustive-false semantics while excluding positives, ambiguous aliases, native-illegal facts and unknowns. Deduplicate per-owner raw facts, average real-entity false and other false groups separately, then documents. Retain `partial_negative_tuple_loss`, excluding its exact owner/raw tuples from the new term to avoid duplicate charging. There is no new supervision scope or tuning knob.

Tuple complements preserve exact boundaries: `P=0` gives loss0 and `P=1` gives positive infinity. For representable rare events use the eight-term `−log(1−P)` series when `P≤1/16` (relative truncation error below3e−11), avoiding GPU cancellation to zero without clipping or inventing support.

## Checkpoint boundary


Native loading requires the new model, state, schedule, objective, RNG, output and reporting identities and the exact grid solver identity/hash. Conversion is explicit and writes a new immutable-source destination; preserve compatible parameter and Adam payloads and cursor/schedule, remove obsolete EMPTY-depth entries, initialize new coordinates and reset incomparable selection values with provenance. This is a warm start under a new objective, not bitwise continuation.

The current implementation is H033 Gaussian full-joint K12 plus H036 intrinsic dual-flow, modelv11. The frozen input is sourcev9; the undeployed circuit-AdamW Gaussianv10 candidate is superseded. Encoder640/head512 and the learned-output policy's independent v9 identity remain unchanged.

| Identity | Current value |
|---|---|
| Model | `multilingual_semantic_relation_gaussian_soft_diffusion_z16_v12` |
| Learned output | `text_conditioned_relation_definition_projection_v9` |
| Objective | `document_k_complete_or_observed_ce_completion_entropy_one_lag_self_conditioning_v7` |
| Random keys | `document_occurrence_logical_slot_semantic_field_noise_purpose_v4` |
| Candidate selection | `inclusion_probability_trajectory_mean_union_candidates_expected_f1_top_k_total160_v8` |
| State | `canonical_raw_boundary_none_inactive_centered_y_log_simplex_v1` |
| Forward | `support_calibrated_gaussian_markov_terminal_erasure_v1` |
| Reverse | `whole_document_clean_joint_gaussian_bridge_mixture_v1` |
| Time | `five_semantic_fields_j_a_sigma_silu15_64_2h_v1` |
| Completion | `frozen_hidden_canonical_joint_completion_with_entropy_v1` |
| Reporting | `actual_noise_calls_fixed_document_targets_first_last_v1` |
| Validation selection | `gaussian_diffusion_native_validation_micro_f1_v2` |
| Intrinsic optimizer | `codpula_eq9_base_td_reach_alpha005_no_momentum_neural_adamw_v1` |
| Grid family | `unit-scale-map-excess-linear-v1` |
| Grid solver | `normal-cdf-cephes-simpson64-check128-bisect48-f64-v1` |
| Finite Gaussian noise | `indexed-mix32-open23-f32-box-muller-atanh8-signed-angle-ordered-center-v2` |

The portable finite-noise implementation uses exact open23-bit midpoint uniforms and f32 Box–Muller-v2 with sign-preserving near-one logarithm, signed cosine angle and ordered legal-coordinate centering. H033's finite32-bit/f64 oracle remains historical reference evidence, not this device RNG identity; neither is an exact real Gaussian. The analytic process/objective is unchanged. This identity table asserts no CUDA pass, deployment or quality result.

Adam beta values must be finite in `[0,1)` and epsilon finite and positive, including after the FP32 conversion used by the optimizer. Weight decay is finite and nonnegative (also after FP32 conversion); gradient clip norm and learning rate are finite and positive; the final learning-rate fraction is in `[0,1]`. Zero warmup and a zero final rate remain supported. The deployed `.9`, `.999`, `1e-8` beta/epsilon values remain valid.

Native training resume requires checksummed optimizer/resume members and a resume cursor equal to the manifest update count. Serialized Adam entries must match model ID, path, shape and dtype and contain rank, local clock and moments; conversion rejects missing or partial required source state.

Modelv11 records a checksummed `optimizer_inventory.json` with every native parameter ID/path/shape/dtype and present-versus-unused neural Adam ownership. Intrinsic `initial_log_weights` and `transition_log_weights` must have no Adam entries. Conversion row-normalizes their historical raw logits into log probabilities while retaining IDs: this intentionally transforms PC tensor bytes while preserving the represented law; it is not a claim of PC byte identity. Unchanged neural tensors/moments/clocks and full-width progress remain exact. Migration format `dre-gaussian-soft-diffusion-migration-2` records both transformations and deletion of obsolete PC Adam state; no momentum state is initialized because the selected Eq.(9) has none. A fresh never-trained neural parameter may truthfully lack an entire Adam entry, but partial or deleted recorded trained state is invalid.

Historical depth-only and capacity migrations are provenance, not alternate runtime architectures. The true-diffusion converter must inspect the actual source identity and tensor shapes rather than reinterpret an old head.

## Source encoder and retained geometry

The tokenizer and width256 lookup are unchanged. The20-block backbone retains its operator schedule and document-local early/final reads, with embedding projection, all four source/relay streams and raw banks widened to640. SwiGLU intermediate widths are1536 at blocks5/10/17 and3072 at block20. Every local source-attention path, including hybrid relay-local attention and the H2 span prior, uses `dre_attention::LOCAL_ATTENTION_RADIUS=24`, not a configurable radius: each source query sees at most49 own-document source keys, plus all16 own-document relays at hybrid stages in one softmax. Exact per-query distance and document masks apply in forward and Q/K/V backward, including tile32 halos; physical padding has zero outputs/gradients even when its stored values are nonfinite.

Encoder source/relay attention uses ten heads of width64; rotary4096 and mixed-precision boundaries are unchanged. Wavelets use ten64-channel groups across the same five bands. Lngram routes/tables/orders and Kron internals (four heads per direction, key32/value64, per-head norm epsilon1e-5) do not widen. Stage stream RMSNorm epsilon is8e-6; the separately serialized flattened gate epsilon is `sqrt(.8)*1e-6`. Readout `norm_epsilon=8e-6` controls both gate denominator and output norm, while `epsilon=1e-5` remains the additive gate floor. Full-width Lngram norms use epsilon8e-7.


The pinned source already uses encoder width640, head width512 and the shared bias-free `encoder_bank_projection.weight[128,512]`, mapping each raw bank as `h_raw[:512]+h_raw[512:] @ W`. Preserve that established geometry and unrelated learned payloads; this diffusion change removes the old EMPTY-depth biases rather than expanding the encoder.

### Historical v8→v9 capacity migration algebra

Let `p(x)=[x,0_128]` and `c=sqrt(512/640)`. Then `mean640(p(x)²)=c² mean512(x²)`. For RMSNorm, `epsilon'=c² epsilon` and retained `gamma'=c gamma` give `R'(p(x))=p(R(x))`, including zero inputs. The oHC controller instead divides by `RMS(flat)+epsilon`: map stream row `s*512+j` to `s*640+j`, scale its retained projection row by `c`, and use gate epsilon `c epsilon`. The orthogonal stream mix and residual write then commute with prefix padding.

Readout uses the same row map/scaling, but its gate denominator and output RMSNorm use `c² epsilon`; its additive gate floor stays unchanged. Lngram discretizer/key/smoothing norms use the RMSNorm map. Its query gamma is retained without scaling, so the query grows by `1/c`, exactly compensating the gate's changed `sqrt(640)` divisor. Table addresses are consequently identical in real arithmetic. Near-zero route logits may still change sign under different FP32 reductions; native diagnostics retain margins and decisions.

Attention keeps each old64-lane head and scale. Added head/features and FFN units have independently varied incoming weights and zero outgoing contributions. Wavelet gates scatter old band-major index `8*b+g` to `10*b+g`, retaining64-channel group boundaries. Kron's fixed internal projections/norms remain unchanged. Every new global encoder-output coordinate starts0; the nonzero varied residual-bank map sends immediate loss adjoints into those coordinates without changing the initial head input.

Retained IDs and tensor clocks stay. Under parameter-coordinate scaling `theta'=k theta`, Adam first moments map to `m/k`, second/max-second moments to `v/k²`; pure scatters copy moments exactly, and new coordinates have zero moments. Expanded coordinates share their tensor's inherited clock; the new bank parameter starts at0. AdamW with one global learning rate/epsilon is not reparameterization invariant, so subsequent trajectories are not claimed identical. These identities establish initialization mathematics, not extraction-quality improvement; actual CUDA/native reload checks are separate.

Component descriptions remain in `references/{tokenizer,ohc,local_attention,relay_attention,lngram,kron_hola,wavelet}.md`; historical radius128 measurements are provenance, not current runtime alternatives.

Packed-layout tables are immutable shared device data: wavelet taps/inverse maps and Kron reversals are reused across layers. Lngram address generation and counterfactual value/gradient operations are batched on GPU. Parameter shapes, estimator semantics and source isolation are unchanged; caches never retain consumed autodiff graphs.

Integer ranges are created directly on GPU through Fusion/native CubeCL operations, with exact integer arithmetic and runtime start/step arguments. Range creation no longer uses fill/scan/affine operations or host value arrays.

Compact selections, inverse permutations and first representatives use parallel GPU writes to caller-proven unique destinations. Masked entries are skipped before reading their addresses; no invalid-row sink is processed. Restoring live byte values uses the same unique-destination rule, with an exact gather for its gradient. These operations replace rank-one scatter loops that serialized all updates in one GPU worker.

Integer metadata prefixes use hierarchical parallel block scans and GPU block-total recursion, including partial and strided inputs. Floating-point source prefixes retain left-to-right FP32 addition. No scan performs a host tensor calculation or an allocation-count readback.

When local-normalizer backward needs both input and table gradients, one fused GPU producer computes the input gradient and caches upstream-weighted adjoint terms in a temporary tile of at most64MiB. The table gradient adds those exact terms in original owner order, without repeating owner, support-statistic or upstream lookups. Tiles accumulate sequentially, without floating atomics or sums of partial sums. Absence produces a literal zero before upstream multiplication; supported zero coefficients still multiply NaN or infinite upstreams.

CUDA executes generic elementwise operations and matrix multiplication through native GPU kernels instead of compiling graph-specific programs and tuning compound matrix kernels. Native matrix autotuning retains its existing shape/layout/dtype keys, supported candidates and precision. Reduction, broadcast-reduction, NHWC relayout and custom circuit fusion remain enabled; Vulkan keeps its existing fusion choices. This changes execution, not model arithmetic or gradients, and may increase launches and intermediate memory traffic.

CubeCL kernel and tuning caches are Turso databases. Inspect mutable caches only through the native environment API: an external SQLite connection can truncate the WAL without updating Turso's separate shared-memory state. A read-only cache after a WAL error cannot save new tuning results; preserve the database and all sidecars before repair, and verify persistence across processes without changing model checkpoints.

## Public behavior
### Relation definitions and output identity

The audited ontology `audited-directed-637-v2` contains **637 non-EMPTY canonical identities plus explicit NO_RELATION**, covering **1,078 native predicate aliases**, including labels seen only in rated-negative annotations. Approved same-property identities share definitions; source-native P17/P450 exceptions and 29 KLUE identities remain distinct. The KLUE definitions express directed subject/object semantics rather than label-name boilerplate; four native P17 descriptions are corrected, and the two native P450 definitions follow primary source examples. Newly discovered identities have factual definitions from frozen metadata, not invented positive examples. Graph identities and native namespaces are metadata, never definition-encoder tokens. `OntologyConfig.labels` exactly matches the ordered `relations[].id`; each relation has a nonempty `id`, `name` and `description`. EMPTY has the stable name “No relation” and description “No relationship is asserted between the directed subject and object.” Missing, duplicate, conflicting or incomplete declarations reject; obsolete audited versions require explicit conversion rather than native loading.

Encode `name + "\n" + description` for each isolated definition document with the shared trainable encoder, then apply the shared640→512 residual bank map. Mean-pool and normalize those512-wide vectors to RMS0.02, then apply bias-free learned `relation_definition_projection.weight[H,H]` (fresh identity), without post-projection normalization. The biased H→H relation head and bias-free H→K circuit projection retain inventory-independent shapes. Circuit, soft-state, evidence and duplicate consumers share projected vectors; the attached pass preserves definition gradients and encoder freeze includes both projections.

Named output schemas retain native `labels` and explicit `label_mapping` to canonical IDs. Raw gold/evaluation records stay native; only the model boundary maps to current inventory indices, and output maps back to the requested native aliases. Unknown annotations and source-specific rated-negative semantics remain unchanged. Supplied ontologies use `Extractor::extract_mode_with_ontology` or CLI `--ontology FILE` (mutually exclusive with `--schema`); the same loaded weights accept a different relation count or unseen definition and emit supplied IDs. Known IDs/aliases cannot redefine configured meanings. Arbitrary supplied IDs do not implicitly inherit native graph constraints.

Per-document native domains and source-specific losses were already correct and remain unchanged. Including NO_RELATION, the native domains are KLUE 30, REDFM 33, Re-DocRED 97, SREDFM 401 and WebRED 522 classes; sharing 638 semantic definitions does not make every class compete in every document. Discovery now includes WebRED `metadata.candidate_label` on rated-negative NO_RELATION records, without promoting those labels to positive gold or judging other labels false. The 137 negative-only aliases cover 2,480 released training ratings: 29 reuse approved identities and 108 add definitions. Inventory cache format 2 invalidates the previous positive-only cache even when shard checksums match. [Relation data preparation](relations_data.md#production-training-loader) specifies the unchanged truth tables and discovery/cache behavior.


Source bytes and IDs are immutable. Every emitted endpoint/evidence interval slices the original UTF-8 document. EMPTY means NO_RELATION with all endpoints marginalized. Supplied spans are hard observations inside the same normalized circuit. Unknown annotations do not become negative labels. Capacity follows source length, never gold or an entity count.

Only final triplet endpoints produce entities; isolated entities are not emitted. Alias grouping cannot change a relation's selected grounding. Raw event probability is a model score, not calibrated correctness. Mandatory ontology repair is reported.

Final entity-link and duplicate checks evaluate only pairs requested by actual selection trials, retaining all candidate alternatives. Mention vectors and Unicode lexical metadata are prepared once; requested text-pair features and learned pair scores execute on GPU. Pair results and touched-fact duplicate projections are reused. Alias connectivity is recomputed on the selected induced graph, so an unselected mention cannot create a connection. Do not expand the retained inventory into all possible mention pairs before selecting outputs.

Optional extraction diagnostics expose the candidate union with unary legality, each fact's trajectory-mean inclusion probability, the expected-F1 top k before document constraints with its expected F1, and the chosen facts from the actual extraction path (design §24.3). Quality attribution separates proposal coverage, inclusion ranking and document projection on fixed checkpoints/cohorts. `eval_modes` loss stages and endpoint-width summaries remain diagnostics, not a separate learned scoring mechanism.

Gold likelihood diagnostics query actual extraction steps without adding gold to inference proposals or state. Paired first/last-step gold log-probability and F1, fixed hidden-target reveal effects, wrong-state recovery and cross-slot perturbations are required by D9. Likelihood comparisons keep the target event fixed; shrinking the target set is not evidence of better denoising. Latency and peak memory must accompany each tested step budget.

## Verification and measurements

Required checks cover normalized legal/inactive mass, supplied-field immutability, revisable wrong states, finite visibility/evidence gradients, exact weighted probabilities and circuit-only output; real source/gold/rated-negative paths and partial unknowns must remain distinct. The [integration suite](integration_suite.md) compares retained scores to final event logP and exercises real checkpoint objectives/updates, extraction and allocator growth. Listing requirements is not a statement that they passed.

No integrated runtime, peak-memory or quality result for the new process is asserted here. H016's frozen synthetic `KILLED` result remains; the owner's implementation authorization is not a deployment or long-training authorization. Historical [design measurements](triplet_diffusion_design.md) and [cost records](benchmarks/triplet_head_cost.md) remain labeled by their original policies.

## Historical pre-2026-11-15 diffusion mechanism

The following retained source descriptions document the superseded K4 mechanism and old migration identities; they are not current runtime instructions.

### State and evidence

`FieldState` stores normalized relation mass, four token arrays, four byte arrays and per-field absent markers. Let `e=Z_R(EMPTY)`. Endpoint and byte arrays sum to `1−e`; inactive mass is read separately from the relation distribution and is never merged into positive NONE. `FieldReference` stores document-local legal token/byte-pair ignorance marginals `U` and immutable complete slot edges, position and source maps. Construct those caches once, outside the reverse loop.

Hidden means legal ignorance with absent markers and exactly zero visibility. Exact supplied fields have visibility1 and remain fixed. Unsupplied distributions remain revisable over their full legal support. Confidence is the largest field probability, including inactive mass for endpoints. Learned visibility is `ρ=ω_s·sigmoid(ω_a·(c−ω_b))`, with scale in `[0,1]`, positive slope and initial effective values `(0.9,8,0.5)`. It can decrease when an answer changes.

The denoiser uses the same `TripletDenoiser::step` in training and extraction, with no time/noise argument. One `step_bias` replaces the old time table, initialized from row0 during migration. Relation queries mix the mask with `Σ_r Z_R(r)E_R(r)`; endpoint expectations include `Σ_v Z_f(v)E_f(v)+eE_NONE` and byte expectations. Subject/object projections average their start/end inputs. All slots read other slots' current state through the complete document graph; `graph_interaction` interpolates self and full messages. No cross-document messages are legal. The shared probabilistic document latent remains; graph initialization is not evidence of useful communication.

Each step weights a fresh encoder-conditioned circuit:

`log L_R(r)=κ_Rρ_R[Z_R(r)−1]`

`log L_f(v)=κ_fρ_f[Z_f(v)−(1−e)U_f(v)]` for endpoint/byte components.

The positive strengths are `κ=softplus(raw)` (since 2026-12-09; before, `κ=9·sigmoid(raw−c)` with `c=ln(9/ln 2−1)`, see the history in `references/soft_diffusion.md`). A fresh model starts at κ = 1, S2's unit evidence temperature; `convert_bundle migrate` rewrites a saved raw value so its κ is unchanged. `U_tok` and `U_byte` are marginals of the same uniform joint over legal token/byte pairs, including legal positive NONE. Ignorance and exact EMPTY send no endpoint evidence. Endpoint factors apply only to positive relations; weighted event probabilities use the corresponding weighted partition. Never multiply previous posteriors into the new circuit. These kernels and visibility are task adaptations, not paper equations.
### Reverse and proposals

Start unsupplied fields hidden. Run K=4 steps and update `Z←(1−η)Z+ηẐ`, `η=0.5`, only between steps. Recompute visibility from state; do not turn predictions into absorbing supplied values. The final circuit is conditioned on the preceding state, so a final unused advance is unnecessary.

Each step draws40 positive-conditioned proposals per slot using shared document Z16 and legal source token/byte paths. Retain distinct valid raw tuples plus EMPTY. Add each slot's final tuple of marginal modes only when it forms legal coherent spans. This is a candidate, not joint MAP or exhaustive source search. Invalid/impossible supplied draws produce no fabricated positive; mathematical zero support is distinct from NaN.
### Training

1. Detached all-hidden pass: perform gold-to-slot matching and construct candidate/negative inventory using the existing circuit event objective and source truth.
2. Draw a shared update-level all-hidden atom with probability0.15; otherwise draw document-indexed `t~U(0,1]`. This preserves each document's declared noise law while allowing whole detached-pass reuse for all-hidden updates. Independently show fields with probability `1−t`. For shown fields use sharpness `a~U(0.3,1)` in `a·onehot+(1−a)·legal_ignorance`, with probability0.1 choosing a legal non-gold detached alternative when available. Sampling shown flags does not create binary masks in model input.
3. Each document takes the own-prediction branch with probability0.5. On that branch draw input depth `d` uniformly from1..K−1 on a dedicated document-indexed stream. Advance sampled-hidden fields first with `advance_hidden(...,0.5)`, reusing the all-hidden prediction when inputs match. For each further detached prefix, run the shared `step` and full `advance(...,0.5)` so softly shown/wrong fields remain revisable. Completed documents keep their state; active slots retain complete document communication. Exact supplied fields remain fixed. Off-branch documents retain corrupted gold.
4. One attached pass scores the clean known target under its evidence-weighted circuit with weight1. Softened correct and wrong fields remain targets. Only exactly supplied correct observations can be excluded. Retain separately valid negative, coverage, evidence-span, alias and duplicate losses.

The scored known target set does not shrink with `t`; `1/t` is not used. Unknown partial-source assertions are not EMPTY. Exhaustive unmatched slots and explicit rated negatives retain their distinct valid event targets. Matching, corruption and own-prediction state detach; required source/definition/prior adjoints still reach the shared encoder when unfrozen. No scorer assignment/loss/replay, relation-only gold curriculum, `TripletEpisode` or history feedback remains.
### Identity and geometry

Native identities are model `multilingual_semantic_relation_soft_diffusion_z16_v9`, learned output `text_conditioned_relation_definition_projection_v9`, objective `document_corrupted_gold_detached_prefix_denoising_v5`, proposal/corruption/depth RNG `document_occurrence_step_slot_sample_corruption_depth_v3` and selection `gpu_circuit_final_event_empty_log_odds_v5`. Reject mismatches rather than keeping a previous training path. The four EMPTY-depth unaries remain part of the normalized shared circuit, not learned loss weights or a postfilter.
The shared bias-free `encoder_bank_projection.weight[128,512]` has ordinary varied fan-in initialization. `RelationExtractor::encode` maps each raw bank as `h_raw[:512]+h_raw[512:] @ W` before every source consumer or definition pooling/RMS; relay outputs remain640-wide. The denoiser, graph, span prior and all learned head tensors remain512-wide, including the four EMPTY-depth biases. Native config validation deliberately requires encoder640/head512 and all20 actual block descriptors. Explicit immutable checkpoint migration pads old encoder outputs, compensates widened norms/gates, remaps band-major wavelet gates and preserves the complete old head; there is no512-wide production execution path. Real-arithmetic function preservation is not a claim of bitwise FP32 outputs or identical future Adam trajectories.

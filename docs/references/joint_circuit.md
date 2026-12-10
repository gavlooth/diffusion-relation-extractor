# Weighted document-root Codpula

The authoritative production contract is [the whole-triplet design](../triplet_diffusion_design.md), especially §3–4. The current implementation is `rust/crates/dre-relations/src/joint_circuit.rs`; there is one circuit family, not a separate relation sampler.

## Per-slot path and document root

Each slot has five observable fields: relation and four endpoint tokens. Conditional legal byte offsets are scored by the preserved pointer/byte heads. The imported per-slot circuit has relation, leaf and K64 hidden-transition tensors. Its state mixture becomes `softmax(log rho_q + delta_q(z))` conditional on a shared Z16 document latent.

The exact document law is `sum_z pi_doc(z) * product_q P_q(x_q | z,L_q)`. Padding never contributes. Document evidence updates the shared root posterior, including the normalizer contributions of all observed/weighted slots. Document reductions are balanced/compensated rather than serial F32 products. Slots are sampled conditionally in parallel after one shared document Z draw; M16 is a batched joint sample axis, not independent slotwise sampling of a Z-marginal law.

New tuple-input and document-coupling residual outputs initialize at zero. Distinct fixed non-centred latent codes permit branch-distinguishing gradients. Initialization parity uses **None evidence**, not all-one weights: the latter introduces an additional FP32 leaf renormalization.

## Predicted evidence

**READ FROM A SOURCE — current Gaussian implementation, 2026-11-16:** The denoiser reads the legal-support Gaussian log-simplex state and per-field noise time specified in [the approved soft-diffusion specification](../true_soft_diffusion_design.md). Canonical endpoint evidence sums raw-boundary aliases once, separates positive NONE from inactive EMPTY, and remains distinct from exact supplied constraints. Predicted fields stay soft and revisable; no retained-tuple likelihood floor or old marginal-feedback recurrence remains. Reverse draws one whole-document clean assignment through the shared root, then applies the clean-conditioned Gaussian bridge; output emission rules never reject a reverse draw.

Value evidence remains separate from the immutable neural logits and the unweighted leaf normalizers. Its addition uses compensated log coordinates before reducing weighted leaf masses, so a common neural offset of `1e8` cannot erase a small likelihood difference such as `[0,-3]`. Learned/neural energies are not independently centred: their large opposing terms must cancel on the actual legal support first. Relation and endpoint draws, branch backward messages, and supplied-span option masses retain both coordinates until categorical normalization; the same indexed uniforms therefore select the same values after removing a common score offset.

For a weighted byte coordinate, each token leaf receives the conditional byte likelihood expectation. Bytes are then drawn from the original conditional byte distribution times that likelihood, normalized by its same expectation. Sparse selected token/byte rows are processed in bounded tiles; the implementation does not construct token × byte × state grids.

## Events and likelihood

EMPTY is `R=NO_RELATION` with all endpoint states summed out. Positive raw facts are unions over coherent alias/byte alternatives. Canonical token alternatives retain coherent byte unions rather than separately mixing endpoint marginals. Byte factors attach before union summation. Unknown fields are integrated.

**READ FROM A SOURCE — current objective, 2026-11-16:** Direct-corruption training samples a noise level uniformly and uses the specification's time-weighted clean-joint objective. Unknown annotations are completed jointly under the detached canonical conditional law, with the completion `log r` term included for the observed-data variational bound. The separately weighted detached own-trajectory branch uses the observed-event objective; it is extra exposure, not a replacement for the direct bound term. Branch selection and importance weights, document averaging, matching and the single attached pass are specified in [the training algorithm](../true_soft_diffusion_design.md). Neither circuit identities nor these objectives prove learned-posterior accuracy or a quality improvement.

## Exact supplied-span observations

For positive relations, subject and object endpoints each have a sparse coupled span factor over the supplied exact `(start token,end token,start byte,end byte)` list. Adjacent endpoint messages sum this list in O(S K²) without enumerating subject/object pairs. The law is a sum of an unconstrained-endpoint NO_RELATION branch and a constrained positive branch. Thus an empty list admits EMPTY only without mis-scaling its probability.

The sampler returns exact supplied span identities; bytes are not independently resampled. Raw-event byte unions divide out the token-span byte mass already owned by the constrained factor, avoiding double counting. Gold outside supplied support has zero event probability.

## Intrinsic parameter storage and dual flows

**INFERENCE — finite scalar graph:** The existing NLL roundoff clamp remains unchanged. Both flow seeds are zeroed by the exact pre-clamp roundoff mask returned by that same original scalar query, separately from semantic identity. A returned NLL of zero is not itself an identity or roundoff test, and a replayed/filtered flow trace does not recompute this mask.

**INFERENCE — scalar-chain provenance:** Compact negative objectives first obtain `TripletStep::selected_raw_tuple_query`, read the record's original attached `log_probability`, and derive their log coefficients from it. `RawTupleFlowQuery::circuit_flows` then uses the same saved canonical role metadata and the same original pre-clamp mask; it does not issue a second scalar query to recover provenance.

**READ FROM A SOURCE — Codpula Eq.(9), Eq.(10), Eq.(11), Appendix G; implementation interpretation, 2026-11-16:** Only the K64 initial mixture and shared K64×K64 transition are intrinsic simplex weights. They are stored as `initial_log_weights` and row-normalized `transition_log_weights`; fresh rows contain `-log(K)`. Conversion normalizes the former raw logits while retaining parameter identities and the represented law, rather than claiming byte-identical intrinsic tensors. Runtime leaf projections, contextual gates, document-root parameters and byte heads remain neural AdamW parameters. Leaf normalizers remain in likelihoods and neural differentiation.

**INFERENCE — canonical flow graph:** For each slot/root, the nested initial normalization cancels algebraically before extracting channels: `rho(z,k)=RowNorm(a(k)*exp(initial_gate(k)+delta(z,k)))`. Transition occurrences use exactly one contextual `RowNorm(W*exp(group_gate))`. The four tied occurrences contribute summed expected edge counts, never four sequential updates or a mean. Positive channels combine event direct counts with conditioning normalizer counts; negative channels combine conditioning direct counts with event normalizer counts. Context-specific normalizer responsibilities are formed before summing slots or root states. Neither splitting a final signed gradient nor adding arbitrary equal channel offsets defines this graph.

**INFERENCE — implementation/API contract, not production admission:** `joint_circuit::LogCircuitFlows` carries the logarithms of both nonnegative channels; `-infinity` is exact zero. The dedicated GPU log-count reverse preserves finite rare counts without first exponentiating absolute posterior probabilities, and reduces owner counts without candidate×state×state adjoint arrays. `PreparedSharedRoot` exposes simultaneous-document and independent-event log-probability/flow queries. `TripletStep::{document_raw_event_log_probability_and_flows,raw_event_log_probability_and_flows,selected_raw_tuple_log_probability_and_flows}` reuse canonical alias closure, byte factors and supplied-span support. Their reward/penalty seeds are **log coefficients**, including every caller reduction; `-infinity` supplies zero and penalty reverses the primitive channels. Returned log probabilities retain the original neural autodiff graph.

**INFERENCE — semantic identity:** Valid conditioning that already entails a canonical query contributes exact zero in both channels. Recognition uses immutable canonical field identities and projected legal relation/endpoint/supplied-span support, not rounded NLL or signed-gradient equality. Redundant groups are removed, never document slots: an informative group still changes posterior counts through every slot sharing its document root. EMPTY retains the unconstrained four-transition chain and remains distinct from active positive NONE. Undefined conditioning is rejected even for identity queries. Focused CPU FP64 trace oracles and ignored Spark CUDA channel/integration tests accompany the implementation; only actual named executions can establish admission.


## Gates

Focused FP64 tests cover weighted mass, marginals, raw-event factors, NLL gradients, permutation/document separation, EMPTY/padding, zero residuals, joint sampling and supplied-span factors. CUDA oracles are explicitly ignored unless an exclusive window is opened. The separate learned-use gate holds source/neural features fixed, changes only another slot's legal soft likelihood, and compares relation TV/KL and root-posterior response against zero-coupling ablation with predeclared floor 1e-5. CPU algebra alone does not establish production trained quality, latency or memory fit.

## Historical mechanisms superseded on 2026-11-16

**READ FROM A SOURCE — historical predicted-evidence paragraph, not current:** A retained tuple list produces strictly positive likelihoods `0.05 + 0.95 * min(1,p/max p)`. It never creates hard support or a candidate inventory. EMPTY affects only the relation leaf. Hard supplied observations and unknown schema labels remain separate masks.

**READ FROM A SOURCE — historical training paragraph, not current:** Training uses a document gold-event partition minus the full weighted partition on every round, under its own latest detached feedback. Slotwise event costs condition on other slots' evidence through the shared root but are used only for detached matching/candidate feedback. They do not replace the document objective.

# Joint annotation circuit (EXP-004-A4)

Status: approved by the user on 21 October 2026 for implementation and deployment after a CUDA safety trial; no separate gating experiment. Policy `learned_output_heads_v4`. Implemented 21 October 2026 (`crates/dre-relations/src/joint_circuit.rs` plus rollout, terminal, training and migration integration); CPU and Spark CUDA tests pass. Deployment status: `docs/benchmarks/prod_training.md`.

## Why

Each refinement call predicts the relation and the four span endpoints of a query in parallel from one hidden vector (`denoiser.rs`, `pointer.rs::logits`). Apart from the soft conditioning of each end pointer on its start (`pointer.rs:418-422`), these distributions are independent, so their product cannot express which values belong together. Codpula (Shao et al., arXiv 2610.25723, §2.1–§3) replaces such a factorized denoiser output with a tractable joint distribution whose coupling depends on the context, and trains the backbone through it. The joint objective adds supervision the factorized losses never provide: how fields depend on each other. The decision to adopt it is the user's; no gain on relation F1 has been measured.

At step 5850, false negatives split into 937 gold spans never decoded (69%), 256 decoded but never paired (19%) and 158 paired with a wrong relation or rejected (12%) (`docs/benchmarks/prod_training.md`). Coupling mainly targets the last two groups and the boundary choices within the first; it cannot create an entity the pointers never consider.

## Model

Variables of one query, in chain order: `R` (relation, `R` values including NO_RELATION), `SS`, `SE`, `OS`, `OE` (token positions of the query's document plus NONE, `W = none + 1` values). Evidence and within-token byte offsets stay outside the circuit: evidence labels are mostly unknown, and byte offsets are conditioned on the chosen token as today.

Neural potentials are the existing logits of the call: `ℓ_R` (`StepOutput.relation`) and `ℓ_f` (`PointerLogits.token[f]`), with factorized distributions `p_f = softmax(ℓ_f)` over legal values.

A hidden-state chain with `K` states (default 32) couples them:

```text
P(x) = Σ_{z_1..z_5} π(z_1) Π_{e=1..4} T_e(z_e, z_{e+1}) Π_{f=1..5} g_{f,z_f}(x_f)
g_{f,z}(v) = p_f(v) · exp(e_{f,z}(v)) / E_{f,z},   E_{f,z} = Σ_v p_f(v) exp(e_{f,z}(v))
```

Every leaf `g_{f,z}` is a normalized distribution, so `P` is normalized and every query is exact (a smooth, decomposable circuit; paper App. F.1).

- **Relation reweighting:** `e_{R,z}(r) = c·tanh(U[z,r]/c)`, table `U: [K,R]`.
- **Endpoint reweighting (adaptation):** endpoint values are positions in a different document each time, not a fixed vocabulary, so the per-state term is content based: `e_{f,z}(t) = c·tanh((V_f h_t)[z]/c)`, where `h_t` is the source value row of position `t` including the NONE row (`SourcePointerContext.values`), `V_f: Linear(H→K)`. The table `[B, W, K]` is computed once per rollout, because source values do not change across the eight calls.
- **Bound (adaptation):** `c = 8`, so `exp(e) ∈ [e^-16, e^16]`. This keeps every normalizer strictly positive in FP32 (no `log 0`), which the paper does not need for vocabulary leaves.
- **Context-dependent coupling (paper §4.2, Eq. 11):** gates from the query hidden vector reweight the shared weights, `π_q = RowNorm(softmax(π) ⊙ exp(a_0(q)))`, `T_{e,q} = RowNorm(softmax_rows(T_e) ⊙ (1 ⊗ exp(a_e(q))))`, `a_e = Linear(H→K)` with zero-initialized weight and bias, so gates start at one.
- **Parameters:** `U` `K·R`, `V_f` `4(HK+K)`, `π` `K`, `T_e` `4K²`, gates `5(HK+K)`: total `K(R + 9H + 4K + 10)` = **182,016** at `K=32, H=512, R=942`.
- **Optimizer (deviation):** all circuit parameters are trained with the existing AdamW through softmax parameterizations, not the paper's dual-flow multiplicative update (§3, Eq. 8–9), which exists to keep raw sum weights valid; softmax keeps them valid by construction.
- **Initialization:** `π`, `T_e` and gate weights zero (uniform chain, unit gates). `U` and `V_f` small random (std `0.01/√fan_in`), because with all reweighting terms exactly zero every hidden state is identical and gradients can never separate them. At import the joint therefore equals the factorized product up to these small terms.

All leaf normalizers are matrix products, never `[B,M,W,K]` tensors: `E_{f,z} = Σ_t p_f(t)·exp(e_{f,z}(t) − m_{b,z})·exp(m_{b,z})`, with `m` the maximum over the row's legal positions: `[B,M,W] @ [B,W,K] → [B,M,K]`. Extra work per field and call is `K/H = 6%` of the pointer logit computation at `K=32`.

## Use inside each of the eight calls

1. **Proposals (joint-aware commitment, paper §5):** replace the independent per-field argmaxes that feed A3 acceptance and replacement (`RemaskFrame::from_output`) with greedy decoding in chain order `R → SS → SE → OS → OE`, each choice the argmax of the exact conditional `P(X_f | earlier choices, supplied endpoints)`. Each conditional is `p_f(v) · Σ_z w(z) exp(e_{f,z}(v))`, again one matrix product. Byte logits are recomputed at the jointly chosen tokens (`PointerHead::byte_logits`), so byte offsets match them.
2. **Next soft state (conditional-marginal feedback):** for every field, the next convex update (`normal_distribution`) uses `P(X_f | X_C = x_C)` instead of `p_f`, where `C` is the supplied endpoints plus the **other** fields' retained A3 values that are visible in the next call (not remasked). A field is never conditioned on its own retained value: that value already enters the next call through the retained input path, and collapsing its own distribution onto it would change A3's retention semantics.
3. **Decider features:** six new features per query appended to the 112: for each circuit field, `log P(x̂_f | x̂_others) − log P(x̂_f)` at the proposed tuple `x̂`, plus `log P(x̂) − Σ_f log p_f(x̂_f)`. They tell acceptance and remasking how strongly a proposal depends on the others (the paper's dependency-adaptive commitment, §5, Eq. 12). Total decider input features: 118.
4. The last call does the same; A3 still runs no remasking action after call 8.

## Terminal readout

- `BoundaryPairScorer` takes its top-8 starts and ends from the final call's joint conditional distributions `P(SS | ...)`, `P(SE | ...)` (and object) instead of the raw token logits, conditioned as in step 2.
- For a non-retained relation, the relation probabilities passed to the output heads and the positive-label choice use `P(R | chosen subject span, chosen object span, supplied endpoints)` from the circuit. Retained labels and their stored posteriors stay fixed exactly as in A3.

## Training

Per call, for each query whose relation and both spans are known (supplied spans count as known) and that has at least one consistent gold combination, add

```text
L_coupling = −log Σ_{c∈G} P(c | supplied) + log Σ_{c∈G} Π_f p_f(c_f)
```

`G` is the set of consistent gold combinations from the existing call-8 content assignment: each gold relation of the target's label set × each subject mention × each object mention, where a span's start and end come from the same mention. `L_coupling` is exactly the joint negative log-likelihood minus the factorized one over the same gold set, so existing per-field losses plus `L_coupling` equal the joint likelihood objective (paper §3, Eq. 7) when alternatives coincide, and `L_coupling = 0` when the circuit reduces to the product. Weight 1.0, averaged over calls and documents like the raw losses. Queries with any unknown field get no term: they are removed on the host before any circuit arithmetic, so they contribute exactly zero loss and gradient (marginalizing an unknown field inside a coupled likelihood would still train it). All A3 losses stay.

## Numerical and CUDA contract

Masked or padded queries, positions and NONE handling follow the existing contract: invalid values are removed with boolean masks before projections and reductions; no `0 × NaN`; real values are never clamped (the `tanh` bound is part of the model). All gather indices and evidence masks are built on the host and uploaded with the `int(...)`/`boolean(...)` helpers; no device-side concatenation of computed and uploaded masks (A3 step-5826 failure); Bool tensors are read back through `.int()`.

Lessons from the CUDA bring-up (each covered by CPU and ignored CUDA regressions):

- **Integer dtypes follow the backend.** `argmax` and `int(...)` uploads both use the backend's default integer dtype (I32 on CUDA, I64 on ndarray); forcing `I32` on one operand broke integer `mask_where` on ndarray.
- **Masks have the full shape.** ndarray's `mask_where`/`mask_fill` do not broadcast a narrower mask; masks are expanded explicitly.
- **No transposed or zero-stride views into fused elementwise chains.** The relation table is stored as contiguous `[R, K]` (not `[K, R]` read through `transpose()`), relation rows are read with `select` instead of gathering from an `expand`ed view, and operands that would broadcast in different dimensions are expanded to the full shape first. The transposed-and-broadcast form gave an out-of-bounds read in a fused CUDA kernel (compute-sanitizer: `elemwise_fuse`, ~12.7 GB past a 24-byte buffer).
- **Every index is valid before use.** CUDA `argmax` over a row with no finite value returns an undefined index (ndarray returns 0). Rows without a finite score are given finite placeholders and then index 0 explicitly; decoded, evidence and gold coordinates are zeroed for fixed, missing or unknown fields **before** any gather or select. Impossible evidence keeps zero mass; undefined dependency features are 0. An unmasked gather of the decoded tuple caused the second out-of-bounds read.

## Implementation notes and deviations

- Dependency features and the coupling loss condition on supplied endpoints in both terms: supplied fields contribute no dependency (feature 0), and the sixth feature is `log P(x̂_free | supplied) − Σ_free log p_f(x̂_f)`.
- Greedy decoding and dependency features run without autodiff (they feed decisions and decider inputs); the conditional-marginal feedback keeps gradients. Supplied-evidence emissions and chain messages are computed once per call and shared.
- The coupling loss reuses each call's circuit tensors (row selection) instead of rebuilding the circuit; unknown or partially known queries are removed on the host and get exactly zero loss and gradient.
- Terminal token and relation probabilities are renormalized with a softmax over legal values, so singleton support is exactly one-hot. Supplied roles keep their exact constant features. Relation probabilities entering the duplicate head are detached, matching A3's detach policy for output-head inputs.
- Training now builds terminal boundary candidates from the final pointer state, as extraction already did (A3 training used the initial state, so the two paths diverged).
- With `schedule.temperature ≠ 1` the temperature no longer affects relation and token feedback (it still applies to evidence); production uses 1.0.
- Config validation rejects `circuit_leaf_bound` outside `(0, 8]`.

## Migration

`learned_output_heads_v4`, strict native load. `prod_train --import-v3 SOURCE NEW_OUTPUT` verifies a v3 bundle, keeps every existing parameter, Adam state, loader position and token/LR schedule, initializes the circuit as above, and widens the decider's first layer by six zero-initialized input columns (zero Adam moments for them). No pending-failure record may be present in the source. Config: `circuit_states = 32`, `circuit_leaf_bound = 8.0`, `coupling_loss_weight = 1.0`.

## Deployment

A CUDA safety trial on a copy of the latest A3 checkpoint (finite updates, peak memory against the existing limit, seconds per update against A3's ~30 s, one native validation), then production continues from a fresh v4 import of the then-latest checkpoint. Quality is read from the production validation curve against A3's trajectory at matched tokens.

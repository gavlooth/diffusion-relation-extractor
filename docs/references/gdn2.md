# Source mixer replacement: bidirectional KronLSTM + HOLA

GDN-2 is historical provenance only. Native encoder schedules now use `K`
(`OperatorKind::KronHola`, `StageOperator::KronHolaBidir`), not `D`; there is no
native GDN runtime alias. The old `dre-gdn2` sources are not the active mixer.
This existing reference URL is retained so links to the former architecture
lead to the explicit replacement rather than silently describing old math.

## Sources and verification status

- KronLSTM: <https://arxiv.org/abs/2610.26834>, especially Eq. (10).
- HOLA: <https://arxiv.org/abs/2607.02303>.
- Reusable Burn/CubeCL implementation: `delta-block-lm` exact commit
  `6231ba0ae9be3320fbe84b7888eed3b6fed6bc44`, including learned affine gate
  offsets from ancestor `880d61832bebeee502dc4b67cbce6d91942122ba`.
  Relevant source is `crates/mixers/src/{lib,normalization,reference,hola,cache_reference}.rs`
  plus the pinned kernels, not the mutable delta default workspace.

Source provenance and static review are **not numerical certification**.
The focused tests described below are implementation gates; they establish no
relation-extraction quality or F1 result. No training transition is authorized
by this layer change, and old running checkpoints/executables are not modified.

## Native shape and exact layer ordering

Native width is 512, with **four heads in each direction**, key width 32,
value width 64 and convolution width four. Forward and reverse own independent
projections, convolution taps, recurrent states, cache norms, sink and blend.
For each directional document, let `raw_q/raw_k/raw_v` be the projected,
causally convolved and SiLU-activated features. The recurrent inputs use

```text
q = raw_q / max(||raw_q||₂, 1e-12)
k = raw_k / max(||raw_k||₂, 1e-12)
v = raw_v / max(||raw_v||₂, 1e-12)
alpha = exp(-exp(decay_scale) * softplus(W_decay x + decay_bias))
beta = sigmoid(W_erase x + b_erase)        # scalar per head
c = sigmoid(W_write x + b_write)           # scalar per head
S_bar = diag(alpha) S_prev
z = c - beta * kᵀ S_bar v
S = S_bar + z k vᵀ
hidden = Sᵀ q / sqrt(32)
surprise = ||z k vᵀ||_F
```

The scan owns the recurrent query scale **exactly once**. The squared L2 norm
is floored at `1e-24` before sqrt, rather than adding an epsilon to the norm.
This also avoids a zero-vector sqrt adjoint singularity. State is implicitly
zero at each document start. Padding emits zero and never advances state.

HOLA uses **separate learned RMSNorms of the pre-floor `raw_q/raw_k`**, and
stores the **original pre-floor `raw_v`**, not recurrent normalized values.
Each exact read is softmax over eligible KV logits `q_cache·k_cache/sqrt(32)`
and one learned per-head sink logit with an exactly zero value. The active
Kron update's Frobenius surprise determines the discrete top-capacity cache;
ties choose earlier directional source positions. Selection is discrete;
gradients flow through selected original K/V, read norms, sink and blend.

```text
mixed = hidden + sigmoid(cache.gate) * exact_read
finished = RMSNorm_64(mixed * sigmoid(W_output_gate x + b_output_gate))
output = [finished_forward ; realign(finished_reverse)] W_output
```

The sigmoid affine output gate precedes value-head RMSNorm. Concatenating
256+256 and applying one shared 512→512 projection equals two directional
projections summed, without two redundant width-512 intermediate outputs.
Invalid positions are selected to zero before projections/convolutions and
after output; arithmetic `NaN * 0` is not relied upon for masking.

## Directional, packed and source-only visibility

Every packed document is reversed **independently before convolution, scan
and HOLA**; finished reverse features are realigned afterward. Reversing an
entire packed row would change document membership and is not implemented.
Both directions reset within the same document ranges; neither can read
another document or padding.

The defaults deliberately separate three quantities:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `numerical_tile` | 16 | Kernel/replay execution tile |
| `cache_capacity` | 64 | Retained original source KV positions per head/direction |
| `local_span` | 256 | Logical HOLA chunk length |

Logical chunks begin at the **document-relative directional position zero**,
not at a packed-row offset. A query sees the top-surprise memory from earlier
completed logical chunks plus causal positions (including itself) in its
current logical chunk. A numerical tile boundary cannot shorten this to 16.
The immutable plan contains document/chunk topology only; forward and reverse
perform independent selection from their own surprise and features.

This is ordinary whole-known-source document encoding, not delta's separate
SBD noisy-token/frozen-prefix adaptation. No annotations, predicted labels or
refinement guesses enter HOLA. Earlier bidirectional source layers can already
incorporate the whole source document: the **network as a whole is not causal**.

## Initialization and checkpoint contract

Input projection weights and convolution taps use `Normal(0, .02)`. Erase and
write affine biases are learned and start at zero. Output-gate weights start
at zero and learned biases at 3. HOLA RMS gains start at one, blend logits at
-4 and sink logits at zero. `decay_scale = log(U(0,16))`; initial dt is
log-uniform on [.001,.1] and mapped by inverse softplus into `decay_bias`.
Shared residual output initialization is `Normal(0, .02/sqrt(2*encoder_depth))`.
The encoder passes its actual schedule depth (20 for native grown A5).

Native schedules are `LWNKFHWNKFHWNKF` (15-block) and
`LWNKFHWNKFKHHWNKFKHF` (20-block). Native serialized names are
`OperatorKind::KronHola`, block descriptor `KronHolaBidir` and shared config
field `kron_hola`. Old `Gdn2`, `gdn2`, `scan` and `checkpoint_interval` are not
runtime compatibility switches. The checkpoint owner performs explicit
source JSON/record migration and assigns a new model/objective identity.

Old mixer prefix:
`encoder.backbone.stages.{i}.operator.Gdn2.`

New mixer prefix:
`encoder.backbone.stages.{i}.operator.KronHolaBidir.`

**Default transfer is NONE for every mixer leaf and its optimizer state.**
Shape-compatible old projections alone do not authorize transfer. Non-mixer
parameters/IDs/moments/clocks are retained by the explicit migration contract.
The new mixer has these leaves, independently under `forward` and `reverse`:

| Relative parameter | Native shape |
| --- | --- |
| `q.weight`, `k.weight`, `decay.weight` | [512,128] each |
| `v.weight`, `output_gate.weight` | [512,256] each |
| `erase.weight`, `write.weight` | [512,4] each |
| `erase.bias`, `write.bias` | [4] each |
| `output_gate.bias` | [256] |
| `q_conv`, `k_conv` | [4,128] each |
| `v_conv` | [4,256] |
| `decay_scale` | [4] |
| `decay_bias` | [128] |
| `norm.gamma` | [64] |
| `cache.q_norm.gamma`, `cache.k_norm.gamma` | [32] each |
| `cache.gate`, `cache.sink` | [4] each |

There is additionally one shared `output.weight` [512,512], with no bias.
There are no old low-rank decay/output-gate hidden projections or GDN-specific
per-key/per-value erase/write gates in the new module.

## Focused acceptance gates

`dre-kron-hola/src/layer_reference.rs` contains independent plain-f64
projection, convolution, floor normalization, scalar Kron recurrence,
document-relative surprise cache selection, exact attention, affine gates,
RMS and bidirectional realignment. It does not call production scan/cache
helpers. Whole-layer tests compare actual outputs and directional finite
differences of inputs and a parameter subset, including both directional
cache norms, blend and sink, affine gate biases, convolution and shared output.
Additional layer regressions cover tiny/zero floor VJPs, dirty padding,
packed-versus-separate caches and logical256 versus numerical16 visibility.

Focused filters (run by integration owner after all slices land):

```text
cargo test -p dre-kron-hola --features cpu-oracle kron_hola_
cargo test -p dre-kron-hola --features cpu-oracle kron_floor_
cargo test -p dre-encoder kron_hola_a5_real_encoder_packed_forward_reverse_and_cache_gradients_cpu
DRE_TEST_GPU=1 cargo test -p dre-kron-hola kron_hola_whole_layer_f64_forward_and_gradients_gpu -- --ignored
DRE_TEST_GPU=1 cargo test -p dre-encoder kron_hola_a5_real_encoder_packed_forward_reverse_and_cache_gradients_gpu -- --ignored
```

The actual A5 encoder gate retains oHC/wavelet/Lngram/source banks/relay paths,
compares packed versus separate banks, tests neighboring-document isolation,
source-ID immutability and live forward/reverse cache parameter gradients.
The independent references and focused gate code are not a claim that these
checks have already run; numerical execution and real update/import gates
belong to integrated acceptance.

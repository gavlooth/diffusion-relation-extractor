# Native v10 source mixer: bidirectional KronLSTM + HOLA

**Prepared, not launched.** Native schedules use `K`
(`OperatorKind::KronHola`, `StageOperator::KronHolaBidir`). The running native-v9
trainer pinned to `ba30ca3e337f28f8a5f2ad5eefebafffa434d240` remains untouched:
no service restart, live binary swap or checkpoint mutation is authorized here.
The previous tree remains recoverable with `jj restore` from
`f706cf12a739704130a3786565143d55770d1350`; obsolete mixer documentation is not
retained as a second runtime reference.

## Sources and evidence boundary

- KronLSTM: <https://arxiv.org/abs/2610.26834>, especially Eq. (10).
- HOLA: <https://arxiv.org/abs/2607.02303>.
- Reusable Burn/CubeCL code: exact `delta-block-lm` commit
  `6231ba0ae9be3320fbe84b7888eed3b6fed6bc44`, including learned affine gate
  offsets from ancestor `880d61832bebeee502dc4b67cbce6d91942122ba`.
  Delta is a code source, **not a learned-tensor donor**.

The mixer suite passed **16 CPU tests** (8 GPU cases ignored in that invocation).
The actual A5 packed forward/reverse/cache-gradient gate passed **1 CPU test**.
Two selected local Vulkan gates passed: independent whole-layer f64 forward/VJPs
and the capacity64/span256 distant-cache/source-gradient case. All **23 focused
root cases** passed across22+1 runs. Standalone CPU Adam/extraction and a real
immutable ba30 v9 import/reload/startup-metadata smoke passed. These are not CUDA,
native-quality, full-trainer-startup, throughput or deployment certification.

The papers supply the component mathematics. Independent bidirectional ordinary
source scans, clean-source cache visibility, the twenty-stage extraction encoder,
and annotation-only diffusion are the user's extraction-specific adaptation,
not a claim that either paper published or validated this integrated system.

## Native shape and exact layer ordering

Native width is 512, with **four heads in each direction**, key width 32,
value width 64 and convolution width four. Forward and reverse own independent
projections, convolution taps, recurrent states, cache norms, sinks and blends.
For each directional document, `raw_q/raw_k/raw_v` are projected, causally
convolved and SiLU-activated features. Recurrent inputs and update are:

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

The scan owns the recurrent query scale **exactly once**. Squared L2 norm is
floored at `1e-24` before sqrt, not offset by additive epsilon; this avoids a
zero-vector sqrt adjoint singularity. State is zero at each document start.
Padding emits zero and never advances state.

HOLA uses **separate learned RMSNorms of pre-floor `raw_q/raw_k`** and stores
**original pre-floor `raw_v`**, not recurrent-normalized values. Its exact read
is softmax over eligible `q_cache·k_cache/sqrt(32)` logits and one learned
per-head sink logit with exactly zero value. The active Kron update Frobenius
surprise selects top-capacity memory; ties choose earlier directional source
positions. Selection is discrete; selected original K/V, read norms, sink and
blend retain their appropriate gradients.

```text
mixed = hidden + sigmoid(cache.gate) * exact_read
finished = RMSNorm_64(mixed * sigmoid(W_output_gate x + b_output_gate))
output = [finished_forward ; realign(finished_reverse)] W_output
```

The sigmoid affine output gate precedes value-head RMSNorm. Concatenating
256+256 then applying one 512→512 projection equals summing two directional
projections without two redundant width-512 intermediate outputs. Invalid
positions are selected to zero before projections/convolutions and after output;
`NaN * 0` is not a masking contract. Recurrent/cache arithmetic stays FP32.

## Ordinary bidirectional document visibility

Reverse **each packed document independently before convolution, scan and
HOLA**, then realign its finished features. Reversing an entire packed row would
change membership and is not implemented. Both directions reset within the same
document ranges; neither reads another document or padding.

| Setting | Native default | Meaning |
| --- | ---: | --- |
| `numerical_tile` | 16 | Kernel/replay execution tile only |
| `cache_capacity` | 64 | Retained original source KV positions per head/direction |
| `local_span` | 256 | Logical HOLA chunk length |

These settings are independent. Logical chunks begin at document-relative
directional position zero, not a packed-row offset. A query sees top-surprise
memory from earlier completed logical chunks plus causal positions (including
itself) in the current logical chunk. A numerical tile boundary cannot truncate
that prefix to 16. The immutable plan contains document/chunk topology only;
directions select independently from their own surprise and source features.

This is ordinary whole-known-source encoding, **not** the code source's SBD
noisy-token/frozen-prefix LM adaptation. No annotation, predicted label or
refinement guess enters HOLA. Earlier bidirectional source layers can already
incorporate the whole document: the network as a whole is not causal.

### Exact sparse HOLA source backward

HOLA query backward writes its existing FP32 probability and scaled logit
adjoint for each cache/local candidate slot. Source K/V backward consumes these
same scalars instead of recomputing the serial 32-term QK and 64-term upstream-V
dots. It accumulates in increasing query-position order, without atomics or
per-query workgroup barriers. Forward attention, ranking, sink reduction and
query-gradient arithmetic are unchanged.

Inversion uses `HolaPlan.map`: the source's own logical chunk slot is
`capacity + source_position - logical_chunk_start`; subsequent chunks find the
source in their compact snapshots. Selection's continuous source lifetime ends
at eviction or the document end, so inversion never reads a neighboring packed
document. The first chunk's empty cache stays implicit and directions retain
independent selections. Scratch is two FP32 scalars per candidate slot, not
dense token-by-token attention: at B8/T1024/H4/cap64/span256 this is 80 MiB
per direction during backward.


Local Vulkan acceptance retained all existing tolerances. The five HOLA GPU
gates, independent oracle finite differences, whole-layer CPU/GPU gates and
both CPU packing/visibility contracts passed. A new GPU case additionally
checks all source VJPs against f64 across nonaligned adjacent documents, two
compact snapshots, changing ranks/expiry, both directional orders and NaN
padding/adjoints. Maximum error divided by its unchanged elementwise tolerance
was 0.0990 for the existing HOLA f64 gate and 0.0458 for this new case.
Whole-layer GPU forward used at most 0.0693 of tolerance; its directional VJPs
used at most 0.0142.

One warmed, device-timestamped paired K/V-backward comparison at
B8/T1024/H4/cap64/span256, summing the two independent directions, measured
3264.036118 ms before and 67.099790 ms after on local Intel Vulkan. Both
directions' complete dK/dV arrays were bitwise equal in this fixture. This
diagnostic completed before local live-shape GPU timing was prohibited to
protect display responsiveness; it is **not a CUDA or whole-step speed claim**.
CUDA timing remains the transition owner's acceptance step. The temporary
legacy-kernel timer and error-print instrumentation are not retained.

The sparse-pair change is independent of Kron's workgroup decomposition. This
candidate keeps the original 64-lane Kron recurrence, reduction trees and
checkpoint/replay layout; the separate 256-lane cooperative experiment is not
part of this cutover. Model parameters, native checkpoint identity, optimizer,
RNG policy, packing limits and learning-rate policy do not change.

CUDA acceptance must distinguish first-use compilation/autotuning from warmed
kernel execution and whole-update wall time. Compare complete query-plus-K/V
backward, not just the source kernel, and count recovery events separately.
Profiling requires a deploy-owner-scheduled exclusive GPU window: even an
isolated output can consume the live trainer's host-memory reserve.

## Initialization, schedules and retained contracts

Input projection weights and convolution taps use `Normal(0,.02)`. Learned
erase/write biases start at zero. Output-gate weights start at zero and learned
biases at 3. HOLA RMS gains start at one, blend logits at -4 and sinks at zero.
`decay_scale=log(U(0,16))`; dt is log-uniform on [.001,.1] and mapped through
inverse softplus into `decay_bias`. Shared residual output initialization is
`Normal(0,.02/sqrt(2*encoder_depth))`. The encoder passes its **actual schedule
length**, 15 for A4 and 20 for A5, not a fixed donor LM depth.

Native schedules are `LWNKFHWNKFHWNKF` and `LWNKFHWNKFKHHWNKFKHF`; shared
configuration is `kron_hola`. Non-mixer names and initialization order remain
stable. The terminal hybrid stage retains source projections/relay K/V while its
unused relay Q/O parameters remain removed.

V10 model identity is
`multilingual_diffusion_relation_extractor_exp004_a5_kron_hola_v10`, output
`learned_output_heads_v10`, mixer `kron_hola_bidirectional_clean_source_v1`.
The live full-policy-sum commitment identity remains
`learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3`.
Use the full eligible trajectory score sum with the existing fixed action weight
and logical-document reduction, not an action-count or `horizon * 993` divisor.
The dimension-weighted compute estimate and coefficient0.01 remain unchanged;
timing is diagnostic, not a measured-common-time replacement objective.
WNet J4, compact Lngram, the extraction-specific oHC wrapper and user-overridden
K64/AdamW/no EM remain.

## Explicit immutable v9→v10 import

The only architecture import entry is:

```sh
prod_train --import-v9 IMMUTABLE_V9_BUNDLE NEW_OUTPUT_DIRECTORY
```

It launches nothing. The immutable donor is live-ba30 A5/K64/ten-call v9, not the
LM code source. A5 old prefixes are
`encoder.backbone.stages.{i}.operator.Gdn2.` and new prefixes are
`encoder.backbone.stages.{i}.operator.KronHolaBidir.` at indices `[3,8,10,15,17]`.
**Every mixer leaf and optimizer state is fresh; transfer is NONE.**
Shape-compatible old projections alone do not justify transfer.

| Relative parameter, under each of `forward` and `reverse` | Native shape |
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

One shared `output.weight:[512,512]` has no bias. The importer drops the old
`Gdn2` subtrees rather than converting any projection, gate, memory or moment.
The same extended import retains every otherwise unchanged non-mixer
value/ID/moment/clock, except declared circuit/terminal drops, Fact/energy row
subsets and fresh shared-circuit transition/group gate. The v9 donor already has
selected-label inputs; append no rows. New IDs are disjoint from every source ID
and Adam starts lazy zero/time0. Preserve loader/data/RNG/history, step/token
clocks, effective retained LR and saved Lngram optimizer profile; clear invalid
calibration/selection/quality state. See the
[complete circuit/import contract](joint_circuit.md#extended-explicit-v9-to-v10-import-contract).
There is no intermediate import, shape-based conversion, function-preservation
promise or equivalent-F1 claim. Ordinary v9 native resume is rejected.

## Replacement coverage and remaining evidence boundary

`crates/dre-kron-hola/src/layer_reference.rs` contains independent plain-f64
projection, convolution, floor normalization, scalar Kron recurrence,
document-relative surprise selection, exact attention, affine gates, RMS and
bidirectional realignment. It does not call production scan/cache helpers.
Whole-layer gates compare outputs and directional input/parameter finite
differences, including both directions' cache norms, blend/sink, affine biases,
convolution and output. Additional cases cover tiny/zero floor VJPs, dirty padding,
packed/separate caches and logical256 visibility across numerical16 boundaries.

Document-aware convolution selects a tap only for a valid token with
`document_relative_position >= lag`. This prevents reading padding or a previous
document, including the first document beginning at packed position zero.
Replacement whole-layer f64 and packed-versus-separate value/gradient coverage
exercises that convolution; it is a mixer contract, not a vendored WGPU patch.

The actual A5 gate retains oHC/wavelet/Lngram/banks/relay paths, compares packed
and separate banks, checks neighboring-document isolation/source-ID immutability
and live forward/reverse cache gradients. Formula-based parameter inventories
retain terminal source-only and trainability boundaries without incidental
hardcoded total-count pins. CPU import preserved509 parameters, initialized208,
applied2 exact row subsets and17 declared non-mixer drops, with lazy fresh Adam
state. Source checksums and retained counters/RNG/LR/profile passed exact checks.
Native quality, CUDA, full trainer startup and resource admission remain separate.

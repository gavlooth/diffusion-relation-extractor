# Multilingual diffusion relation extractor — native v10

This is the current source architecture and task contract, not a launch decision.
[PLAN](../PLAN.md#source-and-runtime-state) records pinned remote `fbfa`, undeployed
audit child `9c`, restore snapshot `d551`, immutable ba30 donor and recovery evidence.
Native-v10 recall is unmeasured. Published components and source checks do not
establish the quality or memory requirements of their integrated extraction adaptation.

## 0. Executive decisions

Read already-existing multilingual UTF-8 text and predict directed typed relations
with source mentions and optional evidence. Diffusion masks **annotations**, never
source text tokens. Original bytes and token IDs stay immutable. There is no text
generation decoder, vocabulary-output projection, rewritten surface or unseen name.

Native identity is `multilingual_diffusion_relation_extractor_exp004_a5_kron_hola_v10`,
output policy `learned_output_heads_v10`, mixer
`kron_hola_bidirectional_clean_source_v1`, commitment
`learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3`.
K64 and AdamW are fixed; there is no EM or automatic architecture conversion.

```text
raw UTF-8 + raw/NFC alignment -> SentencePiece Unigram + byte fallback
-> embedding 131072 x 256 -> projection512 -> four oHC streams
-> L W N K F | H W N K F | K H | H W N K F | K H F_2048
-> cached source banks after5/20 + once-per-source H2 mention head
-> learned per-document source-refinement/form-bank actions
-> learned component/alias selection -> bank-conditioned pair refinement
-> learned per-query continue/commit -> grounded facts + exact byte spans
```

Each executed denoiser call has two independent exact relation-query-to-all-source
reads, with graph interaction between them. Their score axes are `[B,8,M,T]`, not
source `[B,8,T,T]`; relays and HOLA do not replace either read.

## 1. Multilingual language coverage and tokenizer

Accept arbitrary valid UTF-8 without unknown-character failure; equal extraction
accuracy across languages is not guaranteed. Use SentencePiece **Unigram**, vocabulary
131072 including special/fallback bytes, `byte_fallback=true`, character coverage
0.9995, identity internal normalization, `remove_extra_whitespaces=false` and
`add_dummy_prefix=false`. Preserve case/diacritics; no transliteration, accent
stripping, case folding or NFKC substitution. NFC preparation retains a raw-byte
alignment map. Training/calibration/replay require a real `<pad>` ID, never ID0 by
default. Encoder max_tokens cannot exceed the rotary limit4096.

Embedding is `[131072,256]` followed by `[256,512]`; projected source initializes
four near-identical, trainably perturbed residual streams. No vocabulary-sized
output table is needed. All text operators exclude padding.

Tokenizer round trips, zero unintended unknown pieces, exact raw-span recovery,
byte-fallback pieces, combining marks, mixed scripts, whitespace/control characters
and logical-order RTL offsets remain required. Track per-language fragmentation,
truncation and source-grounded quality separately. Exact artifact flags, source
pins, exclusions and licences are in [tokenizer](references/tokenizer.md),
[tokenizer corpus](tokenizer_corpus.md), [data sources](data_sources.md) and
[data manifests](data_manifest.md).

### 1.3 Entity spans: supplied or predicted

`provided_entities` takes supplied logical entity IDs, optional trusted types and
one or more exact raw-byte mention spans. Pool mentions; retain supplied IDs and
learned alias choice. Pair calls start at call zero. `proposed_entities` takes no
gold IDs: run H2 once, refine full-source boundary queries, combine head and
retained proposals, link aliases and learn bank/alias utility. Preserve nested and
overlapping raw spans; string equality alone is not entity identity. At most32
predicted components yield992 ordered non-self pairs; preserve other aliases as
metadata, not an expanded pair Cartesian product.

## 2. Backbone tensor contract and layer accounting

Source streams are `[B,T,4,512]`; sixteen document-indexed relays are
`[N_doc,16,4,512]`. Native A5 is exactly twenty stages:

| One-based stage(s) | Operator | Contract |
|---|---|---|
| 1 | L | local-only attention, radius128 each side,8 heads x64 |
| 2,7,14 | W | WNet J4, five undecimated bands,8 gate groups |
| 3,8,15 | N | three independent compact Lngram injections |
| 4,9,11,16,18 | K | bidirectional KronLSTM + HOLA, independent directions |
| 5,10,17 | F | SwiGLU inner1024; early bank after5 |
| 6,12,13 | H | synchronous source/relay hybrid attention |
| 19 | H | source-only terminal consumer of relay K/V |
| 20 | F | SwiGLU inner2048; final bank after20 |

No hidden FFN follows a mixer. Non-H stages pass relays through unchanged.
Terminal H has no relay Q/O/update; relay K/V still train through source output.
Packed documents never share attention, recurrent state, wavelet edges, Lngram
prefixes or relay slots. Padding emits exact zeros and never advances memory.
Longer-document windows are at most4096 tokens with512 overlap; each is an
independent encoder document. Ownership maximizes distance from artificial edges,
with earlier-window ties; original document edges are not artificial boundaries.

### 2.1 oHC wrapper

For streams X at one position, read
`u = sum_s a_s RMSNorm(X_s)`, compute `f=F_l(u)`, and write
`X_next = Q X + gamma b f^T`, with quaternion-pair `Q in SO(4)`.
The orthogonal term alone preserves norm; the additive write does not.
Source and intermediate-relay updates both use this wrapper. Keep the linked
controller normalization, stable readout and independent orthogonality/VJP tests.
See [oHC](references/ohc.md); neither Sinkhorn mHC nor an extra-stream research
variant is an equivalent replacement.

## 3. Mixer implementations

### 3.1 Local and hybrid attention

Local source query i reads exactly its own-document inclusive ±128 window.
At H, one softmax includes that window **and all16 own-document relays**.
Intermediate relay queries read every valid own-document source position and all16
relays with one softmax. Separate learned source/relay projections use8 heads x64.
Both outputs consume the same pre-stage state, so there is no extra same-stage
source-to-relay-to-source pass. Relays have no source offsets or source RoPE
positions and can never be pointer/evidence targets. Production uses windowed
storage, not dense source T-by-T scores. Dense masked short-sequence references
remain independent oracles. See [local attention](references/local_attention.md),
[relay attention](references/relay_attention.md) and the
[relay equations](SPEC_v1_3_correction.md).

### 3.2 Dynamic wavelet

WNet uses fixed db10/20-tap, symmetric-boundary, undecimated J4 bands
`[A4,D4,D3,D2,D1]`, each `[B,T,512]`. With8 groups x64 channels,
`WaveMix(U) = ([sum_j sigmoid(U W_g+b)_j * B_j(U W_i)] * (U W_v)) W_o`.
Independent sigmoid gates and value multiplication are essential, not softmax
scale competition. Preserve length, document boundaries and independent f64
forward/gradient references. [WNet](references/wavelet.md) defines filters and
adaptation; coarse receptive support is not exact distant-token retrieval.

### 3.3 Latent n-grams

Each N projects512 to256 bits, split into64 routes of4 bits. A symbol is
`a[t,r]=sum_j 2^j * 1[(U W_q)[t,r,j]>0]`, with16 values. Exact suffix addresses
are `g_n[t,r]=r*16^n + sum_i a[t-n+1+i,r]*16^i`, for n=2,3. Tables are
`[16384,8]` and `[262144,8]` per module; concatenate64 width8 routes to512,
then context-aware readout. This is hidden-state addressing, not tokenizer hashing;
representation collisions remain possible despite collision-free code addresses.
Use the counterfactual surrogate, not a naive STE. Preserve document-prefix resets,
bidirectional smoothing and saved table optimizer groups. [Lngram](references/lngram.md)
defines the exact readout, surrogate and independent address/gradient oracles.

### 3.4 Native bidirectional KronLSTM + HOLA

Each direction has4 heads/key32/value64 and its own projections, width4 causal
Q/K/V convolutions, SiLU, state and cache. Floor-normalize recurrent Q/K/V as
`x/max(norm2(x),1e-12)`, flooring squared norm before sqrt, not adding epsilon.
Per head:

```text
alpha = exp(-exp(decay_scale) * softplus(W_decay x + decay_bias))
beta = sigmoid(W_erase x + b_erase); c = sigmoid(W_write x + b_write)
S_bar = diag(alpha) S_prev
z = c - beta * k^T S_bar v
S = S_bar + z k v^T
hidden = S^T q / sqrt(32); surprise = norm_F(z k v^T)
```

HOLA uses separate learned RMS norms of pre-floor raw Q/K, original raw V and a
learned zero-value sink. Reads combine earlier completed-chunk top-surprise memory
(capacity64, earlier-position ties) with the current logical256 chunk's causal
prefix. Numerical tile16 changes execution, not visibility. Mix
`hidden + sigmoid(cache.gate)*exact_read`; apply affine sigmoid output gating
**before** value-head RMSNorm. Independently reverse each packed document before
convolution/scan/cache and realign; concatenate directional width256 outputs,
then bias-free512-to512 projection. Recurrence/cache arithmetic is FP32.

Only ordinary clean source enters memory, never labels, guesses, relays, padding
or neighboring documents. This bidirectional extraction adaptation is not the code
source's noisy-token/frozen-prefix LM composition. Input/taps use Normal(0,.02),
residual output std `.02/sqrt(2*actual_depth)` (depth20), erase/write biases0,
output-gate weights0/bias3, cache blends-4/sinks0 and RMS gains1.
[Kron/HOLA](references/kron_hola.md) supplies initialization details, exact leaf
shapes, component citations and code pin `6231ba0ae9be3320fbe84b7888eed3b6fed6bc44`.

### 3.5 SwiGLU

`F(x)=W_o(SiLU(x W_g) * (x W_v))`, with input/output width512.
Only final F20 has inner2048; F5/F10/F17 retain1024.

## 4. Early/final source feature banks

Read source-only `[B,T,512]` banks after5/20 and independently project each to
K/V `[B,8,T,64]` once. Keep training caches attached to autograd. Every executed
call runs S1(early), graph interaction, then S2(final), with independent Q/K/V/O.
Each head computes `softmax_t(q_i k_t / sqrt(64) + document_pad_mask) V` over
**every valid source position**. There is no key sampling, top-K retrieval, relay
substitution or source-global self-attention. Chunking M preserves candidates and
order. Zero queries skip reads; empty/all-padding sources are invalid rather than
all-negative-infinity softmax inputs. [Relations](references/relations.md) defines
pooling/graph/read contracts; remote-needle and both-bank gradient tests stay.

## 5. Source boundaries, queries and schema

Half-open `[start_byte,end_byte)` offsets always address original UTF-8 character
boundaries. Every source token plus NONE is legal in the pointer domain; other
packed documents and padding are masked. Conditional in-piece byte heads cover
every raw character boundary, with no byte-width truncation; NONE has byte0.
Starts/ends remain coherent alternatives from one mention, never independent gold
cross-products. Invalid/reversed spans are not clamped, snapped or repaired.

Source queries use `max(64,ceil(10*T/29))`, an exact integer training-derived
99.9th-percentile density, not a validation-fitted cap. H2's measured width/density,
conditional-byte alternatives and score cutoff retain their recorded training-only
provenance. Its soft prior uses all enumerated scores and does not truncate legal
pointer support. [Pointer coordinates](references/span_pointer.md) and
[mentions-first selection](references/a5_mentions_first.md) define exact behavior.

Requested schema is distinct from document identity, language and calibration
namespace. Apply its legal domain, including NO_RELATION, before normalization,
events, proposals, commitments, Fact, energy and projection. Only an explicitly
single-default-schema bundle can omit schema. Never strip native namespace
prefixes or equate similarly named properties. Unknown/partial-source annotations
stay unknown; supplied IDs are supervision/evaluation metadata, not policy inputs.

## 6. Learned refinement and exact probability

Ten calls remain available. Per-document continue/form-bank actions control layout;
per-query continue/commit actions control absorption. Preserve pair-call capacity,
report cap-forced completion separately and never impose singleton readiness or a
batch-wide vote. Head/retained proposals feed learned component and alias utilities.
Fact uses exact selected-label features; compatible learned assertion-group
admission and representative utility replace transitive Duplicate/max-Fact policy.
Empty assertion/group tensors retain zero rows.

The normalized K64 circuit uses one shared transition and full two-axis group
gate with unrestricted leaves and stable log arithmetic. Full legal support,
impossible-evidence zero mass and exact conditional inverse-CDF proposals remain;
no argmax fallback, best-of-N or hidden retries. Pair RNG keys use stable
source/schema/selected raw spans plus call/field/update/occurrence, not bank rank
or physical layout. Actions have a separate replayable stream.

For supervised event G, optimize `log Z(E_loss)-log Z(E_loss AND G)`.
Unknown fields are summed out exactly; disjoint alternatives are a union, so
multi-label loss is `-log(sum p_label)`, not average label NLL. Supplied-only
likelihood evidence excludes generated commitments; observed neural potentials
retain exact stop-gradient semantics. Zero-probability positive-weight gold gives
infinite NLL, not clipped/dropped supervision. Impossible conditioning follows
nonfinite handling. [Joint circuit](references/joint_circuit.md) retains equations,
evidence sets, stable reductions, sampler, dependence and independent oracles.

## 7. Energy guidance versus exact constraints

Mandatory validated frozen rules are always enabled, including with `--energy off`.
Energy-off bypasses learned energy features. No ineffective final energy reranking
or untrained soft-type channel remains. Complete trusted types and rule exceptions
are respected; uncertain predicted types are not hard facts. Exact projection may
keep or reject a committed positive label, never replace it with another label.
Frozen ontology provenance, namespace separation, solver limits and known qualifier
limitations remain in [guidance](references/guidance.md). No live ontology fetch is
needed to load a checkpoint.

## 8. Training objective and optimizer state

One deterministic1:1 gold-bank or predicted-bank episode per input document retains
supervised relation learning even when a predicted endpoint is absent. Joint NLL
uses equal available-call `/10D` weighting, not separate phase averages or realized
mask-fraction/ELBO weights. Preserve conditional-byte/evidence/mention/boundary,
Fact/Duplicate/linker/energy and baseline tasks with their known masks, coefficients,
reductions and detach rules. Candidate-ranking loss precedes discrete selection;
no gradient passes through top-K/argmax. Fact inputs are detached; supervised
boundary/query/source and Duplicate query/source paths retain their specified gradients.

Action features and advantages are detached. Sum the complete eligible trajectory
policy scores with `refinement_action_loss_weight / D`; do not divide by realized
decisions or `horizon*993`. Only baseline MSE averages eligible non-cap decisions
within each owner document. No policy gradient escapes `denoiser.refinement_actions`.
Unknown-owner/cap-only records supply no action supervision. The source-known
candidate-quality surrogate is pre-Fact/projection, semantically deduplicated, not
native emitted-graph F1. Preserve its dimension-weighted compute proxy and0.01
coefficient, not measured wall seconds. [Action equations](references/a5_mentions_first.md)
retain the full estimator and reward definitions.

Preserve saved Adam/LR profiles, lazy initialization, parameter-group ratios and
resume clocks. Indefinite continuation captures effective LR once and ordinary
resume reuses it. Source/options/checkpoint changes require explicit recorded
workflows, never silent resets. The
[immutable v9 import](references/joint_circuit.md#extended-explicit-v9-to-v10-import-contract)
classifies exact copies, drops, row subsets and fresh state, preserves retained
IDs/moments/clocks, gives disjoint fresh IDs lazy-zero/time0 Adam, and clears invalid
calibration/selection. Fresh state reaches time1 on its first real gradient.

## 9. Non-generative inference contract and output

`extract --bundle DIR [--schema ID] [--entities MENTIONS.json] [--input FILE]
[--report FILE] [--energy on|off]` emits annotation IDs, labels, probabilities and
source offsets. Entity records retain `id`, primary `span` and all `mentions`.
Relations retain `subject_entity_id`, `object_entity_id`, exact selected
`subject_span`/`object_span`, `predicate_id`, `fact_probability`, `raw_score`,
`calibration_status` and evidence spans where available. Each selected span must
belong to its referenced entity group. Optional surfaces are raw-byte slices,
never generated text. Verify `source_text_unchanged` against bytes and token IDs.

`fact_probability` is the raw Fact sigmoid, not calibrated confidence. The selected
label's raw score uses its **last-executed** circuit conditional given selected
endpoints, excluding its own R commitment; do not replace the sampled label with
argmax or reuse an old writing posterior. Calibration is validation-only and bound
to exact model/posterior identities; old-policy calibration is invalid.
[Calibration](references/calibration.md) defines diagnostic fit and rejection rules.

## 10. Data and evaluation

[Relations data](relations_data.md) retains conversion, licences, frozen manifests,
source coverage, heldout/family exclusion, known negatives and checked-diagnostic
binding. Primary evaluation is strict source-rated TP/FP/FN/F1: proposed mode uses
selected raw spans, provided mode supplied IDs. Unknown/unmapped outputs are
unscored, never fabricated negatives. Compare only identical cohort/evaluator
identities, row occurrences and query-count rules; carry finished-document counts
forward in variable-horizon curves without inventing calls. Report mention/pair
coverage, language/source slices, grounding, calibration and exact constraint
violations separately. Frozen test is not fitting/selection data; checked sets are
non-selection diagnostics, with historical overlap disclosed.

The retained54-row/287-gold baseline is TP28/FP14/FN259, validation identity prefix
`f1c5`. Historical16 lost =7 wrong-R +3 Duplicate +3 component-cap +3 alias choice.
All four structural repairs stay; v10 recall is unmeasured. Historical v6@9600 is
not new v9 quality evidence. [PLAN](../PLAN.md#recall-evidence-and-validation-discipline)
retains immutable evidence locators and source recovery facts.

## 11. Numerical and safety tests

Keep independent component f64 forward/VJP oracles, finite differences for smooth
paths and the independent Lngram surrogate oracle for discrete addressing. Current
coverage includes dense local/relay/S1/S2 references, clean-document cache and packed
isolation, both-bank gradients, circuit event/zero-mass/observed-gradient checks,
indexed sampling, bytes/grounding/schema, detached actions, empty groups, optimizer
and immutable checkpoint/import/reload safety. [PLAN numerical rules](../PLAN.md#focused-verification-contract)
and [precision](references/precision.md) define tolerances and component-gated
BF16; masked outputs/gradients remain exact zero. Existing checks are not native
quality, full-startup or resource acceptance. Integration alone runs the requested
targeted CPU batch; this documentation change runs no checks or GPU work.

## 12. Parameter and execution invariants

Preserve all719 native parameter names/shapes/IDs, model identity, constructor and
serialization containers, including the five floating-consumed biases. The import
ledger is509 exact +2 row-subset +208 fresh records. Mathematical redundancy and
three nonzero diagnostic groups do not establish per-leaf deletion safety.
CPU implementations/features, meaningful safety tests and independent oracles stay.
Allocation failure recovery never serializes model/Adam state from a failed GPU
context; exact recovery/admission and heartbeat/operator behavior belong to the
protected [production record](benchmarks/prod_training.md).

## 13. Configuration snapshot

The saved native configuration and exact per-block descriptors are the schema,
not a second illustrative YAML interface. Require20 blocks,10 available calls,
A5 mention head, output-v10/model/mixer identities, K64, schema domains and the
saved tokenizer/ontology/policy hashes. Native resume rejects older identities;
only explicit `prod_train --import-v9` prepares a new output and launches nothing.
CPU-only accounting uses `param_count --bundle NATIVE_V10_BUNDLE [--json]` or
`--config NATIVE_CONFIG.json`; a bundle inventory retains stored parameter IDs.

## 14. Component sources and adaptation rationale

The component references retain exact sources: [SentencePiece](references/tokenizer.md),
[oHC](references/ohc.md), [WNet](references/wavelet.md), [Lngram](references/lngram.md),
[KronLSTM/HOLA](references/kron_hola.md), [Longformer/local](references/local_attention.md),
[ETC/relay](references/relay_attention.md), [circuit](references/joint_circuit.md),
[relation reads](references/relations.md) and [guidance](references/guidance.md).
Papers define internals; this document defines their allocation and extraction
contracts. Bidirectional clean-source scans, compact memory, four-stream relay
storage, asymmetric exact source reads, annotation-only diffusion and learned
selection are explicit project adaptations, not claims of a published integrated
model or equivalent decoding/quality. Optimizations preserve those contracts and
independent reference behavior; historical alternative generations are not runtime
choices.

# Native relay attention

## Sources and adaptation

- [Longformer](https://arxiv.org/abs/2004.05150): local windows plus global connectivity.
- [ETC](https://aclanthology.org/2020.emnlp-main.19/): global-token roles distinct from source positions.
- [Pinned Longformer implementation](https://github.com/huggingface/transformers/blob/59eed1a6ba3566d5d4e8bec23bc1a21bfbda3e84/src/transformers/models/longformer/modeling_longformer.py): separate projection/masking reference.

The16-slot persistent four-stream sidecar, stage allocation, oHC writes and
terminal source-only consumer are extraction adaptations, not a faithful
reproduction or promise of exact arbitrary distant-token retrieval.

## State and equation

Native A5 is `LWNKFHWNKFKHHWNKFKHF`. Source streams are `[B,T,4,512]`; relays
are `[N_doc,16,4,512]`, indexed independently per packed document. L1 is local-only;
H6/12/13 update source and relays synchronously. H19 reads source/relay K/V for
source output but has no relay Q/O/update. Non-H stages pass relay state through.
Relays have neither raw source offsets nor source RoPE positions and cannot be
pointer, evidence or span targets.

For source query i, `W(i)` is its own-document inclusive±128 window; G is its16
own-document relays. Source i reads `W(i) union G`. Intermediate relay queries
read all valid own-document source positions and G. Both branches consume the
same pre-stage state: no same-stage source→relay→source shortcut.

Independent source Q/K/V/O and relay K/V (plus nonterminal relay Q/O) use8 heads
of width64. For each allowed row:

`Y_i = concat_heads(sum_j softmax_j(q_i^T k_j/sqrt(64)+mask_ij) v_j) W_O`.

Window and relay keys share **one softmax**, never two normalized outputs added
together. Padding/foreign documents are excluded before normalization. Each
nonterminal branch enters its own oHC write `X_next=QX+gamma*b*f^T`, sharing the
stage controller parameters. Orthogonality applies to Q alone, not the additive
write. Terminal returned relay state is its unchanged input.

## Layout and complexity

Intermediate score work is `T*(257+16)+16*(T+16)` per document/head, linear in T
for fixed radius/relay count. Terminal H omits the relay-query term. Production
does not allocate source `[B,8,T,T]`; dense masked short-sequence implementations
are independent oracles only. Neither relays nor HOLA replace the denoiser's two
exact all-source reads over banks after5/20.

Relay queries batch over execution documents with logical scores
`[D_exec,8,16,T_physical+16]`. Document row/start/end/valid/outside metadata masks
foreign source and padded documents. The execution axis flattens real documents,
then pads capacity; appended empty physical rows are not documents. Document-local
source positions restart RoPE; relay Q/K are unrotated. Padded relay outputs and
parameter/input gradients are zero.

Materialize the full boolean attention mask before backend reads; broadcast
stride-zero masks are not equivalent physical storage. Custom backward accesses
actual upstream/output strides. Source/relay launch grids split work over X/Y,
flatten coordinates and terminate excess groups before metadata/barriers.

## Numerical and consumer requirements

- Compare local/hybrid forward and full VJPs with independent dense masked f64
  references, including nonuniform transposed upstreams and packed/padded inputs.
- Check the single window-plus-relay normalization and synchronous branches.
- Require source-only losses to reach earlier relay state/learned initialization;
  a final-relay auxiliary loss must not hide a disconnected relay-to-source path.
- Compare terminal source values, source/relay adjoints and all six retained
  projections against the independent full-module source-output reference.
  Terminal K/V must train; absent Q/O are not parameters to restore.
- Retain document-padding/rotary equivalence, dense mask layout, actual split-grid
  geometry,512-document last-element backward coverage and remote two-hop checks.
- Preserve exact stage descriptors, source-only banks and byte/token immutability.

The explicit immutable v9 import drops obsolete terminal Q/O/state, retaining the
native projections. These component requirements are not test-run, quality,
throughput or workload-admission claims. [PLAN](../../PLAN.md#focused-verification-contract)
defines tolerances; [precision](precision.md) defines backend arithmetic.

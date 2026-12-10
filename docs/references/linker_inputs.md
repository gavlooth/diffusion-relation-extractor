# Same-entity linker inputs

Extra adaptation H176, from Rust branch `linker-inputs` and its registered design
`experiments/ledger/H176-same-entity-linker-reads-each-input-at-its-own-scale.json`.
This is kind B in the [PyTorch port plan](../pytorch_port_plan.md): the trained
linker is embedded exactly at warm load. It groups source mentions after the
circuit; it does not choose facts, EMPTY, or their scores. Properties D1–D10 of
[soft diffusion](soft_diffusion.md) are unchanged.

## Readings

The pool remains the first token, last token, and strict-interior mean, with a
zero interior for mentions of at most two tokens. Each block `v` has RMS `rho`
and a learned exponent `beta`: its reading is `(v / rho) rho^(1 - beta)`.
`beta=0` reads the original block; `beta=1` reads its RMS-normalised direction.
The trainer projects the three exponents into `[0,1]` after each neural update.
Fresh exponents start at one; snapshot 12400 loads them at zero.

RMS is calculated after dividing by the largest absolute coordinate. Empty
blocks use unit divisors before any root or logarithm. Their reading and log RMS
are zero, and their empty-block flag is one. An exact-valued expression at
`beta=0` keeps the original vectors while differentiating the same scale formula.

Pair inputs are symmetric: sum, absolute difference, and product. Besides the
vector pairs, the first layer reads the original 24 lexical numbers. Four kinds
also get separate two-GELU-layer readings, each one mention block wide:

| Kind | Inputs |
|---|---|
| Text match | Exact, folded, acronym, shared single token, alphanumeric match |
| Overlap | Trigram, token, byte, word, and character Jaccard/IoU |
| Token gap | `log(1 + gap)` |
| Block size | Pair sum, absolute difference, and product of three log RMS values and three empty-block flags |

The 14 distance buckets remain only in the original 24-number reading, as H176
requires until a separately fitted replacement reproduces the old scores and
groups. There is no bucket input to the widened gap reading.

## Layers and weights

At width 512 the join has 6,680 numbers. Each hidden layer has 7,168 units: the
join rounded upward to complete groups of 512. GELU precedes independent
LayerNorm in each group. Dropout is removed, as in H176.

The implementation splits the wider matrices into their first group and added
rows/columns. This retains the names **and shapes** of every existing Python
parameter under `same_entity_linker.mlp.{first,first_norm,second,second_norm,output}`.
The extra matrix blocks and the four number readings have new parameter names;
`new_parameter_names()` lists them for the model's load report. The new
connections into the first group and the added output weights load at zero.
The other added units have ordinary activations, so the first update trains the
connections and the following backward pass trains the readings themselves.

Unlike the Rust implementation's per-mention first-layer sum, the original
first-group matrix multiplication is left intact. This avoids changing its
rounding and makes small float64 warm-load comparisons bit-for-bit equal.
`forward(source, mentions, pairs)` and `LinkProbabilityCache` are unchanged.
Only requested endpoints are pooled; lexical metadata is prepared once and
pair inputs are formed in the existing execution tiles.

## Checks

`tests/dre/head/test_linker_inputs.py` compares the old equation with warm-loaded
probabilities, checks finite values and gradients for tiny, large, and empty
blocks, checks numerical derivatives, and verifies that the new parameters
receive gradients after one update. Its reference checks replay the recorded
real mention inventories from all three documents, compare their groups, and
check full-model load accounting. These are linker checks, not a new extraction
quality or training result.

On dgx CPU with two threads, the small float64 replay was exact. Across 136
recorded real pairs, the largest fp32 probability difference was `6.56e-7`,
and all three documents kept the same groups. One forward took 0.042 s for
the old equation and 0.607 s for H176. The linker has 100,380,164 parameters
against 2,637,313 previously.

A separate six-pair, full-width CPU AdamW update took 0.069 s forward plus
0.365 s backward/update; the old equation took 0.005 s plus 0.369 s. These
single cold updates include optimizer initialization and are not throughput
estimates. Process peak host memory was 2.67 GiB (old: 0.82 GiB). The following
backward pass gave finite gradients to every new parameter; the summed first
widening-layer gradient norms were `7.80e-4`. No GPU, largest-inventory,
hardest-batch, long fit, or new extraction quality result is reported here.

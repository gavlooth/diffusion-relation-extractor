# Graph energy and frozen ontology rules

Native labels are exact joint conditional samples and become immutable on
commitment. Energy is a learned Fact input and a gold-versus-corruption ranking
objective, not a second sampler, relabeling pass or best-of-N decoder. Mandatory
hard ontology rules remain active with energy off or on.

## Energy definition

For source-conditioned pair features p_i and label distributions Z_i:

```text
E_d = sum_i (W_local p_i + b_local) · Z_i
    + sum_({i,j} sharing an entity, i<j) Z_i^T S Z_j
    + sum_(nonmandatory structural factors f) w_kind(f) f(Z)
S = (W_pair + W_pair^T)/2
```

Every real slot/unique non-self edge counts once; packed documents and padding
never interact. Projections, factors and differentiable reductions are FP32.
Three learned coefficients, initialized zero, correspond to antisymmetry,
exclusion and functional cardinality. They are learned features, not universally
positive penalties. Quadratic rule terms preserve exceptions and distinct
canonical-target semantics. Soft maximum-one cardinality is supported; higher
soft cardinalities are rejected, not approximated. Hard maxima can be any
nonnegative value.

There is no soft-type energy coefficient. Coarse NER tags are not complete
Wikidata closures. Hard types apply only when both endpoints have complete,
compatible Gold/Provided type facts; missing/incomplete/predicted types stay unknown.

## Native flow and energy off

Extraction, native validation and calibration share exact proposals, learned
boundary/Fact/group/representative decisions and one hard projection per retained
document. Fact receives local energies for every native label and four incident
terms: bilinear edge, antisymmetry, exclusion, cardinality. An edge's full term is
incident on each endpoint. Fact detaches inputs; its loss does not train energy.

Energy-off bypasses local projection, compatibility gathers and soft-factor work.
Fact energy channels are exact constant zeros; rank loss/cache, proposal readback
and rank RNG draws are absent. Hard constraints and exact sampling are unchanged.
The saved policy fingerprint binds the toggle; zeroing a trained Fact input at
inference is not an equivalent independently trained no-energy variant.

Pair features pool cached final-source features using raw-cover overlap, once per
unique directed pair. Supplied-pair ranking retains the original rated labels
when decoded Fact contexts differ. Source-query documents invent no ranking
labels. Learned links are not string-equality rules; self-pairs are not inherently invalid.

## Ranking loss and categorical computation

`softplus(margin + E(gold) - E(corrupted_graph))` changes one eligible known slot
per document to a non-gold in-schema label drawn from detached circuit proposals.
Exclude all co-gold labels. Unknown slots use detached proposal context, not
fabricated negatives. No eligible corruption returns graph-free zero. Scale the
per-document sum by `energy_rank_weight / logical_documents`.

Discrete selected-label output features gather the symmetric compatibility entry
at `[label_i,label_j]` and compare factor label indices directly, with gradients
attached when requested. Do not build one-hot edge tensors. The categorical rank
path requires target metadata proving one label per real slot and no unknown
posterior context; multi-label/soft contexts retain the polynomial distribution
path. No tensor-value heuristic converts a distribution to a category. Dense
one-hot and categorical values/gradients are mathematically equal; arbitrary
FP32 accumulation order is not bit identity. Storage is
`O(BMC+C²+E+F)` rather than `O(BMC+C²+EC+F)`; this is not a measured allocator peak.

## Frozen ontology provenance

[`data/ontology_constraints/manifest.json`](../../data/ontology_constraints/manifest.json)
pins raw property JSON revisions/SHA256, mappings, training shards, thresholds
and output hashes. Frozen definitions are saved in checkpoints; loading needs no
live fetch. Namespaces `sredfm`, `redfm`, `redocred`, `webred`, `klue` remain
separate. KLUE has no published mandatory rule source here and an empty hard list.

Only nondeprecated P2302 statements with mandatory P2316=Q21502408 become hard.
Retain P2303 exceptions. Translate supported type domains/ranges, unconditional
single-value cardinality and same-namespace conflicts-with; record unsupported
qualifiers/scopes rather than flattening them into global rules. Missing property
JSON (including P450's recorded404) creates no invented rule. **Q21510862 is
symmetric, not antisymmetric**; see its
[primary JSON](https://www.wikidata.org/wiki/Special:EntityData/Q21510862.json).

Training-only review candidates require≥1000 positive pair/label observations,
≥100 structural opportunities and zero violations. Type coverage must be100%.
Reverse-edge/cardinality absence needs exhaustive Re-DocRED; silver/rated-pair
absence is not a negative. Same-pair exclusions reject any observed co-label.
No candidate activates itself or reads validation/test. Deliberate source refresh
uses a new snapshot directory, not overwriting a checkpoint's source evidence.

## Hard projection

Canonical IDs are separate from output IDs. Same canonical targets count once
for cardinality; absent canonical IDs use supplied identity. Learned groups and
trusted canonical equality share one transitive equivalence for structural rules,
which are rechecked after grouping. Type certainty/exceptions still come from
original trusted source facts; equality alone does not make a self relation invalid.

Native committed positives have exactly one permitted predicate. Exact projection
lexicographically maximizes kept Fact-probability mass, kept count, then positive
relation log-posterior. NO_RELATION scores are not utility. Underflowed positive
scores remain admissible. Rejection is the only repair to a conflicting committed
predicate; no label replacement or source-span mutation is allowed.

Components derive from actual interacting mandatory factors. Default limits are
10 slots and65536 assignments per component/document, with checked multiplication
and deterministic reservation. Limited search greedily extends a hard-valid subset
in descending Fact probability/index order and reports local conflicts, not a
proof of global infeasibility. Output reports exact versus limited search honestly.
Invalid metadata returns an error, not a panic.

Dedicated CPU workers preserve indexed result order. Compiled-rule caches key
complete declarations/labels; factor caches include topology/full entity facts,
remapping packed offsets each call. Changed canonical IDs, certainty, exceptions
or labels cannot reuse stale factors. This is not permission to disable hard rules.

The extraction CLI accepts `--energy on|off` and ordered `--entity-facts FILE`.
Hard rules come from the saved bundle, not replacement CLI declarations. Only
mark a supplied type closure complete when it is complete for the required ontology.

## Native shape and import

`energy.rule_weights:[3]` is antisymmetry/exclusion/cardinality. Fact's first
weight is `[H+3R+27,512]`. Explicit v9 import keeps old energy rows `[1,2,3]`
and removes old Fact input row `H+2R+20` from weights/both moments, retaining IDs/
clocks. Native initialization constructs the current widths directly; ordinary
resume never transforms them. See the [import ledger](joint_circuit.md#extended-explicit-v9-to-v10-import-contract).

## Independent assertions

Retain actual energy-off/on Fact sensitivity, bypass of nonfinite disabled
parameters, zero rank loss/gradients/RNG when off, real support for all three
coefficients, and dense/categorical value/gradient/RNG comparisons. Hard projection
must match independent exhaustive small-graph enumeration, preserve committed
labels, reject only trusted complete incompatible types, honor exceptions and
remain hard-valid under limited search. Grounding and probability guards stay.
[Precision](precision.md) and [output safety](custom_op_pattern.md) retain indexed
view/empty-reduction requirements; these checks are not native quality evidence.

Sources: [Wikidata constraints](https://www.wikidata.org/wiki/Help:Property_constraints_portal),
[single value](https://www.wikidata.org/wiki/Help:Property_constraints_portal/Single_value),
[type](https://www.wikidata.org/wiki/Help:Property_constraints_portal/Type),
[value type](https://www.wikidata.org/wiki/Help:Property_constraints_portal/Value_type),
[conflicts with](https://www.wikidata.org/wiki/Help:Property_constraints_portal/Conflicts_with).
Energy-based diffusion motivates the adaptation; this small explicit solver is
not a reproduction of FactorDLM's exact semantic-loss machinery.

# M13 — graph energy and exact ontology rules

Implements SPEC v1.3 §7.1–§7.2, the §8.1 energy ranking objective, and the A9 comparison in §10. The mandatory hard rules are always enabled (user decision, 19 October 2026); only the energy is switchable, so A9 compares energy off and on with the hard rules active. This is a relation-annotation model, not a text-generation model. Differentiable energy tensors and accumulations are FP32 on Vulkan and CUDA; final categorical graph ranking accumulates FP32 model terms in ordered host FP64.

## Definitions and choices where the spec leaves an option

`energy_guidance.rs` uses the existing source-conditioned pair representation `p_i`, which already contains both entity vectors, their interaction, source-bank information, distance/direction and mention confidence. The energy is

```
E_d = sum(i in document d) (W_local p_i + b_local) · Z_i
    + sum({i,j} sharing an entity in d, i < j) Z_iᵀ S Z_j
    + sum(nonmandatory ontology features f in d) w_kind(f) f(Z),
S = (W_pair + W_pairᵀ) / 2.
```

Each real slot and each unique non-self entity-sharing edge contributes once. Padding and packed documents never interact. There is no second Transformer and no additional whole-graph network: the optional small-graph term is zero. The learned symmetric bilinear compatibility is the simplest pair factor; direction is already encoded in each candidate's pair representation and label. The four learned soft-feature coefficients correspond to type incompatibility, antisymmetry, label exclusion and functional cardinality. They start at zero and are trained, not asserted to be universal positive penalties. A nonmandatory declaration never masks a label.

Soft features are sparse linear or quadratic polynomials. A forbidden known-type label contributes `Z_i[r]`; a reverse-label or incompatible-label pair contributes `Z_i[r] Z_j[q]`; a functional maximum-one rule contributes this product for distinct targets of the same anchor. The shipped Wikidata single-value rules all have maximum one. Exact hard cardinalities support any nonnegative maximum. The soft-feature compiler rejects an unsupported higher cardinality rather than changing its meaning.

`EnergyTopology` uploads unique edge and document indices once per episode. `EnergyGuidance::forward` returns one sum per nonempty document; it is differentiable in its soft labels and parameters. `gradient` is its exact analytic derivative, checked independently against central finite differences and Burn autodiff. This avoids a nested inference backward pass, while computing the same first-order correction. Nonmandatory features have the corresponding analytic derivatives too.

The default energy use is a final ranking pass over four finished graphs (configurable from two to eight). The first proposal uses final posterior MAP scores; the others add independent Gumbel perturbations to final log probabilities. This produces model-plausible alternatives without rerunning the source encoder. Each proposal is first passed through the exact constraints when enabled; the resulting finished graphs are then ranked by energy. Reversing that order would let a subsequent projection erase the energy choice. Duplicated proposals are allowed; they do not invent diversity when the posterior is certain.

Finished energy candidates are categorical one-hot graphs. Their ranking evaluator gathers the selected
local score and symmetric compatibility entry for each edge, instead of multiplying an `edges × labels`
one-hot matrix by the dense compatibility matrix. The local projection and compatibility are prepared once
for all candidates. Final ranking reads back the unreduced FP32 local/edge terms, then sums each document
on the host in FP64: local terms in slot order, edge terms in topology order, and weighted integer counts
in feature order. The expanded one-hot reference uses this same final-ranking definition. Equal energies
select the lowest candidate index. No GPU atomic document sum or FP32 weighted-count rounding decides
the final graph. Training and optional per-step soft-label guidance retain their differentiable parallel
GPU reductions. A 256 MiB / 16-entry capped LRU cache
reuses uploaded soft-factor index templates only for identical declarations, labels, full entity facts,
packed slot mappings, shape and device; disabling energy bypasses the cache.

Resolved masked pointers may map thousands of distinct query slots to the same endpoint pair. Expanding
their categorical soft factors would create hundreds of millions of terms. Ranking instead counts active
features exactly with checked integer statistics: reverse-pair products for antisymmetry, and
`(total² − sum(bucket_count²))/2` for exclusion (label buckets) or functional cardinality (canonical-target
buckets). Alias targets, exceptions, duplicate label declarations and every distinct query-slot combination
retain their original contribution. Expanded categorical factors count active terms by feature before
applying weights, identically to the grouped shortcut. Counts and FP32 learned coefficients are converted
to FP64 before multiplication, then added in type/antisymmetry/exclusion/cardinality order.
Soft-factor lists remain in training and enabled per-step soft guidance, where categorical counts would be wrong.
The posterior-policy fingerprint records this ranking precision, reduction order and candidate-index
tie rule, so fits produced under the former FP32 document-ranking policy are not silently reused.

Native validation overlaps independent documents on the same eight-worker nice CPU pool used by exact
components; nested solves do not create a second pool. Workers share immutable model/tokenizer state and pass
entity facts per call. Each document still enters the public extraction implementation; ordered aggregation
preserves the same integer metrics, native subset, three modes and selected-mode F1. No GPU processes are added.

Optional per-step guidance is off by default. The selected live logits receive

```
logits_corrected = logits - lambda * temperature * dE/dZ.
```

The ordinary scheduler then applies its one softmax at `temperature`, giving exactly `softmax(logits/temperature - lambda*dE/dZ)` before its partial-progress blend. Stopped slots are not denoised again; their current posteriors still participate as neighbors in the full energy derivative. This is the spec's approximate logit correction, not exact conditioned sampling.

The energy changes relation labels, not source bytes or entity strings. In the proposed (source-boundary, EXP-004) mode, the refinement rounds fill pointers and relations jointly and no entity masks are applied before the pointers resolve. After the last round, the actual decoded subject/object byte intervals define the mention identities; entity-sharing edges, hard type and exact factors and energy ranking are built from those identities per output triple. Energy pair features for those mentions come from the existing pretrained `PairEncoder` on the cached `H_final`: each decoded interval is aligned to tokens with the same raw-cover/token-overlap rule as provided mention pooling, features are computed once per unique decoded ordered pair (not for all ordered pairs of decoded mentions) and gathered back to every query that decoded it (duplicates kept), and no extra encoder pass runs. Invalid queries get zero energy features and are forced to `NO_RELATION`. In a provided batch with a partially observed slot (a supplied entity next to an unobserved role), only the affected queries use decoded spans for their `FactOutputDecider` energy context; the provided-mode rank loss keeps the original rated pairs, given IDs and native relation labels, computing the original `model.energy.local` projection of the provided pairs once in FP32 when any role is scored (profiled as `original_provided_rank_projection`) and reusing the feature projection when none is. The provided mode uses the same `PairEncoder` features as provided-half training; no energy loss is trained on source-query documents. `NONE` has no emitted relation and invalid queries stay absent. Subject/object equality of span or entity alone never drops a fact; only a relation-specific hard rule can repair it (see "Final hard projection of learned facts"). Identical surface text is never a merge rule: mentions are grouped only by `SameEntityLinker` in the proposed mode (spec §6.2.2) or by the supplied clusters in the provided mode.

## Training and missing-label semantics

The loss is the document-masked mean

```
softplus(margin + E(gold) - E(corrupted_graph)).
```

One supervised slot per eligible document is changed to a non-gold label sampled using detached model-proposal probabilities. Other slots are unchanged. Every gold label in a multi-label pair's uniform label-set target is excluded from negative sampling. A graph with no eligible corruption has zero ranking weight. Ordinary and production training use the trained, frozen baseline posterior as the plausible proposal, avoiding an extra full unrolled denoiser episode just to sample a corruption.

`TargetTensors.weights == 0` means unknown supervision. Therefore unannotated SREDFM/REDFM pairs and unrated WebRED pairs cannot become energy negatives; Re-DocRED's exhaustively annotated candidate pairs can. Source namespaces are not equated. The normal full eight-step unrolled denoiser/pointer losses are unchanged and the ranking term is added with `train.energy_rank_weight` and `train.energy_rank_margin`.

## Frozen ontology sources and training-only candidates

[`data/ontology_constraints/manifest.json`](../../data/ontology_constraints/manifest.json) records the fetch date, every raw property JSON's SHA-256, byte size and Wikidata revision, the label/property mapping, training-shard checksums, thresholds and output JSON checksums. Raw snapshots are retained in `data/ontology_constraints/wikidata/`. The source is Wikidata's `Special:EntityData/P<id>.json`, requested with an identifying application User-Agent and at most one request start per second. There are 604 native inventory properties; 603 returned JSON and P450 returned HTTP 404, explicitly recorded as `http_404_no_rules`. No rules are invented for that property.

Only nondeprecated `P2302` statements with `P2316 = Q21502408` are imported as hard. Their `P2303` exceptions are retained. Supported mechanical translations are subject/value type domains and ranges, unconditional single-value cardinality, and unconditional conflicts-with exclusions when both properties have labels in the same native namespace. Value-conditional exclusions, cardinalities separated by a date/role qualifier, unsupported scopes and other unimplemented declaration kinds are listed as untranslated rather than flattened into incorrect global rules. Nonmandatory supported declarations become learned energy features only.

Important identifier correction: **Q21510862 is symmetric, not asymmetric**. The [primary entity JSON](https://www.wikidata.org/wiki/Special:EntityData/Q21510862.json) and [constraint documentation](https://www.wikidata.org/wiki/Help:Property_constraints_portal/Symmetric) require the reverse statement. It is never translated to an antisymmetry rule. Antisymmetry is supported for an explicitly declared ontology, but is not guessed from a property's name or from this symmetric identifier.

There are separate JSON definitions for `sredfm`, `redfm`, `redocred`, `webred`, and `klue`. KLUE has no published mandatory rule source in this implementation; its hard rule list is empty. The namespaces stay separate even when labels originate in the same Wikidata property. Frozen definitions are embedded into the root config and saved in every checkpoint, so loading a checkpoint does not fetch live ontology data.

`scripts/prepare_ontology_constraints.py` also derives **inactive review candidates from decontaminated training files only**:

- Minimum 1,000 positive pair/label observations; minimum 100 structural opportunities; zero observed violations.
- Type domains/ranges are unions of observed endpoint tags, with 100% observed type coverage. These tags are not silently mapped onto Wikidata classes.
- Antisymmetry and functional candidates require exhaustive Re-DocRED documents. Silver positive-only annotation and WebRED's rated-pair-only supervision cannot establish absence of a reverse edge or a second object.
- Same-pair mutual-exclusion candidates require sufficient support for both labels and zero co-occurrence in the complete multi-label annotation sets. A single declared multi-label co-occurrence prevents the candidate.
- No validation/test file is opened, no candidate activates itself, and no absence of silver annotations becomes a negative.

Reproduce using the prepared corpus and pinned SREDFM inventory:

```sh
./scripts/remote.sh nice -n 10 python3 scripts/prepare_ontology_constraints.py \
  --prepared-root /home/christos/data/dre/relations/prepared \
  --relations /home/christos/data/dre/relations/raw/sredfm/relations.tsv \
  --output /home/christos/data/dre/ontology_constraints
```

A cached snapshot is reused byte-for-byte. A deliberate refresh requires choosing a new snapshot directory; do not overwrite source snapshots to make a checkpoint follow current web data.

## Known types, exceptions, cardinality and exact solving

`EntityFacts` separates the output `id` from an optional trusted `canonical_id` such as a Wikidata QID. This makes declared exceptions and distinct-value cardinalities work when one canonical entity has multiple mention entries. A repeated canonical target is one value, not a functional-rule violation. Without a canonical identity, the supplied entity ID is the identity.

A hard type exclusion requires **both** endpoints to have `Gold` or `Provided` provenance and a complete, compatible type closure. `Predicted`, `Unknown`, missing or incomplete types never hard-exclude. Coarse tags such as `PER` are not a complete Wikidata class closure. Canonical identities and class closures are explicit caller-supplied facts; extraction never fills them using fallible world knowledge. A listed exception on either endpoint skips the rule, conservatively retaining legitimate exceptions.

Level 1 supplies additive zero/negative-infinity type masks and categorical per-slot local exclusion. Final masking also removes the prior mass that the partial-progress mixture could retain at a disallowed label. The exact CPU solver constructs components from actual interacting rule factors, not from unrelated type-only or generic entity-sharing links. Indexed factor groups preserve the original ascending-neighbor BFS component order, score summation order and exact/fallback tie rules. Each tractable component exhaustively maximizes the sum of supplied FP64 log scores. It never prunes candidate labels to pretend a dense problem is exact. Limits default to 10 slots, 65,536 assignments per component and 65,536 assignments per document/solve call, with checked multiplication for the assignment count. Components reserve their full enumeration cost in stable document order before execution; a component exceeding either budget is visibly `fallback_size_limit`, not a partially searched "exact" result. Separate energy candidates receive the same deterministic solve budget.

The output JSON contains `constraints`, with a namespace, `fallback` boolean, and component entries containing slot indices, assignment count and one of:

- `exact`: the maximum-score feasible assignment was found;
- `fallback_size_limit`: use independent Level-1 decisions; joint hard rules are not promised;
- `no_feasible_assignment`: no supplied finite-score assignment satisfies the component.

The last two statuses set `fallback: true`. Dense fallback is observable in both normal output and the extraction's retained output data; it is not labelled exact.

Independent components execute on a dedicated eight-thread Rayon CPU pool, with Linux per-thread nice at least10. Indexed collection and serial merging retain report order independently of scheduling. Namespace rule compilation is cached by the complete declaration/label content (32 entries), not namespace or object address. Relative soft-factor templates are cached by declarations, labels, candidate topology and full entity facts, with a64MiB total cache bound. Callers' packed slot offsets and document IDs are remapped on every call. Changing canonical identities, type certainty, exceptions, labels or declarations cannot reuse stale factors. Construction groups eligible canonical pairs/anchors instead of scanning all pairs for every rule; each sparse term and its original order are preserved. Both extraction and validation use this same implementation.

### Final hard projection of learned facts (EXP-004-A1)

With the learned output heads (spec §6.2.2), the final hard projection is
`ConstraintSolver::project_facts(&self, slots: &[ConstraintSlot], entities: &[EntityFacts], group_ids: &[usize], positive_scores: &[Vec<f64>], fact_probabilities: &[f64], limits: SolverLimits) -> Result<FactProjection, String>`.
`FactProjection` holds `solution: ConstraintSolution`, `repaired: Vec<usize>` (facts changed by a hard repair) and
`limited_search_conflicts: Vec<usize>`. Invalid metadata returns an error and never panics.

**Retained answers (EXP-004-A3).** The caller restricts a retained positive relation to that exact label before
hard projection. The solver may reject an infeasible retained fact but cannot choose another predicate.
Only unretained labels retain the positive-alternative search below. Retained NO_RELATION has no fact row.
Source spans and evidence likewise stay fixed unless the refinement acceptance/replacement decision changes them.
The common eight-live-call rollout and writing-call confidence features are specified in [`refinement.md`](refinement.md).

- **Objective, exact components.** Lexicographic: first the sum of `FactOutputDecider` probabilities of the kept
  facts, then the number of kept facts, then the positive relation posterior/energy score. The model's
  `NO_RELATION` score is ignored as an objective term; a positive label with score `-inf` (underflow) is still
  allowed. `NO_RELATION` is used only as a constraint repair: if some all-positive assignment is feasible, the exact
  solution drops no fact, and an unretained fact's positive alternatives are tried before any repair. A retained
  fact has exactly one allowed positive label, so its only repair is rejection.
- **Dense components.** A greedy pass in order of `FactOutputDecider` probability (descending, then fact index)
  tries every allowed positive label for each extension (one label for a retained fact); a fact that cannot be added without a conflict is listed
  in `limited_search_conflicts`. That list means a local extension conflict, not a proof that no global assignment
  exists. The result is always hard-valid.
- **Entities and rules.** Structural rules (cardinality, exclusion, antisymmetry) use the union of the learned
  groups and trusted canonical equivalence: both `project_facts` and `validate_assignments` run one shared
  union-find over (a) the `group_ids` equivalence (from `SameEntityLinker` or the supplied clusters) and (b) equal
  trusted `EntityFacts.canonical_id`, with the smallest original entity index of each transitive group as its key.
  Rules are rechecked after grouping. Public provided IDs and the heads' group outputs are unchanged. Native facts,
  type certainty and `P2303` exceptions come from the original source facts; predicted types never hard-exclude.
  Equality of entity or span between subject and object alone does not make a fact invalid: there is no hard
  self mask.
- **Helpers.** `validate_assignments` checks the same geometry and groups plus the selected labels and returns
  `Result<bool, String>`; `allowed_positive_labels` returns a full `R`-length boolean mask with `NO_RELATION` false.
- **Tests** (CPU, `exp004_project_facts_*`): `ignores_nr_scores_and_keeps_underflowed_positives_and_self_groups`,
  `hard_conflicts_use_fact_probability_before_relation_score`, `relabels_positive_alternatives_before_any_hard_repair`,
  `rechecks_final_group_cardinality_and_preserves_native_exceptions`, `hard_types_do_not_use_predicted_types`,
  `limited_search_is_hard_valid_and_reports_local_conflicts`, `limited_search_tries_every_allowed_positive_extension`,
  `exact_objective_matches_independent_exhaustive_reference`, `rejects_invalid_metadata_without_panicking`,
  `rechecks_exclusion_after_learned_subject_grouping`, `preserves_trusted_canonical_cardinality_across_provided_ids`,
  `preserves_trusted_canonical_antisymmetry_across_provided_ids`, `unions_learned_and_trusted_equivalence_transitively`
  (13 tests).

## Shared API and A9 controls

Core modules:

- `EnergyGuidanceConfig`, `EnergyGuidance`, `EnergyTopology`, `SoftConstraintFactors`, `energy_rank_loss`, `corrupt_plausible_graph`.
- `OntologyConstraints::{from_json,compile,compile_many,soft_factors}`, `ConstraintSolver::{allowed_labels,logit_mask,solve}`, `TrainingRuleDeriver`.

**Deployment runner (EXP-004-A1).** Extraction, validation and calibration use `run_pointer_episode` in both modes. Its in-round transform is the identity, so the raw terminal outputs match joint training. Those outputs then go through `BoundaryPairScorer`, the shared `prepare_head_batch` / `decide_outputs` (`FactOutputDecider`, `DuplicateFactDetector`, `SameEntityLinker`), the final mandatory hard projection and energy on the learned groups (`project_facts`, below), and grounding verification. `guidance::run_guided_episode` and the `GuidedInference` type (fields state, decision, steps, average) remain only as the generic annotation-only primitive for synthetic training regressions; they are not the deployment runner. `energy_step_guidance` applies only to that primitive, is not a supported deployment option, and is false in production. Final energy/solver decisions do **not** replace model probabilities with one-hot values. Decisions respect the implemented hard type, exclusion, antisymmetry and maximum-cardinality rules. No calibrated confidence is emitted for EXP-004 facts; `fact_probability` is the raw `FactOutputDecider` sigmoid (`docs/references/calibration.md`).

**Batched energy ranking loss (EXP-004).** `guidance::energy_training_losses(&EnergyGuidance, &RelationExtractorConfig, local: Tensor<3> (attached), &SlotPlan, &RelationTargets, proposal: Tensor<3>, &mut [Rng]) -> Result<Tensor<1>, String>` replaces the earlier `energy_training_loss` and `GuidanceContext.rank_loss`. It builds one rank graph and its factors per physical mode with unknown entity facts, which keeps the earlier rank identity and is separate from the `FactOutputDecider` native canonical graph. When no role is scored (a fully observed provided mode), the `FactOutputDecider` context and the rank context are identical, so the rank loss reuses the prepared attached local projection (`FactOutputDecider` gets detached features only). When roles are scored, the `FactOutputDecider` context uses the actually decoded spans and differs, so the rank loss computes a separate `model.energy.local` forward on the original supplied pairs once per physical mode, still with the shared gold and corrupted graphs. Gold uniform label sets and known masks stay on the host, so there is no GPU round trip for gold; the proposal is read once for the whole batch; each non-empty document continues its existing RNG after the query loss. The function returns the raw per-document loss vector, with zero for ineligible documents; the root computes `sum() · energy_rank_weight / logical document count` (not a mean over eligible documents). If every document is ineligible the loss is a constant zero produced before the energy network runs, so energy parameters get no gradient entries and no Adam weight decay; in a mixed batch eligible rows are selected before the softplus and unknown inputs get zero gradient. `forward_projected`, `forward_projected_with_factors` and `discrete_energies_projected` reuse the cached local scores instead of repeating the same network forward. Tests (CPU, `tests/energy_batching.rs`): `exp004_batched_energy_matches_independent_document_values_gradients_and_rng` (independent `f64` per-document energies and finite differences for the local weights, biases, pair, rule and context terms, with unknown and padded rows masked, advanced RNG, and `loss.sum()/7`), `exp004_batched_energy_unknown_only_is_constant_zero_without_parameter_gradients_or_rng_draws`, `exp004_projected_categorical_energy_reuses_local_scores_with_changed_final_topology`.

**Categorical energy memory (A5).** The shared learned-output builder passes integer label choices
to `EnergyGuidance::output_features_categorical` in both training and inference. For each graph edge
`(i,j)`, the pair term is gathered directly from the symmetric FP32 compatibility matrix at
`[label_i,label_j]`; the same additive reductions put that full term on both incident queries.
Categorical rule terms compare each factor's label index with the selected query label, preserving
the original unary/quadratic weighting and counting a same-query quadratic term once per query.
Neither operation constructs a one-hot label tensor. Compatibility, local-score and rule-weight
gradients stay attached when the caller requests training features.
Categorical and dense one-hot compatibility gradients are mathematically equal, not generally
bit-identical. Select/scatter-add backward and matrix-multiplication backward may accumulate FP32
contributions in different orders. The shared categorical calls also serve A4, whose training
gradients can therefore differ in their last bits; this is not a bit-identical optimizer trajectory.


The ranking-loss caller chooses `forward_projected_categorical_with_factors` only when target
metadata proves every real slot has one native label and no slot receives unknown posterior
context. The corruption law and document RNG draws are unchanged. Multiple-label targets and
unknown posterior context always keep `forward_projected_with_factors`; soft output features and
analytic guidance also retain their existing polynomial path. There is no tensor-value test that
silently converts a soft distribution into a categorical label.

With `C` label classes and `E = Σ_d P_d(4N_d−7)/2` unique entity-sharing edges for complete ordered
pair plans (`P_d=N_d(N_d−1)`), each former `[E,C]` FP32 edge intermediate required `4EC` bytes.
The selected edge terms now require `4E` bytes plus `O(E)` integer selectors; no `[E,C]` edge
tensor remains on the categorical path. Local scores `[B,M,C]`, compatibility `[C,C]`, topology
and factor indices still exist: total tensor storage changes from
`O(BMC+C²+EC+F)` to `O(BMC+C²+E+F)`, with `F` the expanded rule-factor count.
For 106 entities and 1,024 classes, `E=2,320,605`: one former edge intermediate was
9,505,198,080 bytes, versus 9,282,420 bytes for the selected FP32 terms. These are tensor-size
formulas, not a measurement of backend peak allocation.

CPU regressions compare categorical output features and projected energies with the dense one-hot
path, including actual local-weight, bias, compatibility, rule-weight and input gradients, packed
documents, repeated labels, duplicate/same-query rule terms and physical padding. Their dyadic
fixtures use exact equality; that does not establish bit equality for arbitrary FP32 gradient sums.
`guidance::diagnostic_tests::categorical_energy_training_equals_dense_values_gradients_and_rng_cpu`
also compares the migrated ranking-loss caller with the dense law, including advanced RNG
continuation, both implicit and explicit all-real target eligibility, and detached proposals.
Run `cargo test -p dre-relations --lib energy_guidance -- --test-threads=1` and
`cargo test --lib guidance -- --test-threads=1`.

Config:

- `energy`: model dimensions, checkpointed parameters;
- `guidance.energy_enabled`, `energy_rerank_candidates = 4`, `energy_step_guidance = false` (synthetic annotation-only primitive only; not a deployment option), `energy_lambda = 0.1`;
- `guidance.constraint_specs`, `max_component_slots = 10`, `max_assignments = 65536`, `max_total_assignments = 65536` (there is no switch for the hard rules; the earlier `guidance.constraints_enabled` field is removed, and the explicit legacy import strips it from the stopped source config, which itself stays unchanged);
- `train.energy_rank_weight = 0.1`, `energy_rank_margin = 1.0`.

Older serialized configs have no `max_total_assignments` field; deserialization retains their former unlimited document budget (`null`), rather than silently changing an exact restart's projection policy. Newly constructed configs default to65536, and the production restart explicitly records65536 in both limits. Calibration's posterior-policy fingerprint includes these settings.

The extraction CLI accepts `--energy on|off` (it replaces the earlier `--guidance` flag, which has no alias), repeatable `--constraint-spec FILE` to replace the embedded definitions, and `--entity-facts FILE` for an ordered JSON array matching the provided entity IDs. No command-line choice disables the hard rules. For example:

```json
[{"id":"e1","canonical_id":"Q42","types":["Q5"],"provenance":"provided","types_complete":true}]
```

Only mark a closure complete when it really is complete for the required ontology. Enabling the energy on an untrained energy module is not evidence of an extraction quality improvement; A9 must compare trained variants, energy off and on with the hard rules active, on the true-prior evaluation data.

## Acceptance tests and sources

`crates/dre-relations/tests/energy_guidance.rs` contains independent FP64 graph sums, central finite differences, autodiff comparisons, padding/document separation, learned soft-feature derivatives, corruption semantics, and a toy ranking-training test. The final Spark targeted runs passed **13/13 tests**: four energy tests, seven constraint tests and two root integration tests. Toy ranking loss decreased from **1.313262 to 0.073329**. Canonical aliases, multi-label derivation, type-only components and full extraction A9/output behavior passed.

Final-ranking regressions cover the cancellation terms `[16777216, 1, -16777216]` against energy `0.5`,
seven `0.1f32` factors against local energy `0.7f32`, empty document groups, all supported candidate counts,
and candidate-index ties. CPU-only helper tests and the GPU expanded/gathered evaluator test compare two
runs with different Rayon thread counts. Run the CPU-only subset locally with
`cargo test -p dre-relations --lib final_ranking_tests -- --test-threads=1`; the GPU integration filter is
`final_categorical_ranking_counterexamples_match_expanded_across_threads`.


`constraints.rs` independently enumerates all 729 assignments for a six-slot toy graph across 20 score fixtures; exact scores must match, and hard rules, uncertain types, declared exceptions and fallback statuses are checked. `tests/guidance.rs` checks source snapshot hashes/mandatory status/exception provenance and end-to-end JSON flags and A9 modes. GPU tests run only on the Spark, serially, with `--features cuda`, `timeout 600`, and a fresh `CUBECL_ENVIRONMENT`. Local compilation uses `cargo check --release -p dre-relations` and the root package only.

Observed commands (CUDA, serial test execution):

```sh
./scripts/remote.sh timeout 600 env DRE_TEST_GPU=1 CUBECL_ENVIRONMENT=guidance-final-core-UNIQUE \
  cargo test --release --features cuda -p dre-relations \
  --test integration energy_guidance:: -- --ignored --nocapture --test-threads=1
./scripts/remote.sh timeout 600 env CUBECL_ENVIRONMENT=guidance-constraints-UNIQUE \
  cargo test --release --features cuda -p dre-relations \
  --test integration constraints:: -- --nocapture --test-threads=1
cargo test --test integration guidance:: -- --test-threads=1
./scripts/remote.sh timeout 600 env DRE_TEST_GPU=1 CUBECL_ENVIRONMENT=guidance-final-extract-UNIQUE \
  cargo test --release --features cuda -p diffusion-relation-extractor \
  --test integration guidance:: -- --ignored --nocapture --test-threads=1
```

Primary definitions: [Wikidata constraint portal](https://www.wikidata.org/wiki/Help:Property_constraints_portal), [single value](https://www.wikidata.org/wiki/Help:Property_constraints_portal/Single_value), [type](https://www.wikidata.org/wiki/Help:Property_constraints_portal/Type), [value type](https://www.wikidata.org/wiki/Help:Property_constraints_portal/Value_type), [conflicts with](https://www.wikidata.org/wiki/Help:Property_constraints_portal/Conflicts_with). The spec's motivation is [energy-based diffusion](https://proceedings.iclr.cc/paper_files/paper/2025/hash/535baca36883a4e0450423b26b150a48-Abstract-Conference.html) and [FactorDLM](https://arxiv.org/abs/2609.32900); this implementation uses its own small explicit exhaustive solver, not a reproduction of FactorDLM's model or sampling algorithm.

## CUDA 700 investigation

M13's 13 targeted acceptance tests passed, but the separate real-data pilot exposed a CUDA illegal-address failure. The backend fault has now been corrected and verified by the regression, memory-check and real-data replay below; the earlier feature acceptance tests alone did not establish that.

Preserved Spark paths:

- Original pilot options: `~/code/diffusion-relation-extractor/runs/refinement-pilot-options.json`.
- Original latest checkpoint: `~/code/diffusion-relation-extractor/runs/refinement-pilot/latest/` (step 64 when isolated; the investigation did not modify this original).
- Metadata-migrated step-64 evaluation copy: `~/code/diffusion-relation-extractor/runs/refinement-pilot-step64-eval/`.
- Isolated diagnostic output/checkpoint: `~/code/diffusion-relation-extractor/runs/guidance-cuda-diagnostic/latest/`, now saved at next step **72**.
- Diagnostic options: `~/code/diffusion-relation-extractor/runs/guidance-cuda-diagnostic-options.json`.

The isolated copy preserved the model, optimizer, loader positions, RNG seed, batch layout and original 500M/100M/100M token settings. Only newly required resume metadata and the copied tokenizer path/checksum were migrated. Initial model SHA-256: `ec14304ebc31095ea3462fea663990967c678b75119e0f5d29d0734179ddc647`.

The first diagnostic used `CUDA_LAUNCH_BLOCKING=1`, `RUST_BACKTRACE=1`, a fresh CubeCL environment, `timeout 600` and a systemd user scope with `MemoryHigh=65G`, `MemoryMax=70G`, `MemorySwapMax=0`. It progressed from step 64 through step 72 before reporting CUDA 700 at the energy-training helper's host weight read. Its background job was `bg_450`, 195.35 seconds, exit 101; the definitive second-run log artifact is recorded below.

The second diagnostic added temporary per-encoder-stage/proposer/pair/baseline scalar materialization and a prelaunch `BEGIN`/resolved-completion `END` observer. It localized the failure to **step 72, physical microbatch 2, backward**, before physical microbatch 3 began its encoder:

```
burn_cubecl_fusion::optim::elemwise::optimization::elemwise_fuse::ElemwiseFuse
```

This is the first observed kernel with `BEGIN` and no matching `END`, immediately after the last completed launch at **stored artifact line 68869**. Another 321 launch notifications followed without completion after the device became poisoned. Physical microbatch 3 then reported `cuStreamSynchronize failed with status 700` at its initial encoder sync. Its shape was rows=1, T=160, M=2, real slots=2, graph edges=4, entities=11; that is the *detecting* microbatch, not the failing backward shape. At step 72 microbatch 0 the observed shape was rows=2, T=512, M=11, real slots=22, graph edges=84, entities=89.

The decisive log is **`artifact://2479`**, background job `bg_451`, 132.50 seconds, exit 101. The tool retained a partial head/tail view of the full 16 MB log; use the artifact's saved line numbers rather than the original 93,600-line display numbering. `artifact://2479:-250` contains the final kernel notifications; `artifact://2479:66200-69199:raw` contains the last completed-to-uncompleted transition.

Important ordering: production materializes scalar *forward losses before backward*, but accumulates backward work across physical microbatches before reading the final gradient norm. Therefore an earlier microbatch's backward failure can surface at the next microbatch's encoder or guidance host read. The initial host-read location did not identify an energy scorer kernel. At that point the generic `ElemwiseFuse` name did not identify its fused operations or bad address; the following CUDA server trace supplied that missing information.

All temporary instrumentation added to `production_loop.rs` for localization was removed. CudaPort then added temporary CUDA-server argument logging and real stream synchronization, identified the specialization below, and removed that instrumentation and PTX dumping before the final replay build. No loss, fusion, or error check was disabled.

### Backend root cause and correction

The first actually failed launch had stable hash
`328172108432243205080934261609643140759`. Its fused graph contained four `Select` operations:

| Argument | Logical shape | Stride | Backing view |
|---|---|---|---|
| Two F32 document-gradient inputs | `[6]` each | `[1]` | 32 bytes each |
| Singleton I32 index vector | `[1]` | `[1]` | 4 bytes |
| Other I32 index vector | `[7]` | `[1]` | 32 bytes |
| Four F32 outputs | `[1]`, `[1]`, `[7]`, `[7]` | `[1]` | reference extent 7 |

These gathers are the adjoint of additive document-wise `select_assign` accumulation. Both
document-gradient inputs are gathered with both term-to-document index vectors. Input indices are
valid; the faulty access was to the **index vector itself**.

`burn-cubecl-fusion::select_indices` used the common reference extent (7) to calculate the coordinate
inside the singleton index vector (length 1). Fusing a broadcast singleton output is legal, but it
does not enlarge its index storage. Reference coordinates 1–6 therefore read outside the one-index
buffer, then used the resulting value as a data index. The real stream synchronization caught this
kernel rather than the later poisoned-device symptom. The complete trace is
`runs/cuda-fusion-fault/actual-launch.log` on the Spark.

The workspace now vendors `burn-cubecl-fusion 0.22.0`. Both select-index branches use that select's
**logical index-vector length**, not the reference extent. `global_len` is important: fusion pads
lower-rank input shapes with leading singleton axes, so reading axis-zero shape would incorrectly
give 1 for a seven-index vector in a rank-3 fusion. Fusion remains enabled; there is no model-input
special case, index clamping, retry, exception suppression, or precision change.

### Regression and memory safety

`crates/dre-gpu-check/tests/fused_select.rs` checks the exact four-select pattern, its document
accumulation backward path, and all axes of `[2,512,6]` tensors with selection counts 7, 11 and 89.
This covers the pilot's B/T scale and CUDA pitched rows without assuming the detecting microbatch
was the failing one. Exact-value comparisons passed **3/3**. CUDA 13 Compute Sanitizer memcheck
also passed **3/3**, with **0 errors**. Xid remained **4 → 4**.

Patch details and commands are in
[`vendor/burn-cubecl-fusion/PATCHES.md`](../../vendor/burn-cubecl-fusion/PATCHES.md).

### Real-data checkpoint replay

The untouched step-72 checkpoint and its legacy v3 source were preserved under
`runs/cuda-fusion-fault/checkpoint-step72/` and `source-step72/`. This matters because the separate
application review moved the normal workspace's checkpoint format to v4. The replay used a copied
legacy executable with only the backend fix; its source identity and binary SHA-256 are recorded
in `legacy-source-identity.json` and `replay-control-amendment.json`.

To continue beyond the original 100-step trial without changing its learning-rate mathematics,
the sealed replay copy changed only the run-termination policy (`trial=false`,
`token_budget_schedule=true`) and relocated the bundled tokenizer path. The original model,
optimizer, loader positions/buffers/RNG, phase, data budgets and LR horizon (`total_steps=100`)
were retained. Only the amended resume-file checksum was resealed; original checkpoints were not
modified. The exact amendment is recorded alongside the replay.

The real-data phase-2 replay completed **299 optimizer steps**, from **72 to 371**, without a CUDA
fault:

| Chunk | Saved next-step interval | Updates | Wall time | Xid |
|---|---|---:|---:|---|
| 0 | 72 → 81 | 9 | 471.97 s | 4 → 4 |
| 1 | 81 → 166 | 85 | 454.52 s | 4 → 4 |
| 2 | 166 → 371 | 205 | 453.51 s | 4 → 4 |

Every chunk exited 0 after a cooperative checkpoint stop, with a 600-second hard timeout and
10-second kill escalation, `MemoryHigh=65G`, `MemoryMax=70G`, `MemorySwapMax=0`, a 70 GB CUDA
backing cap / 30 GB host reserve, and the 35 GB host-memory watchdog. Minimum observed
`MemAvailable` was **116,314,554,368 bytes**; no memory stop fired. The last replay process reported
a committed CubeCL CUDA backing peak of **3,666,871,808 bytes**, not total physical GPU memory.
Final saved consumed-token count was 580,365; its reported phase-2 best validation F1 was
0.2631578947 on the preserved pilot subset, not a production-quality evaluation.

Reproduction and machine-readable evidence: `runs/cuda-fusion-fault/replay-driver.py`,
`replay-results.json`, `regression-rank-fixed-result.json`, `regression-memcheck-result.json`,
and `replay/latest/resume.json` on the Spark.

### Final application review gates

After the replay, the normal v4 workspace was rebuilt with the backend fix and the requested
review groups were run serially on CUDA. Every process used a fresh CubeCL environment,
`--test-threads=1`, the same memory guards and a 600-second timeout.

| Group | Final result | Test time | Xid |
|---|---|---:|---|
| Root `train::production_loop::review_regressions` | 2/2 PASS | 72.46 s | 4 → 4 |
| `dre-relations --test integration span_pointer::` | 10/10 PASS | 43.76 s | 4 → 4 |
| Exact production optimizer/atomic resume | 1/1 PASS | 8.96 s | 4 → 4 |
| `calibration_inference` | 1/1 PASS | 43.24 s | 4 → 4 |
| `cli_end_to_end` | 1/1 PASS | 175.49 s | 4 → 4 |
| `checkpoint_round_trip` | 1/1 PASS | 135.46 s | 4 → 4 |

The first root-review attempt exposed an invalid fixture width (32 versus GDN-2's required 512).
FixReview5 retained the production-width encoder and all encoder operators, then the test exposed
an entity-facts ID mismatch. FixReview5 corrected the production validation adapter and fixture to
use the same `e{native_id}` convention; trusted-facts checks were not bypassed. Both root tests
then passed. The other five groups passed without reruns. Checkpoint round-trip compared 425
parameter tensors and both in-process/fresh-process relation logits exactly.

Final result records are `review-results.json` (including the initial fixture failures) and
`review-root-review-final-result.json`. The Spark GPU slot was released to ProdTrain to rebuild
the current v4 training binary, re-tune with a fresh environment namespace and launch guarded
production training. The legacy replay executable is an evidence artifact, not the launch binary.

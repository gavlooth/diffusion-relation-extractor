# Implementation plan — Multilingual Diffusion Relation Extractor in Burn on the local Intel Arc GPU

Source of truth: [`docs/SPEC.md`](docs/SPEC.md) **v1.3** (agent-locked, 14 Oct 2026): spec v1.2 with the normative
correction [`docs/SPEC_v1_3_correction.md`](docs/SPEC_v1_3_correction.md) applied (encoder stages 6 and 11 become
hybrid local + 16 global relay sparse attention). The code was first built against v1.1 (13 Oct 2026, sha256
`5c4699b1…eb349e88`); the v1.1 → v1.2 changes and their implementation status are in
[`docs/spec_v1_2_changes.md`](docs/spec_v1_2_changes.md), and the work they need is listed in §6 (M9, M12).
Section numbers below refer to v1.3; v1.2 added §4.1 (`SparseGlobalAttention1/2`) and v1.3 split §3.1 into
§3.1.1 (stage 1), §3.1.2 (stages 6 and 11) and §3.1.3 (tests).
This plan says **how** to build that spec in Burn 0.22 on this machine. It does not change the architecture;
anything that would is listed in §3 as a decision or a proposed deviation (spec §15.3 format). Algorithm
internals of oHC, wavelet, Lngram and GDN-2 come from the reference gates in §4, not from this plan.

Burn source references below are relative to `~/.cargo/registry/src/index.crates.io-*/`.

## 0. Eliminate conflicting extraction policies — 26 October 2026

This is the implementation plan for the architectural failures established by the
completed native-54 diagnosis. Section 0.6 specifies the removal list and execution
order; sections 0.1–0.5 retain the mathematical, supervision and migration contracts.
The goal is to eliminate deterministic overrides of better learned evidence, not
promise perfect predictions. Historical platform measurements below are unchanged.
This planning update does not change the running training service, token budget,
checkpoint policy or physical eight-document limit. The replacement is one
explicitly versioned model-policy continuation, not a silent change to this run.

### 0.0 Prepared v9 mathematical repair — 28 October 2026

The current source incorporates the requested paper-fidelity repairs without
changing the running v7 service, its checkpoints, monitors or launch permissions.
The original user-supplied specification remains evidence for its deliberate
wavelet, compact-Lngram, oHC-wrapper and annotation-feedback adaptations; they are
not replaced merely to match a language-model implementation.

Native identity is `learned_output_heads_v9`, posterior policy14, with K64,
AdamW and learned decisions retained. The action objective uses a fixed reference
instead of realized-decision normalization and measured forward/preparation
seconds instead of a dimensional proxy. It is a conditional source-known-owner
policy update; missing labels do not become compute-only stopping supervision.
Supplied entity IDs are preserved in its quality events.

The corrected component contracts are recorded in the existing reference notes:
stable graph-attention probabilities/adjoints; known-identity graph edges;
GDN-2 query scale, initialization and log-decay; oHC controller normalization;
real production Lngram table optimizer groups; shared two-axis circuit transitions
without clipped leaf odds; and energy features whose disable switch is effective.
Committed labels are not replaced by a final reranking pass.

The explicit immutable-v6 import declares changed/removed tensors and optimizer
states and never promises function preservation or reuses old quality scores.
Runtime checks establish mathematical/serialization behavior only. Retraining,
native quality assessment and deployment still require their existing approvals.


### 0.1 Non-negotiable decision rules

- Prefer trained decisions over manual operating points. Do not lower, sweep, or
  hand-tune Fact, Duplicate, linking, commitment, or phase-transition cutoffs as a
  recall repair. Moving a fixed decision from round 4 to another round is not a fix.
- Separate **semantic constraints**, **resource limits**, and **learned actions**.
  Exact source offsets, supplied facts, output-schema legality and impossible
  circuit support remain deterministic constraints. Memory limits and a declared
  maximum compute budget are safety limits, not confidence or readiness decisions.
- An ordinary argmax between trained action logits is a discrete classifier, not
  a hand-fitted confidence threshold. Merely rewriting `p >= 0.5` as `logit >= 0`
  does not create a learned policy. Existing trained binary heads need an objective
  and target audit, not cosmetic threshold replacement.
- Keep exact conditional sampling and circuit normalization. Do not substitute
  relation argmax, best-of-N draws, namespace-stripped scoring, or hidden retries.
  Gold labels and future outcomes are training/diagnostic information, never inputs
  to the deployed decision policy.

### 0.2 One model-policy design, not independent threshold patches

**A. Make the requested output schema explicit.** Training examples and inference
requests carry a known output-schema identifier distinct from document identity,
language and calibration namespace. Build one checked legal-label domain for that
schema, including NO_RELATION. Apply it before circuit normalization, supervised
events, proposal sampling, commitments, Fact targets, energy corruption and final
selection. Do not create a dense `[batch,query,label]` mask when a reusable domain
view suffices. Preserve unknown-pair and source annotation-coverage semantics.

Keep native labels and exact requested-schema evaluation. No metadata-equivalence
sharing API is active: REDFM `P17` must not become SREDFM `P495`, and a foreign prefix
must not silently count as native. An unspecified schema needs an explicit
API/bundle contract rather than whichever label wins.

**B. Train when to commit and when to change layouts.** The present round-4 behavior
is structural: three span calls end at a fixed boundary, then fixed pair endpoints
leave relation R as the only unknown field. Its Codpula dependence is zero, so it
commits immediately even when uncertain. Later calls can improve the posterior but
cannot revise the fixed label. Both the fixed span-to-bank timing and the irreversible
relation decision belong in this design; changing only one can preserve the problem.

Use trained categorical actions for document-level `continue span refinement /
form entity bank` and query-level `continue relation refinement / commit proposal`.
Reuse current hidden representations, exact posterior/dependence information,
cross-call changes and support/coverage summaries. A shared projection with distinct
action outputs is the initial design; report its parameter and latency cost rather
than assuming another large network is needed.

The current pair-layout marker and refinement windows assume a batch-wide phase.
Implement document-level actions with compatible phase buckets or explicit
per-document masks; do not make ready documents wait for a batch-wide vote or
silently serialize every document. Preserve logical query identity across these
layout changes and measure padding, fragmentation and transition overhead in the
compute objective.

Train the actions jointly with the source-rated extraction objectives and an
explicit measured-compute objective. Supervise correctness and value of further
refinement only where labels are known. Cached later-call losses can help construct
training targets, but are not exact counterfactual returns when an earlier action
would have changed recurrent context; validate/train the controller on the trajectory
it actually induces. Verify nonzero controller gradients and absence of collapse to
always-commit, always-defer or always-hit-the-cap. No manually swept utility cutoff
is introduced under a different name.

The hard compute limit remains explicit and any forced decision at that limit is
reported separately from a learned action. Preserve the requested compute capacity;
do not quietly reduce the network or number of available refinement calls.
Assess learned decisions by relation recall/F1 and latency jointly, not by halting
accuracy alone.

This changes the **extraction-specific selection policy**, not the probability
identities in the paper. Record it as a necessary learned-selection adaptation.
The paper's fixed `delta < 0.05` operating point cannot remain a hidden second
hard acceptance rule that defeats the learned controller. Keep dependence as an
exact signal; document precisely which selection/absorbing rules are retained or
replaced. Do not claim unchanged paper-decoder equivalence.

**C. Address missing mentions in the same correction.** Trace every missing gold
endpoint through the head proposal stream, retained-query stream, exact-span union,
linking, entity selection and final inventory. Separate absent proposals from
correct proposals discarded later. Reuse already computed scores and metadata;
do not add oracle spans to primary inference or enlarge caps without evidence.
Any new learned selection must preserve raw-byte aliases, unknown supervision and
the same schema/task contract as A and B.

The full comparison exposes a specific selection defect: retained provenance is
an unconditional lexicographic priority over head evidence. Of 60 positive-gold
entities proposed exactly by the head alone at 9450, only four survived; at 9786,
only eight of 64 survived. Both checkpoints discarded 56 such entities. Do not
preserve that precedence in the new policy. Train component utility over the
uncapped union using cached source features, mention evidence and retained writing
confidence/age, with source-coverage-aware targets. Preserve the resource limit
initially: all 54 documents hit 32 selected components, yet none requires more
than 22 entities to cover its positive gold relations. Increasing the cap is not
the first remedy for selecting the wrong members.

Also replace first-legal-byte-order endpoint representatives with trained alias
choice or within-component marginalization. An alias being present in output
inventory is not enough when the immutable pair layout only uses another member.
Keep grouping and choice distinct: falsely merging two entities removes their
ordered self-component pair, while choosing a poor alias can lose exact grounding.
At 9786, 62 of the 67 gold triples in the never-selected/lost-before-terminal
pair buckets have an exact kept alias omitted by the fixed representative; four
have a cap-excluded endpoint and one has both endpoints merged into one component.
These are current reachability failures, not 67 new regressions. Three previously
recovered triples specifically lose their correct fixed alias to a shorter member,
despite the exact alias remaining head-proposed, retained and kept with a higher
head score. Fix component admission and within-component choice separately.

The subsequent encoder/H2-only replay reconciles every exact head flag on all 108
document/checkpoint exposures. Of the positive-gold entities absent from both
streams, 55 of 59 at 9450 and 43 of 45 at 9786 have a legal, above-cutoff byte
alternative excluded by document top-K; the remaining four and two fail the saved
joint-score cutoff. None in this subset fails span width or byte-alternative
pruning. Audit/train the actual joint interval-plus-byte ranking under the declared
proposal budget, not just interval classification. Use known positive alternatives
and coverage-valid rivals; do not turn unknown spans into negative targets. Reuse
the existing head before adding another network, increasing width/caps or sweeping
rho/cutoffs. A resource top-K remains a compute limit, not a learned readiness test.

**D. Train duplicate-group decisions and representative utility consistently.**
The full trace includes correct, Fact-accepted facts removed by learned duplicate
links and a different-pair representative. The three newly lost recoveries have
direct duplicate links to another predicted subject group with the same fixed
relation. A persistent place-of-death miss also has a two-edge path ending at a
date-of-death representative; captured pre-projection labels confirm this is a
relation-crossing link, not later output relabeling.

Jointly audit link targets, transitive group effects and representative selection,
rather than lowering link thresholds. Do not rank representatives solely by Fact
probability when grounding quality is different. Use actual predicted entity-group
identity and exact relation semantics as inputs/eligibility constraints where
justified; gold native IDs are not available at deployment and must not become an
inference oracle. Predicted IDs themselves can split true aliases, so a hard
same-ID rule is not automatically correct. Train group consistency and
representative utility on source-rated, known alias/triple equivalence; unknown
annotations remain unknown. Carry this policy with A–C in the same versioned
model update, not a disconnected postprocessing patch.

**E. Keep stochastic query identity separate from bank rank.** All seven lost
wrong-relation cases in the 54-row comparison kept the same selected source spans
but moved to different query indices. The current proposal seed includes that
ordinal and the bank entity indices, so the actual uniform changes as the bank is
reordered. Reconstructed first-relation variates confirm the change; terminal
posterior differences alone cannot isolate learning deterioration from changed
draws or context.

For the new policy, derive pair-phase randomness from stable document/schema and
selected logical-pair identity, plus global call/field and the recorded training
episode occurrence. Do not couple an unchanged pair's draw to unrelated bank
membership or physical batching. Preserve genuine proposal-slot identity in the
span phase. Version the seed policy and keep historical runs reproducible; do not
silently reinterpret old seeds or replace conditional sampling with deterministic
relation argmax. Test reorder/padding invariance and actual sampled distributions.

### 0.3 Design alternatives and return on cost

| Candidate | Expected gain and evidence | Cost and decision |
|---|---|---|
| Explicit schema domains plus shared learned layout/commitment actions | Addresses demonstrated foreign-label competition and an early irreversible decision; lets existing recurrent capacity contribute to decisions. Gain is not yet measured. | Moderate policy/training change; reuse label widths and representations. Recommended integrated direction. |
| Canonical semantic relation heads plus native-schema projection | Shares metadata-proven properties and can reduce label-axis work. Does not by itself fix premature commitments or annotation incompleteness. | Larger mapping/checkpoint migration. Defer unless its benefit justifies the added migration over schema domains. |
| Preserve fixed singleton commitment and only improve first-call proposals | Highest fidelity to the current paper decoder, with no controller cost. Still cannot recover a wrong commitment when a later posterior is correct. | Useful reference, not a complete response to the learned-decision requirement. Manual threshold tuning and calibrated rejection alone are rejected as recall repairs. |

### 0.4 Completed diagnostic protocol — retain for reproducibility

1. Pin the best 9450 bundle and the already pinned 9786 bundle, including model,
   manifest, tokenizer, policy and loader identities. Exact 9750 weights were
   overwritten; no result may be described as an exact 9450-to-9750 replay.
2. Trace **all 54 native validation rows in original order**, including the repeated
   canonical record (53 unique hashes). Do not use the eight-document deduplicating
   selector. Record source-row identity plus canonical hash and occurrence so paired
   joins and metric weighting preserve the referee's exposure.
3. Reconcile the 9450 replay with recorded `[TP,FP,FN] = [28,14,259]` before claiming
   that a paired comparison reproduces production evaluation. If it differs,
   investigate policy/cohort/runtime/numerical or sampling differences rather than
   silently replacing the reference or loosening scoring.
4. Join every native gold triple into lost, gained, persistently recovered and
   persistently missed sets. Sum them back to each exact primary score. Attribute
   losses to the earliest observed decisive stage and retain independent alternative
   query flags; a failed query must not override another query's recovery.
5. Separate raw posterior deterioration from changed draws or query layouts.
   Inspect source-namespace confusion, first observed commitments, later correct
   posterior blocked by a fixed label, Fact/Duplicate decisions and constraint
   effects. The legacy endpoint bucket excludes retained-NR/zero-mass rows and is
   not proof that the physical pair was never selected.
6. For persistently missing endpoints, report the observable head/retained/union/
   linking/selection losses. When an existing capture cannot distinguish a cause,
   extend that specific observation and execute the needed focused case; do not
   label an unobserved mechanism as established.

Use the existing root test binary, external build/kernel caches and a guarded
small diagnostic allocation alongside training. Do not interrupt a validation or
restart training for convenience. If coexistence cannot be made safe, use the CPU
path or report the exact resource prerequisite rather than silently skipping rows.
No broad suite, unrelated architecture change or additional temporary workspaces.

### 0.5 Acceptance and migration

- Per-gold stage counts and paired transitions reconcile on all 54 rows, including
  duplicate exposure; scope limits and any unexplained replay differences are explicit.
- Native schema domains work consistently in targets, normalization, sampling,
  commitments, heads, energy and output. Same-property cross-schema examples and
  different-property lookalikes have separate consumer checks.
- Learned actions can defer a weak early decision and improve a later one without
  gold at inference; no fixed three-call transition or first-relation-call commitment
  silently overrides them. Verify actual policy gradients, masking and resource-cap
  reporting on real recurrent trajectories.
- Proposal/component/alias utility receives nonzero source-valid gradients and is
  exercised on the actual selected rollout. Cover high-scoring head-only proposals,
  a kept correct alias competing with a shorter member, and falsely merged entities
  without injecting gold identities into inference. Preserve declared compute caps.
- Duplicate training and representative selection distinguish known equivalent
  assertions from different subjects/relations and unknown annotations. Exercise a
  transitive relation-crossing group and a Fact-accepted correct fact displaced by
  a worse-grounded representative; no manually tuned link or acceptance cutoff.
- Stable pair draws survive unrelated bank reordering and physical packing;
  document-level phase decisions preserve those identities without batch-wide
  waiting or implicit per-document serialization.
- Preserve exact sampler/circuit/gradient oracles, all-call objective normalization,
  source offsets, packing isolation and unknown-label semantics. Use targeted checks
  and representative runtime proof, not a new full-suite queue or an ablation campaign.
- Introduce explicit model/policy/config identities and documented tensor/optimizer
  migration. Do not load changed semantics as an unchanged checkpoint or reuse stale
  calibration. The current run finishes under its current policy; any subsequent
  training service starts from a declared continuation/import with its own output.

### 0.6 Execution plan: remove the conflicting policies

**Decision:** retain the encoder, existing mention and relation networks, exact
circuit/sampler, raw-byte grounding and resource limits. Replace the competing
selection rules together. No external validator, additional large network,
threshold sweep, larger entity bank or extra encoder depth is part of this repair.

#### Alternatives considered

| Design | Expected benefit, grounded in the diagnosis | Cost / decision |
|---|---|---|
| Repair targets/ranking but keep the current fixed selection rules | Could improve initial proposals, with little execution overhead. Cannot remove retained-first exclusion, first-member alias choice or immediate singleton commitment. | Lowest implementation effort, incomplete correction; reject as the whole solution. |
| Replace selection policies using existing representations and small trained outputs | Directly removes each observed deterministic override while retaining the expensive backbone and exact probability machinery. | Moderate implementation/training effort; recommended. New policy quality and runtime cost remain unmeasured. |
| Replace the extraction system with a new end-to-end set decoder and canonical relation head | Could unify assignment and output decisions more extensively. No measured evidence that it would outperform the targeted replacement here. | Largest implementation, checkpoint and training migration; reject for now because the additional return is unproven. |

#### Removal and replacement contract

| Remove from the new execution path | Replacement | Observable guarantee |
|---|---|---|
| Unrestricted competition across native output schemas | Required output-schema domain, shared by every label-dependent operation | An out-of-schema label cannot be sampled, committed or emitted; native scoring stays exact. |
| Bank rank/query ordinal as pair random identity | Document/schema/exact logical pair identity with call, field and occurrence | Reordering unrelated bank entries cannot change an unchanged pair's random variate. |
| Retained-presence-first component ordering | One learned component-utility score over both proposal streams | A head-only component is not excluded merely because it lacks retained provenance. |
| First legal alias as the fixed endpoint | Shared learned alias utility for predicted, gold-bank training and provided inference | Usable aliases compete by learned score; metadata alone does not select an endpoint. |
| Fixed three-call layout transition | Learned per-document continue/form-bank action | Documents change layout because of a trained action, except explicitly reported compute-limit completion. |
| Singleton zero dependence as automatic readiness | Learned per-query continue/commit action | A zero-dependence singleton can remain uncommitted while later calls refine its posterior. |
| Unrestricted transitive Duplicate union and max-Fact representative | Relation-compatible learned group admission and learned representative utility | An accepted pairwise link alone cannot bridge incompatible assertions into one output group. |

These guarantees eliminate the *rules* that caused the failures. A learned utility
can still misrank candidates, a learned controller can commit incorrectly, and
same-entity predictions can still be wrong. End-to-end quality must be measured.

#### Step 1 — Make schema and logical identity explicit

Implement schema-domain propagation through data preparation, training examples,
inference requests, normalization, targets, sampling, commitment, Fact, energy and
output. Require an explicit schema in new inference requests; a bundle may declare
one default, but absence of both is an error rather than a guessed namespace.
Use the exact declared schema only; metadata-equivalence sharing is not implemented.

Define stable span/pair identities before changing bank construction. Pair identity
uses the selected raw source spans and their subject/object roles, not group rank;
changing the selected grounding legitimately changes identity. Training occurrence
and proposal-slot identity remain explicit. Version both contracts in the bundle.

**Exit:** same-property cross-schema and different-property examples behave
correctly; all label consumers use the same domain; pair draws survive bank reorder
and packing changes. No schema-stripped evaluation or obsolete API fallback.

#### Step 2 — Make the mention head's evidence usable

Train/audit the actual decoded joint interval-plus-byte score under the existing
proposal budget. The measured H2 top-K misses justify ranking work, not a larger
width or a manually lower cutoff. Preserve source-known negative masks: an
unannotated span is not automatically a negative.

Score each linked component using existing mention representations, head scores
and retained evidence as learned features. Select at most the existing 32 by that
utility; delete retained-presence precedence. Within each chosen component, select
one alias by learned grounding utility rather than earliest byte order. Choose
this single-alias design over alias Cartesian expansion: it addresses the observed
shorter-alias failures without multiplying relation rows. Preserve other aliases
in entity metadata. Use the same single selected-alias pool in gold-bank training and provided inference.

Train component, alias and same-entity decisions with source-valid labels on
model-produced candidates. Use losses on candidate scores before discrete
selection; do not assume gradients pass through top-K or argmax. Include the
observed false same-entity merge in the existing linker's target/gradient checks:
alias selection cannot undo a component that incorrectly contains both endpoints.

**Exit:** actual selection can retain a better head-only component over a worse
retained component and can select the correct longer alias. Unknown examples
remain masked. Retain at most 32 components and 992 ordered non-self pair rows per
document; no gold candidates or entity IDs enter deployed inference.

#### Step 3 — Let refinement influence the final decision

Implement the two trained actions together, reusing current hidden/posterior
features: document-level continue/form-bank and query-level continue/commit.
Choose explicit commitment, not repeated overwriting of already committed facts:
before commitment, later calls may change the candidate; after commitment, the
existing absorbing-state semantics apply. No relation argmax replaces exact
sampling. Dependence remains an input, not an automatic acceptance gate.

Keep ten calls available initially. Treat ten as a declared maximum compute budget,
not a learned stopping point. Reserve the work needed to construct and evaluate
the pair layout before exhausting that budget; any forced transition/decision is
reported separately and must not become the normal unreported execution path.
Execute differing document phases in compatible batches with stable identities,
not a batch-wide readiness vote.

Warm-start action learning from source-rated intermediate outcomes, then train on
the trajectories the new actions actually induce. Use a documented structured
decision-loss estimator for the discrete actions; ordinary extraction
backpropagation through an argmax is not sufficient. The objective combines
source-valid extraction quality with measured execution cost. Its compute-cost
weight is a declared training choice, not a validation-tuned acceptance threshold.

**Exit:** a weak initial relation can remain uncommitted and a later better
proposal can be committed; no fixed round-4 or hidden dependence gate overrides
the action. Prove action gradients, known-label masking, phase packing and lack
of always-commit/always-defer collapse on real recurrent execution.

#### Step 4 — Replace destructive Duplicate grouping

Keep the existing Duplicate network's representations, but replace pairwise
union-find closure with learned admission to a compatible assertion group or a
new group. Enforce deterministic relation compatibility using the explicit schema
and proven semantic identity; place of death and date of death cannot belong to
one equivalent-assertion group. Do not enforce gold-ID equality or assume different
predicted entity IDs always mean different real entities.

Train subject/object equivalence and group admission using known source aliases
and triple equivalence, including model-produced false merges. Make admission
depend on the proposed group's grounding evidence, not just one positive edge to
one member. Use stable candidate ordering and compact group summaries; do not
introduce an all-pairs dense tensor over every relation query.

Select the output representative with learned grounding/assertion utility using
Fact probability as one feature, not the entire ranking rule. Preserve Fact as
the trained validity decision; align its targets with the requested schema and
unknown annotations rather than removing rejection wholesale.

**Exit:** relation-crossing transitive bridges cannot occur; the different-subject
and displaced-correct-fact cases exercise the learned equivalence and representative
decisions. A false prediction remains possible, but the old unrestricted closure
and max-Fact-only override are gone. Document training targets and the new decoder
as an extraction-specific adaptation.

#### Step 5 — Train and release one replacement policy

Steps 1–4 may use separate implementation changes, but ship as one policy version.
Start from a pinned existing checkpoint; reuse compatible parameters and initialize
only the changed outputs. Specify optimizer-state reuse/reset by parameter identity
and rebuild calibration for the new policy. Finish the current run unchanged;
any continuation uses a separate service/output directory and explicit import.

Delete superseded execution branches, config selectors and incidental tests.
Preserve historical source/checkpoints for reproducibility, not runtime aliases or
silent compatibility paths. Update all training, validation and extraction callers.

Train candidate utility and action outputs with the backbone initially reused;
then jointly fine-tune on actual replacement-policy trajectories so frozen-bank or
old-policy teacher outcomes do not become the permanent target. No automatic
assumption that another fixed number of epochs will solve the problem.

#### Verification, quality and cost

Use small deterministic CPU cases for the removed mechanisms and existing
mathematical oracles; no full-model regression suite before each edit. Build the
existing root test binary once after integration. Then run a short real CUDA
training/extraction scenario proving finite updates, nonzero new-policy gradients,
real learned actions, unchanged source/unknown semantics and the resource limits.

Replay the exact 54 validation rows to compare all lost/gained/persistent cases,
including ReDocRED's persistent 0/58, not just the previously lost 16. This cohort
is now development evidence; require broader held-out validation before deployment
and leave the final test set unopened until selection is complete. Report native
precision, recall, F1, source breakdown, selection coverage and forced-at-cap
frequency. Architecture checks passing is not production readiness.

At the existing 32-component cap, pair work remains at most 992 rows/document
(7,936 for eight full documents). New small scorers add candidate work; phase
fragmentation and group admission may add latency, while learned stopping may
save work. These are structural estimates, not measured speedups. Measure peak
memory and latency/throughput on the actual short and long validation documents
and representative production batches. Keep current 80 GB/27 GB runtime settings
and external caches; no claim of negligible overhead until measured.

**Completion:** all listed old policies are absent from the new path, targeted
behavior/gradient/runtime checks pass, and the trained replacement improves native
validation quality without hiding precision, source or execution-cost regressions.
If it does not, retain the existing deployed model and report the failed quality
gate; do not rescue the result with hand-tuned thresholds or relaxed scoring.

### 0.7 Proposed: circuit-based progressive soft masking (state circuit) — 29 October 2026

**Status:** implemented on CPU as policy `learned_output_heads_v9_state2` (step 9
supersedes the allowed sets of steps 3 and 5 and the controller of step 6); no CUDA run,
training or quality measurement. Nothing here changes v7/v9, launches training or
replaces a deployed bundle without explicit user approval.

#### Problem

In the production joint-query loop (`diffusion_scheduler.rs`,
`advance_committed_state`, `PointerHead::fields_committed`) the denoiser reads
**hard** inputs: an exact value embedding for supplied/committed fields and a
learned MASK embedding otherwise. Soft `Z`/`rho` updates remain only for the
evidence span and annotation-only experiments. The coupling circuit's
self-excluded marginals feed the refinement-action policy and auxiliary heads,
not the denoiser input. Limits:

1. An unresolved field carries no information to the denoiser: it is MASK until
   committed, so partial certainty and joint uncertainty (subject ⇔ relation ⇔
   object) never reach the next call.
2. Commitments are absorbing (`commitment.rs`); there is no partial reveal and no
   remasking.
3. Feeding the coupling posterior in instead would make the coupling circuit
   double as state and proposal model: shared parameters across objectives, and
   its belief re-entering its own leaves through ψ on the next call.

#### Design: two circuits, separate jobs

| | State circuit (new) | Coupling circuit (existing, unchanged) |
|---|---|---|
| Inputs | encoder/source features + evidence `S`; never the current call's denoiser logits or circuit posterior | denoiser logits ψ + evidence `S` |
| Output | marginals `P_s(x_f | S)`: the soft state the denoiser reads | exact joint proposals, joint NLL, confidence, dependence |
| Training | denoiser losses end-to-end (+ optional own NLL auxiliary) | its existing joint NLL only |

Evidence `S` per field `f ∈ {R, SS, SE, OS, OE}` is an allowed set, stored as a
`[B,Q,V_f]` Boolean mask on the call (`CircuitCall::restricted`). Leaf potentials
are already dense `[B,Q,V_f]`, so the mask is the same order as existing per-call
tensors; an index list would save memory only if potentials became sparse.
`|S|=V` is fully masked, `|S|=1` is today's hard commitment,
widening `S` is remasking. The state circuit's emission for field f is
`log Σ_{v∈S_f} g_{f,z}(v)`, computed with the existing compensated high/residual
arithmetic. Its output is soft: the denoiser reads
`Σ_v P_s(x_f=v | S) · emb(v)`, replacing `Z`/`rho` and the coupling-circuit
feedback path. Evidence-span fields stay on the current soft update initially.

Why two circuits rather than one double-tasked circuit: the coupling circuit's
training is unchanged, and the state circuit never sees its own or the coupling
circuit's posterior, only sampled detached `S`, so there is no feedback loop to
amplify confidence. Structurally this is masked diffusion (revealed evidence in,
denoiser joint out) with joint-aware soft masking.

#### Alternatives

| Option | Expected gain | Cost (estimated, not measured) | Risk |
|---|---|---|---|
| **A. State circuit + set evidence (recommended)** | joint soft state, partial reveal, remasking; no interference | ~0.75 M params at K64 (<1 % of 101 M); one extra message pass + marginal read per call, `O(BQVK + BQK²)` | new module, v10 contract |
| B. Coupling circuit double-tasked as state | no extra params | ~one marginal read per call | interference between roles; feedback loop needs self-exclusion + unrolled training |
| C. Keep soft `Z` + absorbing commits | none | 0 | no joint state, no remasking |
| D. A with continuous weights `L ∈ [0,1]` instead of sets | finer evidence | `O(BQVK)` per field, `[B,Q,V]` tensors | ablation only; double counting no longer structural since state output never feeds its own evidence |

#### Steps

1. **Set evidence in the circuit math.** `CircuitCall::restricted` masks leaf
   potentials outside S, keeps the full local normalizer, stores per-state
   `log g_z(S)` as paired coordinates, and renormalizes conditional marginals
   over S. Hard `CircuitEvidence` is unchanged and composes with S. Oracles:
   exhaustive FP64 and finite-difference parity; singleton S equals hard
   evidence, full S equals unrestricted; nested restrictions intersect;
   zero-mass and impossible-evidence `-∞` semantics retained.
2. **State circuit module** (`state_circuit.rs`, done). A second `JointCircuit`
   (default K32) plus encoder-only potentials: a relation prior and four
   source-token bilinear scores from the query vector. Potentials are built once
   per batch; each call only restricts and reads (`StateCircuit::read`). Own
   endpoint tables. ≈1.78 M parameters at H=512, R=942, K=32 (endpoint queries
   1.05 M, relation prior 0.48 M, circuit 0.24 M), ≈1.8 % of the model.
   Caveat: source-query pair features are position-only, so before S narrows the
   state is a positional prior; query content then enters only through S.
   Ablations: K16/32/64, low-rank endpoint queries, one encoder-bank read for the
   query vector.
3. **Forward corruption for training** (`StateCircuit::corrupt`/`allowed_around`,
   done). Per field, one uniform u: with probability p the field is fully masked
   (covers the first inference call, which a continuous schedule almost never
   samples); otherwise `t=(u−p)/(1−p)` and S = gold ∪ the `round(n^t)−1` legal
   values ranked highest by the state circuit's own detached full-support prior
   (n legal values; geometric from singleton to full). Inference uses the same
   kernel around a sampled center. Deterministic hard-negative ranking keeps the
   kernel replayable from one variate per field; Gumbel-perturbed ranking is an
   ablation. p is an engineering default to tune, not measured. The replayable
   variates use a new stream (10) in `production_refinement_rng.rs`, added when
   the training loop consumes it (step 4). Unknown gold stays fully masked.
4. **Denoiser input** (done, flag-gated). `AnnotationDenoiserConfig::state_circuit_states`
   defaults to `None`: model, checkpoint tensors and the posterior-policy hash are
   unchanged (the null key is omitted from the hash), and native validation rejects
   `Some` until step 7 defines its policy. When on, `refinement_rollout_window`
   builds state potentials once per batch from `pairs.pairs` and reads the state
   every call given supplied/committed hard evidence; S stays full until step 5.
   An unresolved relation or endpoint input is MASK + its expected embedding under
   the state; committed and supplied fields stay exact. Training and extraction
   share this path. The state circuit trains end-to-end through denoiser losses
   only. `|S|` and "still allowed" input features are deferred until S can narrow.
5. **S across calls** (done). Each call rebuilds S per unresolved field around a
   center with the step-3 kernel; supplied/committed fields stay unrestricted (hard
   evidence). The coupling circuit still samples given only hard evidence, so a draw
   can leave S: S is soft guidance, rebuilt every call, never absorbing.
   - Call 0 is fully masked; call i centers on call i−1's exact draw (candidate fields
     with a defined draw) at that field's level. Step 5 used a fixed schedule
     `t = 1 − i/(calls−1)`; step 6 makes the level a learned action.
   - Training (A5): a per-document 1:1
     gold/sample bit (`state_gold_episode`, alternating per update, keyed apart from
     the bank mix). Gold centers exist only where targets precede the rollout: R in
     pair windows (first label of the union set). Source spans are matched after the
     rollout, so span windows always center on draws. The exp004 non-A5 path rejects
     the state circuit. The coupling likelihood never conditions on S.
   - Each `RefinementRound` keeps the state it fed the denoiser (`state`) and its draw
     validity (`proposal_valid`).
   - Caveat found while testing: CPU objective replay is not bit-exact on the base
     revision either (`exp004_a5_training_updates_…` fails there by ~1e-5 relative);
     the level stream itself replays exactly.
6. **Controller** (done). Hard commitment stays the absorbing stop action (it ends a
   query's compute and fixes its output, so Fact, energy and hard rules read final
   commits unchanged). S is the reversible provisional layer: each field has a level
   `t ∈ [0,1]` (1 = fully masked) and `StateActions` chooses, per unresolved field of a
   continuing query, shrink (`t − 1/(calls−1)`), hold, or remask (`t = 1`). It lives in
   the optional `StateCircuit`, reads detached features (denoiser hidden, per-field
   level, state entropy/top probability, the draw's state log probability, centered
   flag, call progress) and starts with a shrink bias, so the untrained argmax
   reproduces the step-5 narrowing schedule. Training samples actions on-policy with
   stream 10 (repurposed from random levels); inference takes the argmax. Its records
   join the existing `loss_with_returns` (same detached return, compute cost, baseline,
   fixed reference scale) but are kept apart from the layout records that the span
   loop indexes by call. Remask resets to full support; partial widening is an
   ablation. With the controller, training no longer draws random levels: S
   diversity comes from the policy's own exploration.
7. **Contract and import.** *Done.* Policy `learned_output_heads_v9_state1`
   (not v10: that name and `--import-v9` belong to the Kron/HOLA line), A5 and
   K32 only; v9 configs that enable the state circuit are rejected. Manifest
   switch `state_circuit_schedule_policy` appears only when enabled, so v9 bundles
   load unchanged. `prod_train --add-state-circuit V9_BUNDLE NEW_OUTPUT` keeps every
   v9 value, ID and Adam moment, initializes only `denoiser.state_circuit.*` and
   clears validation scores; CPU round-trip test. README, `joint_circuit.md` and
   `a5_mentions_first.md` describe the policy; absorbing commits are unchanged.
   Still A5 training only (`production_query` refuses it).
8. **Review fixes.** *Done.* (a) Per-field soft-input gate initialized to zero: the
   imported model reproduces v9 exactly (CPU test against the model without the
   state circuit). (b) Direct gold-event NLL for the state circuit, once per window,
   weighted by executed calls / horizon / logical documents, added to the total and
   logged as `state_nll`; it trains the ranking prior and potentials while the gate is
   closed. Supplied endpoints get no gradient (gold-bank episodes train R only).

9. **Continuous evidence, provisional choices, tuples (state2).** *Done on CPU.*
   - **Finding that shaped it.** In A5 a commit is the stop decision: `select_commitments`
     writes all candidate fields of a query (pair windows) or of a document's queries
     (span windows) at the call whose learned action stops them, or at the cap, and the
     query receives no later call. Active queries are resampled every call from
     `E_sup` alone, so the coupling circuit never conditioned on a model choice it could
     not revise. The only exclusion of candidates was the state1 allowed set. Measured
     in the one-update CUDA log `head-circuit-one-update` (step 9132, 7 microbatches of
     4×512 tokens, 256 slots per row): 13,332 span query-calls all formed banks at call 1
     and 36,920 pair queries committed at their first pair call; no query took a second
     call. Under that action policy provisional evidence never acts; only the call-0
     marginals and tuples would.
   - **Evidence.** `CircuitCall::weighted` (log evidence, FP64-enumerated). One center
     per field, `log L = -level·(9 + ln(n-1))` off-center, floor at level 1, recomputed
     each call from the unchanged encoder potentials. Levels: `min(repeats,3)/3` over
     consecutive equal draws, the same rule in inference and training sample episodes;
     gold-centered training fields (pair-window R, 1:1 episodes) draw levels from stream
     10 (repurposed from the controller), 0.25 fully masked.
   - **Finalization.** Unchanged and now tested: values, bytes, statistics and the
     writing call come from the stopping call; no later call or draw touches them.
   - **Tuples.** `M` (2–4, default 3) exact joint draws per call with proposal variates
     rotated by `m/M`; the denoiser attends to their role-preserving embeddings in the
     same call through gated attention (width 64). Marginal expectations stay.
   - **Training.** Per-call state gold NLL under that call's evidence, after matching for
     span windows; denoiser objectives unchanged. Both gates start at zero; at zero only
     the gates get gradient, the tuple projections after the first update. The state
     controller and its REINFORCE records are removed: their only effect was choosing
     levels, which the repeat rule now sets without terminal-return variance.
   - **Contract.** `learned_output_heads_v9_state2`, `state_circuit_tuples = 2..4`
     required with the state circuit, schedule switch
     `previous_draw_centered_repeat_ramp_3_cap_9_nats_…_v1`. state1 is not loadable; it
     never left this workspace.

   | Candidate | What it keeps | Cost per call (CPU, release, ndarray, 4×512 tokens, 256 queries/row, H512, R942) | Verdict |
   |---|---|---|---|
   | Marginal feedback only (existing gate, unweighted or set evidence) | soft per-field input; no joint coupling in the input, no revision of excluded values with sets | state marginals 3.5 s (measured), on top of the K64 coupling decision work 11.1 s (measured) | cheapest; loses joint consistency in the input |
   | **Continuous evidence + revisable provisional choices + 3 tuples (chosen)** | candidate survival, joint tuples, revision by later cross-field evidence | inference read 10.8 s (measured: marginals 3.5 s + tuples ≈7.3 s); training call 25.7 s and 10.4 GB peak RSS vs 25.1 s and 6.8 GB for one supervised K64 coupling call (measured) | best expected return; tuples dominate its cost, so M=2 is the first cost lever |
   | Separate denoiser rollout per hypothesis | full hypothesis-specific denoising | ≈(M-1) extra denoiser and coupling calls per query-call (estimated from structure; the denoiser's per-call share of the 208.7 s update was not separately logged) | rejected: multiplies the dominant cost |

   CPU numbers are not GPU numbers: the CPU oracle path may materialize intermediates the
   fused GPU kernels avoid, and autodiff graphs of every executed call stay alive until
   backward, so per-call memory adds across calls for both circuits. GPU cost, peak
   memory and active query-calls under a policy that continues must be measured on CUDA.

#### Ablations (after A passes its gate)

- Share source-cached endpoint tables between circuits (memory vs interference).
- Option D: continuous evidence weights.
- Progressive latent masking: state evidence over the 32 group-gate groups
  (coarse) before states (fine), targets from `P(z | gold)`; state circuit only.

#### Verification, quality and cost

- CPU oracles for step 1–2; short real CUDA run: finite updates, nonzero gradients
  in both new modules, coupling-circuit NLL trajectory unaffected.
- Measure per-call forward/preparation time and peak memory against v9 at
  production sizes (Q=992, real V, K64). The cost table is an estimate.
- Native validation precision/recall/F1 for A vs v9 at equal call budget; report
  remask frequency and how often a reversed commitment became correct.
- **Completion:** A beats v9 on held-out native validation without precision or
  cost regressions; otherwise keep v9 and report the failed gate.


## 1. Target platform (measured on this machine, 2026-10-13)

| Item | Value | Source |
|---|---|---|
| GPU | Intel Arc Graphics (Meteor Lake, Xe-LPG), integrated; kernel driver i915 | `vulkaninfo`, `/proc/self/fdinfo` |
| Driver / API | Mesa 26.2.4 ANV, Vulkan 1.4.354 | `vulkaninfo` |
| Memory | shared system RAM: 78 GiB total, ~26 GiB available when measured; max single allocation 0xEA2F4E400 B (≈58.5 GiB) | `free -g`, `vulkaninfo` |
| Compute limits | subgroup 8–32 (size control on), 48 KiB shared memory per workgroup, 1024 invocations per workgroup | `vulkaninfo` |
| Float types in Burn | `f32` yes, `f16` yes, **`bf16` no** (`Device::supports_dtype`) | `cargo run --release --bin gpu_probe` |
| Cooperative-matrix / BF16 shader extensions | not exposed (`VK_KHR_cooperative_matrix`, `VK_KHR_shader_bfloat16` absent) | `vulkaninfo` |
| NVIDIA / CUDA | none (`nvidia-smi` fails, no NVIDIA PCI device) | `lspci` |
| Toolchain | rustc 1.99.0, cargo 1.99.0; Burn 0.22.0, CubeCL 0.11.0, wgpu 30.0.1 | `cargo` |

Probe results (`src/bin/gpu_probe.rs`, release build, `Device::vulkan(DeviceKind::IntegratedGpu(0)).autodiff()`):

| Timed workload (per pass) | First pass (shader compile + autotune) | Steady state |
|---|---:|---:|
| Burn `attention` with a dense `[T,T]` radius-128 bool mask, 8×64 heads, T=1024, forward + backward, **plus** the mean-square loss, the query-gradient norm and two host scalar reads | 26.4 s cold cache, 1.3–1.4 s warm cache | 83–102 ms |
| `[4096×512]·[512×1024]` f32 matmul incl. a sum + host readback per run | — | 20–25 ms (172–211 GFLOP/s) |

These numbers show only that Burn selects the Arc GPU through Vulkan and that the backward pass yields a finite,
nonzero **query** gradient there (key and value gradients were not inspected). They are not targets and say
nothing about the model's speed: the probe uses a dense `[T,T]` mask (quadratic in `T`), not the spec's
radius-128 operator, and no model component exists yet.

**Backend and features.** `burn = { version = "0.22", features = ["vulkan", "fusion", "autotune", "extension",
"cubecl", "store"] }` (`cargo check --release` resolves). `Device::vulkan(DeviceKind::IntegratedGpu(0))` pins the
wgpu backend to Vulkan/SPIR-V; `.autodiff()` on the device enables gradients. `extension` exposes `burn::backend`
(`burn-core-0.22.0/src/lib.rs:56–58`), `cubecl` exposes `burn::cubecl` (`burn-0.22.0/src/lib.rs:300–304`),
`store` exposes `burn::store::BurnpackStore` (`burn-0.22.0/src/lib.rs:230–234`, `burn-store-0.22.0/src/lib.rs:128–129`).

**Custom GPU operation pattern** (installed sources; template: `burn-signal-0.22.0`):
- One extension trait per operation, `#[backend_extension(Cube, Autodiff, Fusion)] pub trait XOps: Backend`.
  `Cube` is the execution selector for every CubeCL runtime; `Wgpu` and `Cuda` are not selectors
  (`burn-backend-extension-0.22.0/src/lib.rs:76–82`; validation in `src/extension.rs:66–96`).
- The trait has a forward method and a separate backward method, both taking/returning backend tensors
  (`FloatTensor<Self>`, `IntTensor<Self>`), synchronous and non-generic.
- `impl XOps for CubeBackend` launches the CubeCL kernels (`burn::backend::wgpu::CubeBackend`,
  `burn-core-0.22.0/src/backend.rs:28`, `burn-wgpu-0.22.0/src/lib.rs:37`; pattern `burn-signal-0.22.0/src/backends/cubecl.rs:5`).
- With the `fusion` feature the `Cube` dispatch backend is `Fusion<CubeBackend>`
  (`burn-cubecl-0.22.0/src/lib.rs:82–83`), so a `Fusion<B>` implementation is required. The `Fusion` selector
  generates it when every method carries `#[fusion(meta = …)]` (or `dtype`/`shape` expressions) describing the
  outputs as `burn::backend::fusion::custom::TensorSpec` values; tuple outputs are allowed
  (`burn-backend-extension-0.22.0/src/lib.rs:91–129`, `burn-fusion-0.22.0/src/custom.rs:22–32`). Fallback if a
  signature does not fit: handwritten `impl XOps for Fusion<B>` as in `burn-signal-0.22.0/src/backends/fusion.rs:25`.
- Autodiff is handwritten: `impl<B: Backend + XOps, C: CheckpointStrategy> XOps for Autodiff<B, C>`; the forward
  calls `B::forward`, registers a `Backward<B, N>` struct through `prepare::<C>(…).compute_bound().stateful()`, and
  its `backward` calls `B::backward_method` and registers each input gradient
  (`burn-signal-0.22.0/src/backends/autodiff.rs:12–80`; three-parent example `burn-autodiff-0.22.0/src/ops/module.rs:28–62`).
  Types come from `burn::backend::Autodiff` and `burn::backend::autodiff::{ops, checkpoint, grads}`
  (`burn-dispatch-0.22.0/src/lib.rs:91–94`). The macro generates no backward pass (`burn-backend-extension-0.22.0/src/lib.rs:71–73`).
- Model code calls the op through a `Tensor<D>` wrapper using `Tensor::into_dispatch` / `Tensor::from_dispatch`
  (`burn-tensor-0.22.0/src/tensor/api/extension.rs:54,67`).

No installed test runs a CubeCL custom backward under fusion (`burn-0.22.0/tests/backend_extension_runtime.rs`
uses CPU backends), so M0 must demonstrate it on this device before any model kernel is written.

CPU reference oracles for tests are plain Rust `f64` code, so GPU kernels are compared against something that is
not themselves.

## 2. What maps onto existing Burn pieces and what needs custom kernels

| Spec component (§) | Burn 0.22 building blocks | Custom CubeCL kernel? | Gate before coding |
|---|---|---|---|
| NFC + raw-byte offset map (§1.1) | none (pure Rust, `unicode-normalization`) | no | — |
| SentencePiece Unigram + byte fallback (§1.1) | none; tokenizer runs on CPU outside Burn | no | G2 |
| Factorized embedding 131072→256→512, 4-stream init (§1.2) | `nn::Embedding` + `nn::Linear`; per-stream trainable scale/offset `Param`s | no | G3 (init) |
| oHC 4-stream SO(4) wrapper (§2.1) | `nn::RmsNorm`, `nn::Linear`, tensor `matmul`/`stack` on `[B,T,4,4]×[B,T,4,512]` | no | G3 |
| Relay sidecar `G` (§2.1.1): 16 learned relays × 4 streams per document, oHC read/write at stages 6 and 11, pass-through elsewhere | `Param` `[16,4,512]` broadcast per document; the same oHC read/write ops on `[N_doc,16,4,512]` | no | G3 note: whether relay positions share the stage's oHC controller parameters (record the choice) |
| Local attention stage 1, radius 128 (§3.1.1) | `nn::RotaryEncoding` and Q/K/V/O projections via `nn::Linear`; the windowed attention itself | **yes**: windowed attention forward + backward (design below) | — |
| Hybrid local + 16-relay attention, stages 6 and 11 (§3.1.2) | source and relay Q/K/V/O via separate `nn::Linear`s; relay queries via Burn `attention` (§2.3) | **yes**: the §2.2 kernel extended with the 16 relay keys of the query's document in the same softmax (§2.3) | G7 |
| Dynamic undecimated wavelet (§3.2) | `burn::tensor::module::conv1d` with depthwise filters and dilation (filters fixed or trainable: G4 finding), `Tensor::pad(PadMode::Reflect)`, `sigmoid` gates | no | G4 |
| Lngram, 3 modules (§3.3) | `nn::Linear` discretizer, integer address arithmetic on `Int` tensors, `nn::Embedding` tables `[16384,8]` and `[262144,8]` | no for lookup; surrogate gradient decided by G5 | G5 |
| Bidirectional GDN-2 (§3.4) | projections via `nn::Linear`; the recurrence itself | **yes**: forward scan + backward scan | G6 |
| SwiGLU ×3 (§3.5) | `nn::SwiGlu` (512→1024, holds both gate and value projections, `burn-nn-0.22.0/src/activation/swiglu.rs:39–45,65–93`) + `nn::Linear` (1024→512) | no | — |
| Early/final banks (§4) | 4× `nn::Linear` 512→512, computed once per document | no | — |
| Mention / entity pooling and pair features for supplied entities (§1.3, §5); source-boundary pointer heads and query features (§6.2.1, EXP-004) | `nn::Linear` query/pointer projections, `select`/`gather`, masked softmax over the `T+1` token axis and the per-piece byte axis; sin/cos query-index features | no | — |
| Soft annotation diffusion (§6) | `nn::Embedding` for label/mask/step embeddings, `attention` for the two cross-reads (`Q_len=M`, `KV_len=T`), gather-based graph-neighbor attention over an explicit neighbor list, `softmax`, `clamp` | no | — |
| Energy / exact constraints (§7) | tensor ops (energy); CPU solver for small factor components | no | after M9 |
| Training (§8) | `optim::AdamWConfig`, `lr_scheduler` (linear warmup + cosine, sequential composition), `grad_clipping` (norm 1.0), `nn::loss::CrossEntropyLoss`; own training loop (the EXP-004 phase-2 objective runs an attached 4–8 round chain per mode with Hungarian matching) | no | — |
| Checkpoints (§8.3) | `burn::store::{BurnpackStore, ModuleSnapshot}` (`save_into`/`load_from`, `burn-store-0.22.0/src/traits.rs:51,166,181`) + bundle directory (M5) | no | — |
| Long documents (§13 `max_tokens: 4096`, `document_chunking`) | pure Rust window planner + tensor `slice`/`cat` | no | D5 |

### 2.1 Why local attention needs its own kernel
In Burn 0.22 the window can only be expressed as a mask applied after the scores are computed:
- With autodiff on (training), `attention` lowers to `attention_fallback`
  (`burn-autodiff-0.22.0/src/ops/module.rs:2023–2031`), which forms the full `[B,H,T,T]` score matrix, masks it,
  takes the softmax and keeps it for the backward pass (`burn-backend-0.22.0/src/backend/ops/modules/attention.rs:26–49`).
  At T=2048 with radius 128, a query sees at most 257 keys; counting document edges there are 509,824 valid
  pairs per head (248.94 keys per query on average), so 87.8% of the dense score pairs are computed and stored
  only to be masked away. Projections and other operators are not part of this percentage.
- Without autodiff (inference), the CubeCL flash kernels (`burn-cubecl-0.22.0/src/kernel/attention/base.rs:127–140`)
  avoid storing the full matrix but still visit every key tile; their only structural option is `is_causal`.
- A blocked tensor-op version (128-query blocks against 384-key slices) cuts the waste to about 1.5× but still
  stores the block score tensors and masks their edges after computing them.

### 2.2 Windowed attention kernel design (implemented in M4, measured in M0b)
- **Exact window per query row.** Inputs: `Q,K,V: [B,8,T,64]` (RoPE already applied), and per-position document
  limits `doc_lo, doc_hi: Int [B,T]` (first and last valid position of the token's document; packed rows hold
  several documents, padding has `doc_hi < doc_lo`). The keys of query `q` are exactly
  `lo(q) = max(q−128, doc_lo[q])` through `hi(q) = min(q+128, doc_hi[q])`. Inside a visited key tile every pair
  is tested with `lo(q) ≤ k ≤ hi(q)`; out-of-window and other-document pairs never enter the softmax.
- **Padded and empty rows.** A padded query (`doc_hi[q] < doc_lo[q]`) writes output 0, LSE 0 and zero gradients.
  A valid query always contains `k = q`, so no valid row is fully masked; tests still cover a one-token document.
- **Forward.** A workgroup owns `Bq` query rows and visits key tiles of `Bk` rows covering
  `[q0−128, q0+Bq−1+128]` (at `Bq=Bk=32`: 288 keys, 9 tiles). Online softmax in FP32. No score tensor.
- **Kept for backward.** Retained inputs: `Q`, `K`, `V` and `doc_lo/doc_hi` (references to the existing tensors,
  not copies; their lifetime extends to the backward pass). Additional saved outputs: `O [B,8,T,64]` and
  `LSE [B,8,T]` (f32). At `B=4, T=4096` (FP32): retained `Q,K,V` 96 MiB, `O` + `LSE` 32.5 MiB, limits 128 KiB;
  backward adds `D` (512 KiB) and the gradients. All of these count in the required bytes (§8.2).
- **Backward without atomics.** Pre-pass `Dᵢ = Σ_c dOᵢc·Oᵢc` `[B,8,T]`. Then two kernels, each output element
  written by exactly one workgroup: (1) query-owned pass computes `dQ` by visiting the key tiles of its window;
  (2) key-owned pass computes `dK`, `dV` by visiting the query tiles whose windows reach its keys (the same
  predicate seen from the key side). Scores are recomputed from the retained `Q`, `K` and the limits, and
  probabilities from `LSE`, in both passes. Floating-point atomics are not used, because their availability on
  this device is unmeasured.
- **Shared-memory budget (FP32, head dim 64, one row = 256 B, limit 48 KiB).** Forward and backward tile sizes
  are chosen separately.

  | `(Bq,Bk)` | Forward `256·(Bq + 2·Bk) + 4·Bq·Bk` | Each backward pass `256·(2·Bq + 2·Bk) + 8·Bq + 4·Bq·Bk` |
  |---|---:|---:|
  | `(32,32)` | 28 KiB | 36.25 KiB |
  | `(64,32)` | 40 KiB | 56.5 KiB (does not fit) |
  | `(64,64)` | 64 KiB (does not fit) | 80.5 KiB (does not fit) |

  Accumulators (`O`, `dQ`, `dK`, `dV`) live in registers; register pressure and occupancy are measured in M0b,
  not assumed. Tile sizes are chosen from the M0b numbers within this budget.
- The dense masked version and the blocked tensor-op version stay as test oracles.

`SparseGlobalAttention1/2` in the denoiser (spec §4.1, §6.4) are different: their query length is the number of
candidate slots in one slot chunk, so Burn's `attention` with a padding/document mask is used there; large `M` is
handled by slot chunking (M9).

### 2.3 Hybrid relay attention (stages 6 and 11; spec §2.1.1, §3.1.2)
- **Relays per document.** Packed rows hold several documents, and spec §3.1.2 forbids cross-document attention,
  so every document has its own 16 relays: `G: [N_doc,16,4,512]`, initialized from the learned `[16,4,512]`
  parameter, with a position → document index `doc_index: Int [B,T]` (from `BatchLayout`). Relay projections
  give `Q_G,K_G,V_G: [N_doc,8,16,64]`; source projections give `Q_H,K_H,V_H: [B,8,T,64]` (RoPE on source
  positions only; relays get no rotary phase, convention recorded in the attention reference note).
- **Source queries: kernel extension.** The §2.2 kernel takes `K_G, V_G` and `doc_index` as extra inputs. After
  its window tiles, each query row visits the 16 relay keys of its own document as one more key tile, inside the
  same online softmax (one max, one sum, one `LSE` per query). The relay tile reuses the key/value tile buffers
  (16 ≤ `Bk` rows), so the §2.2 shared-memory budget is unchanged. Padded queries still write 0. Stage 1 calls the
  kernel without relays (unchanged path).
- **Backward.** The query-owned pass adds the relay tile to `dQ` (scores recomputed from `Q`, `K_G`, `LSE`); the
  key-owned pass for source keys is unchanged. For the relays the pass also writes the per-query relay
  probabilities `P_G` and score gradients `dS_G`, `[B,8,T,16]` each (8 MiB each at `B=4, T=4096`). `dK_G` and
  `dV_G` are then sums over the source queries of each document, done with Burn matmuls against a per-row
  document one-hot `[B,D_row,T]` (`D_row` = most documents in a row): no atomics, linear in `T`. Gradients that
  the relay queries send to `K_H, V_H` come from Burn autodiff of the relay-query attention below and are added
  by autodiff.
- **Relay queries: Burn attention.** Relay query `a` of document `d` attends to every valid source position of
  `d` and to the 16 relays of `d`: `attention(Q_G, cat(K_H rows, K_G), cat(V_H rows, V_G), mask)` with a document
  mask that opens exactly `d`'s valid positions in its row plus `d`'s relays. Under autodiff this stores
  `[·,8,16,T+16]` scores per document, linear in `T`; no `[T,T]` tensor exists.
- **Synchronous update.** `Y_H` (kernel) and `Y_G` (Burn attention) are both computed from the same pre-stage
  projections, then written through oHC; neither sees the other's output in the same stage.
- **Oracle.** A dense masked `f64` reference over the `T+16` positions per document (one softmax per query) for
  short sequences, forward and backward with padding and packed rows; the production path is compared against it
  before any tuning (spec §3.1.3).
- **Gate G7** (reference note `docs/references/relay_attention.md`): masked local/global semantics and separate
  projections from [22–24], the relay position-encoding convention, and the oHC controller choice for relays.

## 3. Decisions the user must make and proposed deviations

| ID | Topic | Why it is open | Default until answered |
|---|---|---|---|
| D1 / EXP-001 | **Training precision.** Spec §0, §8.3 and §13 require BF16 activations with FP32 sensitive ops; the local Intel Arc cannot execute BF16 in Burn. | **Decided (user, 15 Oct 2026): CUDA on the DGX Spark GB10, BF16 mixed precision for components passing the independent f64 gates, FP32 for any failing component.** Vulkan remains the default local backend, with FP32 available everywhere. | `train.precision = bf16_mixed | fp32`; explicit casts, FP32 norms/softmax/LSE/GDN-2 state/decay/losses/master weights. Kernel, component, Xid and timing evidence is recorded in [`docs/references/precision.md`](docs/references/precision.md). |
| D2 | Training / evaluation data | MultiTACRED (spec ref [13]) is LDC licensed; no dataset is in this repo. | Synthetic tasks (M5, M14) until data is provided. |
| D3 | Tokenizer training corpus | Spec §1.1 requires script-stratified multilingual text. | Tokenizer code + tests land with a small fixture model; the 131072-piece production model waits for the corpus. |
| D4 | Pretrained multilingual teacher (§8.2) | Optional distillation source; choice and licence are the user's. | Train from scratch. |
| D5 | Documents longer than `max_tokens: 4096` (§13 `document_chunking: overlap_with_span_reconciliation`, `sparse_global_attention.keys: all_valid_source_tokens_T`) | The spec names the policy but not window overlap, window boundary behavior, or how global reads see a chunked document. | Overlapping encoder windows of ≤4096 tokens, overlap 512 tokens. **Window boundaries:** each window is encoded as its own document — attention limits `doc_lo/doc_hi` stop at the window edges, each window has its own 16 relays initialized from the learned relay parameter (no relay state crosses a window edge), GDN-2 state resets at the window edges (forward scan at the start, reverse scan at the end), wavelet edges use the G4 boundary rule, Lngram prefix positions follow G5. **Ownership:** a token position is owned by the window in which its distance to the nearest *artificial* window edge (original document edges do not count) is largest; ties go to the earlier window. An owned position near a seam therefore has ≥256 tokens of window context on the seam side, more than the 128-token attention radius; this does not make the chunked encoder equal to an unchunked one (wavelet support reaches ~286 positions, GDN-2 state and the relays span the whole window). Document-level `H_early`/`H_final` are assembled from owners. Entities, source-boundary queries, both global reads and diffusion run once on the assembled document, so global reads and pointer heads cover every valid position of the complete document and window overlap cannot duplicate a span or relation. Queries resolving to the same mention-level triple are merged only when both byte spans and the relation are identical (EXP-004); no text-based or coreference merging. |
| D6 | Success gates (§10 "to define before experiments") | Absolute F1 gain, confidence-interval method, cost ceiling, tail-language and contradiction thresholds are the user's choice. | No quality/cost comparison experiment (M14 ablations, A0–A18) starts until D6 is recorded in `docs/eval/gates.md`. Before that only correctness tests and runs labeled exploratory (M0b, M8 cost, synthetic sanity training) are allowed; exploratory runs are never reused as ablation results. |

```yaml
deviation_id: EXP-001
baseline_component: training precision (spec §0 dtype, §8.3, §13 train.precision)
original_reference: bf16_plus_fp32_sensitive_ops
exact_proposed_change: per-component BF16 mixed precision on Spark CUDA; FP32 for failed BF16 gates and for sensitive operations; default Vulkan remains available without CUDA
reason_published_algorithm_cannot_be_used: local Intel Arc lacks BF16; Spark Vulkan training previously produced NVIDIA Xid 109, so production Spark execution uses CUDA
shape_and_parameter_delta: none
correctness_tests: independent original f64 references; FP32 rule in section 8.1, BF16 rule and error statistics in docs/references/precision.md
controlled_quality_and_cost_ablation: same-device FP32 and BF16 mixed encoder forward/backward timing at B=4 T=2048, with compilation/autotuning separated from warm time
decision: user, 15 Oct 2026 — BF16 components only when their f64 gate passes; otherwise FP32 for those components
status: USER_SELECTED_COMPONENT_GATED_PRECISION
bf16_gate: rtol=1e-2; atol=1e-2*max(reference_RMS,declared_scale); original unquantized f64 oracle
spark_capabilities: BF16 supported; warp=32; shared_memory_per_block=101376 bytes; SMs=48
fp32_component_fallbacks: oHC controller/readout/writes; wavelet; GDN-2; sparse-global reads; pure-local attention kernel storage only (dense projections remain mixed)
passing_bf16_components: embedding; SwiGLU; Lngram (both surrogate gradients); source-relay kernels; relation dense projections and mention pooling; denoiser forward
observed_xid_counts: every executed gate 21 -> 21 (zero new Xids)
encoder_step_b4_t2048_fp32_seconds: 13.029763
encoder_step_b4_t2048_validated_bf16_mixed_seconds: 23.706729
encoder_timing_result: validated mixed policy is 1.82x slower in one synchronized warm forward+backward comparison; no optimizer/data loading
cuda_acceptance: matmul/reduce/attention/relay/split/GDN/encoder-gradients/packing/root-smoke PASS; root smoke baseline loss 1.6808->0.9110 and denoiser 8.6369->4.6743; all Xid 21->21
```

```yaml
deviation_id: EXP-002
baseline_component: span proposal scoring and proposer objective (spec §1.3, §6.4 H_span, §8.1)
original_reference: existing independent start/end Bernoulli heads and train-positive length-diverse capped retention; spec §6.4 scores unresolved pointers against per-span H_span representations, but does not itself prescribe this new proposer MLP
exact_proposed_change: optional joint scorer concatenating source start/end H_final, mean interior, learned width16, boundary start/end logits, raw length prior, token-edge whitespace/other character flags, approximate sentence crossing and log overlap density; study width128/256/512 and one/two ReLU hidden layers with dropout0.1/AdamW decay; sigmoid is ranking and mention confidence; retain64 without NMS or prior rerank
reason_published_algorithm_cannot_be_used: this is a user-approved improvement to the local independent-boundary approximation, not an assertion that a published span-scoring algorithm is unavailable; exact native216 step2428 recall is 829/3299 and positive-pair coverage 289/1340, with real missing names dominating false negatives
shape_and_parameter_delta: at d_model512 input1561, width16 and one hidden layer128 adds200577 parameters; width128/256/512 with one/two hidden layers adds200577/217089/400641/466433/800769/1063425 respectively; no encoder/pair/denoiser/tokenizer change; fixed 1024-candidate chunks avoid dense token-by-length-by-hidden activations
correctness_tests: exhaustive-only non-gold negatives; all-source positive supervision; independent per-document positive/negative loss normalization; joint-score ranking and sigmoid confidence; canonical Unicode/whitespace offsets and grounding; old-checkpoint loading and scorer checkpoint roundtrip; finite nonzero scorer adjoints
controlled_quality_and_cost_ablation: guarded200-step feasibility pilot; cached frozen H_final size study on20000 continued training exposures with disjoint native1000-minus216 selection784, reporting all-source positives/ReDocRED-only negatives, train/selection gap and cost; native216 only chosen/reference once; then fresh matched2M-token8192-batch scorer/control from copied2428 at span weight1, same evaluator, data/RNG; report F1 CIs, recall64, pair coverage, near misses and measured cost
decision: user via orchestrator, 16 October 2026; finish already-running weight2/weight1 pair with frozen executables, then prioritize this separate scorer arm
status: APPROVED_BY_USER
```

Production decision, 17 October 2026: continue EXP-002 from the warm128 joint step2673
checkpoint in a new named production directory, leaving the stopped historical production
bundles untouched. The scorer is **not proven; no significant difference** from its matched
control: proposed F1 .095593 versus .073059, paired difference95% CI[-.007629,+.055631].
This is not a formal non-inferiority result. Cap96 is a **proven inference gain** for the
joint checkpoint: F1 .119062 versus cap64 .095593, paired delta CI[.012809,.035816],
at2.183x observed extraction time. Training stays cap64/8192-token batches/4096 padded slots;
validation reports proposed64 and96, selecting best by strict native proposed96 F1.
The selected best bundle and calibration use cap96; training/latest remain cap64.
The mention veto loses2 gold triples for joint versus24 for control. Its optional learned
relation-existence replacement and training-only capture route are implemented; the
experiment protocol and results are in `docs/benchmarks/veto_head.md`. Validation attribution
is never fitting data, and ordinary extraction defaults retain the rule until the referee.
EXP-003 bank adaptation and phase3 remain off for this production continuation.
The approved production LR schedule is an explicit `experiment_learning_rate_restart`:
retain Adam moments and source current LR at the boundary, linearly warm up over369277
actual tokens (1% of the remaining36927681) to the original phase2 peak2e-4, then cosine
decay to the existing absolute floor. Actual consumed tokens, not estimated update counts,
index this new schedule; ordinary resumes and old schedule records retain their old policy.
Launch observed2026-10-17 04:07:41UTC in `runs/prod/e2e-20261017`, guarded
`dre-prod-training.service`; first native216 validation and calibrated best committed at2700.
Strict proposed F1: cap64 .077071, cap96 champion .102723; best model SHA256
`1a44ba5f683a6d70e9f952975b1e2553900e8386ba62fc50a94aa93be13d7237`.
Latest remains cap64, best/calibration use96, selected policy fingerprint checked.
See `docs/benchmarks/prod_training.md` and run `first-validation.json` for full counts,
hashes, CPU/CUDA acceptance and measured costs; this first point is not a demonstrated
improvement over the source checkpoint's cap96 F1.119062.
Stopped 17 October 2026 on user direction, leaving durable latest at2758. The learned
veto/selected-predicate studies and EXP-003 were subsequently measured; neither learned
head is adopted, EXP-003 is infeasible, and cap96 was confirmed on selection784.
The user then directed production resumption. `runs/prod/e2e-20261017` remains unchanged.

Production restart, 17 October 2026: immutable read-only copy of stopped2758 source at
`runs/exp/production-relaunch-20261017b/source`; new writer `runs/prod/e2e-20261017b`.
Consumed arithmetic:49,310,083 cumulative minus2673's48,624,977 =685,106 new tokens;
36,927,681 minus685,106 =**36,242,575 remaining**. Preserve the original token LR curve
with `experiment_learning_rate_continue: true`, never another warmup: original origin
48,624,977/warmup369,277/peak2e-4/end85,552,658; source next LR.00019996685521887403.
Only the new append-only boundary is marked `continue_learning_rate`; old schedule
records, source weights, Adam, loader/pending data and RNG are retained. Same EXP-002
configuration, cap64/8192 tokens/4096 slots, bank adaptation off, fixed veto on, learned
heads off, one-minute snapshots and150-update dual-cap validation; cap96 strict proposed
F1 selects best/calibration. Guarded `dre-prod-training.service` owns the sole GPU;
frozen trainer `ced97a5c…b22aae4`, new options and full source hashes in its `launch.json`.
Two targeted token-LR CPU tests passed. Relaunch observed10:30:25UTC; first update2759
retained LR.00019996685521887403. First native216 validation and calibrated cap96 best
completed at2850 after92 updates/743,304 added tokens (50,053,387 cumulative).
Strict proposed F1: cap64 **.116049** (94/117/1315), cap96 champion **.152851**
(130/162/1279), pair coverage.232090/.305970 respectively. Best model SHA256
`c5acdedaef03515ed5594808e0b0d165f04a592589c5e541d7db83e0068a5256`;
all best-manifest checksums and model/calibration policy binding verified. Best remains96,
latest64, one GPU process and zero service restarts observed. Full metrics/hashes in
`runs/prod/e2e-20261017b/first-validation.json`; no paired significance finding inferred.

Learned veto-replacement study (user approved,17 October2026): restore joint2673's training
loader for2,048 checked train exposures, alternating cap64/96. Exhaustive absent-pair
negatives come only from Re-DocRED; explicitly rated NO_RELATION labels from any source
retain full weight. Unknown spans/pairs have zero loss. Compare a linear
baseline and32/64-wide one/two-layer MLPs, fitting only the captured head inputs. Select
capacity by strict proposed F1 on the separate784-record cohort at64, freeze the decision,
then replay learned/rule/no-veto exactly once on reserved native216 at64/96 with paired
canonical-record-bootstrap intervals. Confirm96 against64 separately on selection784.
All artifacts stay under `runs/exp/veto-head/`; no production training is launched.

Completed veto-head study:2,048 unique train records,2,913 inputs,9,541 positive and81,294
negative slots;245 explicit KLUE/WebRED negatives keep full weight and10 ambiguous mapped
Re-DocRED slots keep zero loss. Five CPU-trained capacities selected32x2 (94,337 parameters)
on selection784; head SHA256
`ca7911f2dd107bef4d12b9e2b1d69f6adee5168f62f49792e6d20a3544536249`.
**Do not adopt this head:** native216 learned-minus-rule F1 is+.002301
[-.000196,+.007464] at64 and+.003240[-.001348,+.007661] at96, both inconclusive.
**Confirm inference cap96** independently: selection784 rule96-minus64 is+.02700655
[+.02008980,+.03518517], at2.3735x observed extraction time. Defaults remain unchanged;
the cap96 no-veto result is separately reported, not silently adopted. Five head CPU tests
and one shared capture regression passed; guarded CUDA captures, all five fits, and the
once-only reserved referee completed. GPU ownership was released before CPU fitting.
See `docs/benchmarks/veto_head.md` and Spark `runs/exp/veto-head/{selection,referee,cap-confirmation}.json`.


```yaml
deviation_id: EXP-003
baseline_component: phase2 provided-bank/masked-only training graph and source supervision eligibility
original_reference: spec §8.2 frozen encoder/pair encoder phase2; unknown mentions/pairs never negatives
exact_proposed_change: opt-in recorded bank_aware_adaptation experiment with a deterministic half gold-bank/half exact-matched proposed-bank document mixture, cap64, all ordered pairs as graph context; equal observed-endpoint and masked-pointer relation/evidence episodes, field-specific eligibility, uniform exact mention alternatives and relation-only energy corruption with unknown neighbor posterior context
reason_published_algorithm_cannot_be_used: proposed training/deployment adaptation; user approved the plan direction, not a separately evidenced architectural exception; deployment previously used a different bank and endpoint path than phase2 training
shape_and_parameter_delta: zero new parameters or inference architecture changes; candidate graph becomes E*(E-1),E<=64 for proposed banks; frozen source readouts cached once per logical batch until global eligible-loss denominators are known
correctness_tests: partial unknown/reverse/distractor pairs zero loss; only exhaustive known source-entity pairs are full negatives; missing endpoints no NONE target; evidence/subject/object masks independent; all exact raw mention alternatives accepted; fully eligible targets/pointers equal legacy tensors; disabled option retains original objective/preparation path
controlled_quality_and_cost_ablation: original245-update/2M-token run stopped before evaluation after measured cost; orchestrator-directed amendment before any quality result uses a fresh matched60-update feasibility pair from the same immutable joint warm128 step2673/Adam/loader/RNG/journal, ordered8192-token batches, max_padded_slots4096,cap64,remaining_tokens491520; bank-aware only in treatment, original frozen-feature objective in control; same frozen updated trainer and original evaluator; snapshots every25 updates; treatment journal copied to control before start
learning_rate_policy: preserve source Adam moments and source LR at restart; identical explicit actual-token schedule, linear warmup over20000 tokens to2e-4 then cosine to existing absolute floor over491520 tokens; both restart from2673, not interrupted adaptation; never edit checkpoint JSON
cost_amendment_20261017: no allocation refusals/splits/skips; checkpoint3.2-6.4s/update and preparation5.2-53.1s do not explain129-688s updates; all-ordered graph55.7k-358.5k slots/13.3M-88.8M edges is dominant; gold episodes now planned with exact known bank sizes instead of pessimistic64, reducing needless isolated encoder calls; retain full graph/objective, report measured cost per token and CPU regression results
predeclared_success_gate: strict proposed_entities F1 treatment-minus-control paired canonical-document-bootstrap95% CI lower bound strictly greater than0 on fixed native216 at cap64, 2000 resamples and seed20261016; additionally report direct positive relation-pair coverage and its paired CI, requiring nonnegative point difference for GO; unknown outputs remain unscored
final_attempt_stop_rule_20261017: after sequential masked/observed backward with shared accumulated gradients and CPU combined-gradient equivalence, allow exactly one more fresh60-update pair from2673 with unchanged ordered data and empty source journal; if treatment OOMs again OR measured training wall seconds/token exceed5x matched control, stop and record EXP-003 INFEASIBLE_IN_THIS_FORM / NO_GO; do not adopt exclusions, retry or iterate further; quality evaluation occurs only if feasibility passes
memory_execution_change: masked episode finishes backward and device-buffer synchronization before observed episode is constructed; half relation/evidence and masked pointer factors retained, proposer/energy counted once, one optimizer update after both episodes; detached encoder readouts reused, projected source/pair caches reconstructed per episode
decision: proposed, user approved the plan direction; current assignment requests the matched GPU experiment, 17 October 2026
status: NO_GO_INFEASIBLE_IN_THIS_FORM
observed_final_attempt: serial trainer cf04dd2b0fa0c8f1925f40a26f2df998daf46edfd919f53594c6430e846d3900 completed13 in-memory updates/104806 tokens then OOM on14th attempt at2686, refusing2057306112 bytes during backward; durable latest remains2673; no exclusion adopted, no replay, control or quality evaluation launched
observed_cost: 2957.598 logged training seconds/35.436tok_s and2984.429 guarded-wall seconds/35.118tok_s (0.8290GPU_h); approximately16.1-16.2x seconds/token versus earlier570tok_s contextual control, not a same-start matched ratio; mandatory OOM stop alone establishes infeasibility
quality_verdict: unavailable, not a negative F1 finding; no completed matched pair or paired CI is invented; original cap64 strict-F1/coverage gate remains untested
artifacts: runs/exp/exp003-bank-aware-2673/pilot60-serial/{design.json,result.json,bank/metrics.jsonl,bank-train.log.stderr}; GPU released, observed empty compute-process list; all production paths untouched
```

```yaml
deviation_id: EXP-004
baseline_component: subject/object pointer candidates and end-to-end mention detection (spec §0.1 mode 2, §1.3, §5, §6.2, §6.4 D, §8.1, §13 denoiser.pointer_candidates)
original_reference: "spec v1.3 pointer_candidates: existing_source_span_bank_only; pointers [B,M,E+1] over a proposed span bank from an independent start/end span proposer (EXP-002 joint scorer, 64/96 candidate cap)"
exact_proposed_change: "pointer_candidates: any_source_byte_boundary. Four pointer heads per relation query (subject start, subject end, object start, object end), each over every source token of the document plus NONE ([B,M,T+1]); the end query adds the soft start embedding (factorized start-then-end, never TxT); an in-piece byte head over the raw UTF-8 boundaries of the chosen piece ([B,M,L], L = longest raw piece bytes + 1, byte-fallback empty offset included) gives the exact byte offset. Every query scores the whole document: no window, no key sampling, no shortlist. Query count max(64, ceil(10*T/29)) per document (query_count_rule below), no upper cap; query inputs are sin/cos query-index features through a learned projection plus a common vector. Diffusion fills subject start/end, relation, object start/end and evidence together in the existing 4-8 rounds; encoder, SparseGlobalAttention1/2 and graph mixer structurally unchanged. Outputs are mention-level triples with byte offsets, de-duplicated only on identical byte spans and relation; no text-based merging, no learned coreference; exact alias matcher for scoring; energy and Wikidata rules per output triple on the resolved byte mentions. Removed in the same change: span proposer/shortlist, trainable span scorer, 64/96 candidate cap, the mention-adjusted NO_RELATION rule and the old masked-pointer mode with their options, docs and tests. The provided-entities mode is kept and runs the same four boundary fields fully observed (first mention of each supplied entity), with all-mention pair pooling and supplied IDs in the output"
reason_published_algorithm_cannot_be_used: "user-approved replacement of the local span-bank adaptation, not an assertion that a published algorithm is unavailable; the capped span bank limited recall (EXP-002 record: native216 step2428 mention recall 829/3299) and every pointer outside the bank was unreachable"
shape_and_parameter_delta: "adds four token query heads, four byte query heads, a NONE embedding and the query-feature projection over d=512; removes the span proposer, joint scorer and span-bank pointer projections; total recounted by param_count and recorded in docs/benchmarks/exp004.md; pointer score work O(M*T) per head per round, measured cost in docs/benchmarks/exp004.md"
correctness_tests: "CPU tests named exp004 (PLAN §7): start/end/byte decoding always yields valid raw UTF-8 byte offsets, including multi-byte scripts, byte-fallback pieces and in-piece boundaries; unknown fields and non-exhaustive sources give zero loss, never negatives; query-count rule incl. exact integer ceiling; Hungarian matching loss gradients; mention-level de-duplication only on identical byte spans and relation; source import keeps weights and Adam state with the differential learning rates"
training: "start from the immutable copy of runs/prod/e2e-20261017b/best step5250 (manifest sha256 4e0cd758e3eb47be39a2fc2c9fb9108f5930feb511a23bd6c0d4d0f0093fb293, model sha256 e56c82ee3877598879f24bc1902b09bc4ea4a34d34500498a15c498ebaa5b942) at runs/exp/exp004-20261018/source; reuse encoder, relation head and diffusion weights; encoder unfrozen at lr 1e-5, denoiser and new heads at the existing 2e-4; FP32. The pair encoder (pairs.*) stays frozen in phase 2, as in historical phase-2 training: pair_parameters_for_phase sets PairEncoder.set_require_grad(phase == 1), so its parameters get no gradient and keep their values while gradients still flow through the pair features to H_final and the encoder; it is applied at common startup after model and optimizer load (fresh import and resume) and at both phase-1-to-phase-2 transitions (trial and token budget) before the first phase-2 forward or checkpoint; phase-1 pair training and the trainable energy model are unchanged; startup metrics record frozen_with_input_gradients. Hungarian matching cost = relation NLL + 4 boundary-token NLL + 4 gold-token-conditioned byte NLL, each entity's endpoints taken as the minimum over its exact annotated mentions with start and end from the same mention; the winning mention is the pointer target. Gold = unique positive (subject entity, object entity, label) triples with evidence alternatives collapsed plus explicitly rated NO_RELATION labels from any source; absent Re-DocRED pairs not synthesized. Matched queries: start, end, byte-offset, relation and evidence losses. Unmatched queries: NO_RELATION relation loss only on exhaustive Re-DocRED documents (pointer/evidence zero), zero loss elsewhere; a gold endpoint without a byte-boundary representation disables that document's unmatched negatives and is logged; gold beyond the query count zero loss, never negative. Re-DocRED mention-boundary loss over every raw annotated mention (linked or not): -log of the mean over queries and both roles (2Q terms) of P(start token) P(start byte | token) P(end token | start) P(end byte | token), summed over the mention's valid exact token/byte representations with a stable log-sum-exp; mean over mentions per document, sum over documents divided by the logical document count; no mention-boundary loss or absence targets on other sources. The joint loss runs the refinement rounds with the model's own predictions fed back each round, so no training path uses a separate self-conditioning fraction ramp (the production resume state no longer carries that schedule; resuming the source history is kept). Synthetic train --phase 2 uses the same phase-2 objective and planner: synthetic documents enter through an internal record view (source synthetic, the generator's labels FOUNDED, BORN_IN, WORKS_FOR, LOCATED_IN) that lists every ordered entity pair explicitly, annotated pairs with trigger evidence and all others as explicit NO_RELATION from the generator's gold, so synthetic negatives come only from those ratings and exhaustive-negative handling stays Re-DocRED-only. Documents are assigned deterministically 50% to the provided-entities mode (fixed pointers) and 50% to source-boundary queries"
query_count_rule: "max(64, ceil(10*T/29)) per document; SourceQueryConfig {minimum: 64, density_numerator: 10, density_denominator: 29}; exact integer ceiling, no upper cap. 10/29 = nearest-rank 99.9th percentile of gold triples per token over the full training scan (11,915,691 rows, exact production NFC + SentencePiece lengths, 125 over-length excluded, 0 empty, 11,915,566 eligible; validation/test never read). Coverage 11,914,889/11,915,566 = 99.9943%; 677 exceeding training documents with 79,608 omitted gold triples (zero loss): Re-DocRED 3 documents/19 triples, SREDFM 674/79,589. Counts at T=512/2048/4096: 177/707/1413. Rejected alternative: floor-aware 35/1691 (64 queries up to 3,092 tokens). CPU scan 240.275 s, executable sha256 9ba4214743b12226009c9343460755bd8697f444a6f97361ac76059e5b43fa7b; exceeding identities and joint count histogram in runs/exp/exp004-20261018/query-distribution.json; tools crates/dre-text/src/bin/query_distribution.rs and scripts/query_distribution.ts"
resume_format: "production resume state format 5, strict (unknown fields rejected), with no self-conditioning fraction schedule; normal resume reads only format 5 with packing policy token_candidate_rows_v5. The explicit experiment import converts the legacy format-4 source state (written under token_candidate_rows_v2) only after its manifest is verified, drops the obsolete schedule field, migrates it to the active token_candidate_rows_v5 policy with a new clean output directory, and keeps the immutable original format-4 copy and its history hash. Format-5 states under token_candidate_rows_v2, v3 or v4 (written only by smoke and profiling runs) are rejected on resume"
training_loop: "production options: source_queries {minimum: 64, density_numerator: 10, density_denominator: 29}, encoder_learning_rate 1e-5, mention_boundary_loss_weight 1; no proposer, cap, bank or masked-pointer options. Each physical microbatch runs the encoder once and caches its output; the documents then run in at most two batched, attached 4-8 round refinement chains over the whole microbatch, one for source-query documents and one for provided-entity documents. Hungarian matching stays per document: it uses the last round's scores, detached before slicing, and only the gold token, byte and relation NLL values are transferred to the host for matching. The losses are computed on those same outputs by one joint_query_batch_loss call per mode (training::query_chain::batch_loss): the root passes exact per-document QueryLossDocument descriptors (assigned endpoints, mention alternatives, row and query range) and one independently seeded RNG per document; the core returns the sum of the exact per-document-normalized relation, evidence, four-field pointer and mention terms, and the root divides once by the logical document count. Evidence sampling advances each document's RNG exactly as the per-document computation did, and provided-mode energy uses those same advanced RNGs with its unchanged local graph, slicing the already pooled pair features. Boundary NLL records are deduplicated and shared by the pointer and mention terms and processed in chunks of 65,536; the mention term uses a stable segmented log-sum-exp with the same alias sum, uniform 1/(2Q) mixing and per-document mean over available mentions. Execution padding only: token axis to a multiple of 256, query axis to the next power of two of max(Q, 64), byte classes to the next power of two of max(L, 32), all added slots and classes masked; each document's real query count still follows the query_count_rule on its raw token count. The startup metrics record this execution policy. Memory option max_documents_per_microbatch (ProductionOptions, default none, 0 rejected; phase 2 only): before any network work, a physical microbatch with more documents is split and replanned by the existing exact split of the allocation-recovery planner; the effective limit is the smaller of the configured value and any allocation-recovery record, and the configured limit alone writes no recovery journal entry or out-of-memory event. A resume with a different value is rejected unless an explicit restart records the change. The logical batch (8,192 tokens, all documents, queries, keys, 8 rounds and the per-document losses divided by the logical document count) is unchanged; the six learned-head loss terms (BoundaryPairScorer, FactOutputDecider, DuplicateFactDetector, SameEntityLinker, remask and settled), each a mean over the known rows of one physical mode weighted by its real document count over the logical document count, and the FactOutputDecider soft-F1 over that physical mode follow the smaller physical grouping, so a limit can change those values; the relation, evidence, pointer and mention terms keep their per-document normalization and the energy term stays a per-document sum divided by the logical document count, so those are unaffected"
packing_policy: "token_candidate_rows_v5 (v3 added the batched execution shape and order above, v4 phase-2 regrouping, v5 fixed power-of-two batch and document axes). Phase 2 first builds the same rows and same-shape physical groups as before, then forms two candidate groupings of those rows: the cheapest-merge candidate, which repeatedly merges the two compatible groups whose merge adds the least padded B*T*max(Q,1) area (ties broken by added query positions, then added token positions, then original group indices), and a first-fit candidate over rows sorted by descending Q then T. It keeps the candidate with the fewest groups, then the least total padded B*T*max(Q,1) volume, then the least padded Q, then the least padded T; exact ties keep the cheapest-merge candidate. This stops a dense high-Q row from being left alone in an extra group. Candidates are built over row indices, so the row and document vectors are moved only once. From the first grouping through merges and recovery, real rows are checked against padded B*T and B*Q budgets, where the batch axis B is rounded up to a power of two; the extra batch rows are genuinely empty, so no logical document or query is duplicated or invented. The execution document axis is the global, flattened document axis across all physical rows (the sum of real documents in the layout), rounded up to a power of two as document_capacity; the host documents_per_row vectors are unchanged, and the denoiser's source bank has only the token axis. Rows are never repacked, split or dropped. Row, document and query inventories, logical document identity, per-document RNG and loss scaling are unchanged, and phase-1 planning is untouched. In the encoder's relay attention (queries [D_exec, H, 16, T_physical + 16] over that global document axis), padded execution documents are masked and every real document keeps its own 16 relays and keys. The slot budget is the production option max_padded_slots, chosen from memory measurements (docs/benchmarks/exp004.md): it was lowered from 16,384 to 8,192, targeting a measured CUDA peak at or below about 70 GB (an earlier measurement of 78.793 GB was too close to the 80 GB limit); a fresh-smoke measurement is required before the target counts as met; max_padded_tokens 8,192 and max_documents_per_microbatch 64 are unchanged, and the existing planner keeps every document, query, key and loss, so only the physical grouping changes. Startup metrics record batch_power_of_two and document_power_of_two, and physical metrics record real_rows, real_documents and execution_documents. The policy is bound into resume, so a state written under another packing policy is never silently continued"
budget_and_schedule: "42,793,971 tokens (the original phase-2 token budget); linear warmup over 1% then cosine; 8,192-token batches unless memory forces less (any reduction recorded in docs/benchmarks/exp004.md)"
controlled_quality_and_cost_ablation: "Spark smoke of about 20 guarded updates (finite loss, memory under the 80 GB cap at 8,192-token batches, checkpoint and resume, throughput); production run runs/prod/exp004-20261018 through dre-prod-training.service; validation on the native-216 cohort, champion = proposed-mode strict F1; results in docs/benchmarks/exp004.md and docs/benchmarks/prod_training.md"
decision: user, 18 October 2026
status: APPROVED_BY_USER
```

Observed outcome, 19 October 2026: the final authorized fixed batch/document-axis
twenty-update smoke completed steps5251–5270 with finite losses, memory fit at
8,192-token batches and hash-verified SIGTERM checkpoint/resume at5261. It missed
the unchanged300 tok/s launch rule:128,784 post-startup tokens divided by
513.058832222 seconds = **251.012148923 tok/s**, excluding exactly two updates of
each process. Per the user's conditional decision, stop and report; no further
performance correction or production launch follows this miss. Production was
never started (`MainPID=0`, inactive/dead); its directory and `launch.json` remain
as `stopped: launch rule not met`. First production validation and `best/` are
unavailable. Full measurements and hashes: `docs/benchmarks/exp004.md`.

```yaml
amendment_of: EXP-004
amendment_id: EXP-004-A1
baseline_component: the four fixed output rules of the EXP-004 decoder (spec §6.2.1, §6.2.2, §9)
original_reference: "EXP-004 as approved 18 October 2026: independent start/end argmax per span with end-before-start pairs dropped; a fact is output if its relation is not NO_RELATION and no pointer is NONE; facts merge only on identical byte spans and relation; mentions are never grouped into entities"
exact_proposed_change: "four learned heads replace the four rules and train jointly in the production phase-2 graph. (1) BoundaryPairScorer replaces independent start/end argmax and the dropping of reversed spans: per query and role (subject, object), the top-8 source start tokens x top-8 source end tokens give 64 candidate spans plus NONE (65 options); reversed, cross-document and invalid raw/UTF-8 spans are masked; per-candidate features are the final query hidden state, start- and end-token hidden states, the mean interior hidden state (prefix sums), start/end log-probabilities, a width-bucket embedding and byte-offset head probabilities; two hidden layers of 512 per candidate, then one 4-head width-512 self-attention layer over the 65 candidates of each query and role (batch shape [B*Q*2, 65, 512], candidate masks on keys and outputs), residual plus LayerNorm, then a score projection and softmax over the 65 options; the decoder takes the argmax. (2) FactOutputDecider replaces 'output if relation != NO_RELATION and no pointer is NONE': inputs are the query hidden state, the full native relation probability vector, the chosen BoundaryPairScorer option probability and NONE mass for both spans, byte probabilities, entropies, energy terms, span widths and distance, all detached from the main graph; two hidden layers of 512, one sigmoid output; a fact is output when the probability is at least 0.5. (3) DuplicateFactDetector replaces 'merge only if byte spans and relation are identical': pairwise over each document's output facts, symmetric features [a+b, |a-b|, a*b] of per-fact representations (query hidden state, pooled span hidden states, relation probabilities) plus subject/object span IoU, byte distance and a same-relation flag; two hidden layers of 512, one sigmoid output; flagged pairs form connected components and each component keeps the fact with the highest FactOutputDecider probability (ties to the lower source index). (4) SameEntityLinker replaces 'never group mentions': pairwise over each document's output mentions, symmetric features of the pooled span representations (start, end, interior mean) plus exact match, case-folded match, character 3-gram Jaccard, initials/acronym match, token distance and type probabilities when present; two hidden layers of 512, one sigmoid output; linked mentions form connected components that become entity IDs on each output fact, and every mention keeps its own byte offsets. All four MLPs use GELU, LayerNorm and dropout 0.1; inputs use probabilities or logits, never both; every decision is a learned sigmoid at 0.5 or a softmax argmax, with no hand-set cutoff. NONE stays an explicit answer, so no source span is invented. Hard Wikidata rules, byte grounding, source immutability and the source-only global reads are unchanged. The root model owns the fields boundary_pair_scorer, fact_output_decider, duplicate_fact_detector and same_entity_linker"
reason_published_algorithm_cannot_be_used: "user-approved replacement of local fixed decoding rules by learned decisions, not an assertion that a published algorithm is unavailable"
shape_and_parameter_delta: "four new head modules at hidden width 512 (BoundaryPairScorer adds one 4-head self-attention layer). Counts derived from the module declarations for the source model (H = 512, R = 942 native relations), not yet measured: BoundaryPairScorer 2,386,977; FactOutputDecider 1,506,305 (input width H + 2R + 27); DuplicateFactDetector 4,074,497; SameEntityLinker 2,634,241 (no type-probability inputs); total 10,602,020. The actual num_params is captured in the import event's parameter_inventory and by param_count, and recorded with the experiment results in docs/benchmarks/exp004.md"
configuration: "one required top-level config field learned_output_policy (constructor default; saved configs must carry it and loading checks it exactly), repeated in manifest ablation_switches.learned_output_policy and required on normal native load; its value was learned_output_heads_v1 for these four heads and is learned_output_heads_v2 since EXP-004-A2; no per-head switches or hyperparameter fields, since all heads are built with fixed sizes from the existing denoiser hidden width and native relation count. The model tag stays multilingual_diffusion_relation_extractor_exp004. The explicit step-5250 import inserts the marker before parsing the source config"
training: "joint with the existing EXP-004 objective in the production phase-2 graph; head parameters train at the denoiser learning rate 2e-4; BoundaryPairScorer and mention features may pass gradients to the encoder, FactOutputDecider inputs are detached. BoundaryPairScorer: marginal cross-entropy of the gold-span event, -log of the summed probability of every option that matches a raw gold span (any correct representation suffices), zero loss when none matches or the target is unknown (a gold span outside the candidates is never a NONE target); provided-mode boundaries stay fixed. FactOutputDecider: target 1 when the decoded fact matches a gold triple exactly under the existing alias matcher, 0 when it is known wrong (wrong relation on a rated pair, or any unmatched output on an exhaustive Re-DocRED document), zero loss when unknown; loss = BCE plus a per-batch soft-F1 term, so the operating point is learned. DuplicateFactDetector: target 1 when both outputs match the same gold triple, 0 when they match different known gold triples, zero loss otherwise. SameEntityLinker: Re-DocRED entity clusters are exhaustive (same cluster 1, different 0); on other sources two mentions mapped to the same gold entity are 1, mapped to different known entities 0, otherwise zero loss. Explicit NO_RELATION from any source is a known label; absent pairs are known negatives only on exhaustive Re-DocRED; ambiguous or unknown alias mappings never become negatives. Unknown rows are selected out before the nonlinear loss, so their losses and gradients are exactly zero. Implementation (root production_learned_heads.rs, shared by the production and generic trainers through phase2_objective; no capture or fitting step): each head's loss is a mean over known rows only, the FactOutputDecider soft-F1 is computed over the physical batch, and each head term is weighted by the mode's real document count over the logical document count. Overflow gold triples are unknown for FactOutputDecider (including pairs rated only by omitted triples); DuplicateFactDetector targets exist only when both retained outputs map to gold triple IDs; SameEntityLinker targets come from the actual decoded or provided mentions and the known clusters, independent of relation ratings and query overflow, and sources with partial entity annotation are eligible while truly unknown mentions are skipped. Known pairs are selected before any lexical or geometry feature work, and the neural work is tiled over one flat global list without Q-squared feature tensors. Step metrics record per-head loss components, known and positive counts and a synchronization-free has-gradient flag per field. No calibration is fitted when a new best checkpoint is saved: the bundle carries none, FactOutputDecider probabilities are raw, and the best checkpoint is chosen by strict proposed-mode F1"
batching: "all head work is batched over one flattened physical-batch list per mode (candidates, facts or mention pairs, gathered by flat indices); fixed execution tiles over that list are allowed, per-document or per-pair neural forwards are not, and no [Q, Q, width] tensor or per-document graph is allocated. Top-8 selection, interior pooling, the MLPs, the candidate attention and the losses run over all queries, roles and candidates at once; link-graph and target metadata are built on the host"
boundary_scoring_scope: "explicit later user decision within this amendment (no separate approval record): observed (supplied) boundary roles get no candidates and no BoundaryPairScorer forward; they enter as the fixed supplied source span with option probability 1, NONE mass 0, byte probability 1 and all boundary, token and byte entropies 0 (an observed NONE gets NONE mass 1), and their selected source features keep their original gradients. Only unobserved roles generate the 64 candidates plus NONE. Data layout: the full owner list has one entry per role (N), scored_roles maps the S scored roles to their owners, the 65-option probability and logit rows are compact (S rows), and the chosen spans, confidences and features are full (N rows); when S = 0 the fixed output is used. Cross-entropy uses a per-scored-role known mask: roles with a known target run the scorer on autodiff, and unobserved roles whose target is unknown, still needed so FactOutputDecider, DuplicateFactDetector and SameEntityLinker can decode, run untracked on the same autodiff training device with dropout 0.1 kept. Unknown training rows of those three heads are already removed before their networks. The extraction report gives null boundary_selected_options for observed roles"
correctness_tests: "CPU tests named exp004_* so the existing targeted CPU filters select them (PLAN §7 learned-heads row): candidate order and document masks with valid source decoding; exactly zero losses and gradients for unknown targets; exact symmetry of the pairwise heads under swapping; transitive grouping with the highest-probability representative; finite nonzero soft-F1 gradients; checkpoint, import and native resume with reuse of the source parameters"
run: "after the central build: a 20-update guarded smoke under runs/exp/exp004-heads-20261019 with SIGTERM checkpoint/resume and a fresh CUBECL_ENVIRONMENT per process; tok/s and memory are recorded, there is no speed requirement for launch, and a post-startup rate below 200 tok/s triggers diagnosis only. Then restart from the immutable step-5250 source (runs/exp/exp004-20261018/source) into a new directory runs/prod/exp004-heads-<date> through dre-prod-training.service; the stopped EXP-004 run stays as it is. Results are recorded in docs/benchmarks/exp004.md"
nonfinite_gradient_recovery: "user decision, 19 October 2026, after a production non-finite combined backward. When a step's gradient norm is non-finite for the first time, its gradients are discarded with the model and Adam state unchanged, and the same batch is recomputed once with the same seeds and physical plans; if that result is finite the step is applied and logged together with the capture, and if it is non-finite again the run stops. The count of such recoveries is kept per run in the checkpoint and reported with validation. The same production heads run is relaunched from its strict native step-5254 checkpoint with unchanged options apart from the new explicit recovery option, recorded as a transition (no new experiment start and no learning-rate restart). This is an operational policy, not a fix for the cause of the non-finite values. Implementation: production option retry_nonfinite_gradient_once (default false, omitted when false). Turning it on for an existing native run is a flag-only change: every other recorded option must match exactly, the change is recorded as a nonfinite_gradient_recovery_changes entry and persisted at native startup, and there is no new experiment start and no learning-rate, Adam or loader change. On the first non-finite norm the gradients are discarded, the original weighted losses and raw parameter diagnostics are captured, and the pre-step model and Adam state and the pre-batch loader are published as latest together with a durable pending record nonfinite_gradient_batch {step, batch_hash, failed_attempts, plan_identity} before the retry, which uses the same batch, the same physical plans and the same microbatch seeds; earlier captures are never overwritten. With the option on, the 11 per-component diagnostic reruns are skipped. The pending record survives crashes, so a resume cannot make a third attempt or retry with a different batch or plan; a second non-finite norm on that batch (or a pending record already at 2 failed attempts) exits with status 78, so the automatic service cannot grant a third attempt. The native resume state carries the cumulative counters nonfinite_gradient_retries (first failures that scheduled a retry) and nonfinite_gradient_failures (non-finite attempts), serialized with default 0 and compatible with older format-5 states; the actual counts appear in every production evaluation and diagnostic record and in the step metrics. Backend fixes are deferred to a later recorded checkpoint restart, and every earlier capture is kept. The read-only copy of the step-5254 checkpoint used for the relaunch has sha256 b3bc03781a30f12b82a22b16609b6cea0072233c7361819df98d39ccbcd41abd"
checked_diagnostics_option: "User decision, 19 October 2026, after a checked-side PTX JIT fault following the successful native5300 best save: disable only the checked-side neural evaluation for this run. Production option checked_diagnostics defaults true and is omitted when true, preserving legacy options. The checked records remain loaded, so validation identity33fa… and native216 are unchanged. False gates only the two checked-side evaluation branches; strict proposed-F1 champion, architecture, data and losses remain unchanged. ResumeState.disable_checked_diagnostics accepts only true→false on an ordinary resume, with every other option equal, updates recorded options/startup checkpoint and emits checked_diagnostics_disabled with cohort/identity/state information; no resume-state field or schedule reset is added. Both targeted CPU tests passed1/1 in cpu-checked-diagnostics.json: exp004_checked_diagnostics_default_preserves_legacy_options_and_fixed_cohort_identity_cpu and exp004_resume_may_disable_checked_diagnostics_only_by_flag_only_change_cpu. The5300 continuation applied the flag at15:38:33UTC; actual native5350 and5400 subsequently recorded the same-pass Fact diagnostics (strict proposed F1 .0041987404/.0355920602, fraction Fact probability>.5 .130707705/.420978030). No all-drop collapse was observed through5400;5450 never completed. These diagnostics never select a champion. The original first5300 best model cc08… remains read-only, and all captures are retained. The PTX kernel/load cause remains unidentified; later isolated capture is separate from production (docs/references/precision.md)."
eval_interval_change: "User decision, 19 October 2026, applied at20:02:19UTC: direct strict production continuation from immutable native5438, trainer e517a2962c5769d69872c63792836781e2491eca71a5e1d470a208ae978c1730, options SHA256 c7a3b68443ba5886c0d39e255cc6b6de1b185debba19dada1aca4fdeb443c5e0. The sole option change is eval_interval50→150; checked_diagnostics stays false, global default200 and native216/champion/model/Adam/loader/LR/budgets stay unchanged. ResumeState.extend_evaluation_interval accepts only that isolated delta; its targeted CPU test exp004_resume_extends_evaluation_interval_only_from_50_to_150_without_other_changes_cpu passed1/1 (cpu-eval-interval.json), preserving every other state field. An evaluation_interval_changed event records the transition and startup checkpoint. Global optimizer-step modulus selects5550,5700 and every150 thereafter. The earlier post5450 plan and separate twenty-update qualification were explicitly superseded: production itself serves as smoke after the long sanitizer replay; there was no separate twenty-update proof for this binary and the earlier training fault's root cause is not proven. Guarded three-binary build passed447.615s with CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true, activating host index/shape guards in the deployed release (training-fix-5438-build.json). Dense Boundary/S1/S2 masks preserve every logical query, key and loss. Safety: illegal-address, launch-failure, context-poison and native DevicePoisoned errors are classified before allocation refusal and stop with78, without supervisor/service replay; unrequested opaque panic101 or abnormal signal also stops78. Operator-requested SIGTERM/SIGINT forwarding is unchanged, as are ordinary errors1, allocation recovery70 with actual physical-plan progress, and the once-only same-batch non-finite-gradient retry. Before each physical microbatch's network work, atomic current-batch.json records PID, logical batch hash, completed-step index, placement and T/Q; fatal host-only cuda-failure-PID-N.json preserves identity and leaves latest untouched, with no GPU checkpoint attempt. The hook is installed before device initialization. Existing service policy Restart=on-failure/RestartSec30/RestartPreventExitStatus78 already enforces the stop, so scripts/prod_service.py is intentionally unchanged. Central cpu-cuda-poison-stop.json passed9 selected cases: four new Rust parents (cuda_fault_classifier_separates_execution_errors_from_allocation_refusals_cpu, cuda_fault_hook_preserves_latest_and_batch_identity_without_recovery_changes_cpu, cuda_illegal_address_and_context_poison_are_fatal_without_changing_oom_errors, supervisor_never_replays_cuda_poison_or_abnormal_children_cpu), two new ProductionServiceTest cases (test_fatal_cuda_exit_78_prevents_restart_without_changing_oom_or_transient_policy, test_start_preserves_fatal_exit_rule_latest_and_cuda_failure_identity), and three affected non-finite/probability/retry regressions. Nested subprocess helpers are not extra selected cases. This is a stop policy, not proof that the CUDA producer is fixed. Launch evidence: training-fix-eval150-launch.json; next validation5550 remains a separate observation."
decision: user, 19 October 2026
status: APPROVED_BY_USER
```

```yaml
amendment_of: EXP-004
amendment_id: EXP-004-A2
baseline_component: refinement policy of the EXP-004 denoiser (spec §6.5, §6.2.2; ablation A8)
original_reference: "fixed four-round inference default; hand-set Adaptive policy with regret remasking (regret_drop 0.15, change_epsilon, visibility_min/max, stable_steps) and hand-set early stopping (stable_steps, change_epsilon, stop_margin, margin_change_epsilon)"
exact_proposed_change: "a fifth learned head, RemaskDecider, is the refinement policy. Per slot, per masked field (relation, the four boundary fields, evidence), per round, it reads: the field summary (top probability, top-2 margin, entropy, NONE mass where present); the change since the previous round (L1 distance, whether the argmax changed); a round-index embedding, so it can learn when remasking helps rather than following a fixed schedule; the query hidden state; and the same summaries of the slot's other fields. MLP of two hidden layers of 512 with GELU, LayerNorm and dropout 0.1, then two sigmoid outputs: remask per field (visibility of that field goes to 0; otherwise the normal visibility gain applies) and settled per slot (inputs additionally include fact-level aggregates of the per-field values only: product of top probabilities, entropies, NONE masses and changes; FactOutputDecider does not run inside the rounds; a settled slot keeps its state for the remaining rounds). Observed source fields are never remasked. Training, extraction and validation default to 8 rounds (maximum 8); training never stops early and runs all 8 rounds on every slot with the decider's own remask decisions, batched across all slots; extraction and validation end when every slot is settled or after round 8. The four EXP-004-A1 heads train on the final state only; at validation they can read the cached states of all 8 rounds, batched across rounds, with no extra encoder or denoiser passes, and a settled slot's frozen state fills its later readouts. The hand-set Adaptive policy, its regret-remasking constants, its early-stop constants, the four-round default, TrainConfig.adaptive_refinement and the root refinement_policy() are removed"
reason_published_algorithm_cannot_be_used: "user-approved replacement of hand-set refinement constants by a learned decision, not an assertion that a published algorithm is unavailable. Context only: 'Diffusion Language Models as Open Quantum Systems' (arXiv 2610.21672v1, §4.2, https://arxiv.org/html/2610.21672v1#S4.SS2) reports, for text generation, that its quantum-inspired remasking enabled from the middle of generation reached Qwen3-32B judge preference over no remasking of 62.0% (SEDD-medium), 62.4% (RADD-medium) and 61.8% (iLLaDA-8B), while starting earlier lowered perplexity but reduced judge preference and diversity and increased repetition. That is LLM-judged text quality, not relation-extraction evidence, so no fixed delay is imported; the round-index input lets RemaskDecider learn its own timing, and the measured remask-rate curve is compared with this finding in docs/benchmarks/exp004.md"
shape_and_parameter_delta: "one new head, RemaskDecider (crates/dre-relations/src/remask.rs, root model field remask_decider, RemaskDecider::new(hidden, 8, device), no config type): an 8 x 512 round-index embedding, input width H + 602, the shared two-layer 512 MLP and a 512 -> 7 output (six per-field remask logits and one settled logit). Count derived from the declarations, not yet measured: 512*H + 581,127 = 843,271 at H = 512 (five-head total 11,445,291 with the EXP-004-A1 counts). The actual count is recorded by param_count with the experiment results in docs/benchmarks/exp004.md"
configuration: "learned_output_policy becomes learned_output_heads_v2 (constructor default, checked exactly; native pre-heads and learned_output_heads_v1 configs are rejected before model initialization); no per-head switches; the explicit step-5250 migration promotes the old 4 rounds to 8 and strips adaptive_refinement"
training: "joint with EXP-004 and EXP-004-A1 at the denoiser learning rate. Remask target, on matched queries only, per round and field: 1 when the field's current decision is wrong against gold, 0 when right (boundary token and conditional byte choices must identify the same coherent gold span in exact UTF-8 coordinates of the owning document; evidence must match one complete annotated start/end pair); supplied fields are not remask-supervised but count as known correct for settled. Settled target: 1 only when every field is known correct at that round and stays known correct through round 8 under the model's own rollout; any known wrong field makes it 0 (wrong outweighs unknown); otherwise an unknown field makes it unknown. Targets come from the final Hungarian assignment. For unmatched queries on exhaustive Re-DocRED documents only the relation field is known (correct value NO_RELATION, subject to the existing guard for unrepresentable gold), never NONE mention targets; every other unmatched or partially annotated case has zero loss. Root loss (src/train/production_remask_targets.rs): remask BCE and settled BCE, each the mean over known examples times real mode documents over logical documents, with unit coefficients; RemaskDecider::loss is a flat seven-output known-weight BCE with zero loss and no head gradients when every target is unknown. Step metrics: remask_loss and settled_loss (from the existing scalar loss readback); per-round action and eligible counts and rates for the six fields, settled counts and rates, and real-slot counts (from a detached 8 x 14 count tensor appended to that readback); per-head known and positive label counts (host metadata from the single gathered argmax target readback); and per-head gradient presence (checked on the retained gradient handles, without a device readback)"
evaluation: "validation records, in the same pass and without extra encoder or refinement forwards, strict proposed-mode F1 after each round 1-8 (reading the decoded state after every round), the remask rate per round and field, the mean round at which slots settle, and extraction tokens per second; the remask-rate curve is reported next to the paper's finding in docs/benchmarks/exp004.md"
correctness_tests: "CPU tests named exp004_* in remask::tests and diffusion_scheduler::tests (PLAN §7 learned refinement policy row; docs/references/refinement.md): feature summaries against f64 with the observed layout; round embedding changes the output and gets gradients; all-unknown loss gives no head gradients; padded NaN rows and masked evidence do not affect known gradients; remasking resets only chosen unobserved fields and keeps padding frozen; settled slots keep their whole state, hidden state and masked outputs; training executes all 8 real rounds despite settled slots; round readouts are immutable and the hard maximum is 8"
run: "folded into the same central build, 20-update guarded smoke and launch as EXP-004-A1; an increment of the same experiment, not a new trial"
decision: user, 19 October 2026
status: APPROVED_BY_USER
```

```yaml
amendment_of: EXP-004
amendment_id: EXP-004-A3
status: DEPLOYED_20261020_SUPERSEDED_BY_A4_20261021
user_direction: "Keep LED-style proposal and retained-answer refinement; change remasking from wrong-now classification to expected improvement after remasking now. Eight denoiser calls total."
design_contract: "docs/references/refinement.md — Retained answers and outcome-trained remasking"
paper_scope: "Structured adaptation of LED (arXiv:2610.23122v1), not its exact sampler: retained answers remain replaceable, acceptance is learned, and there is no nested lookahead loop. QIR (arXiv:2610.21672v1) motivates action timing but supplies neither extraction results nor an eight-round onset."
separate_decisions: "Acceptance/replacement protects retained annotation values; remasking changes what the next proposal sees without deleting the retained answer. Keep both mechanisms."
remasking_objective: "Predict next-proposal correctness for keep and remask separately; choose the better predicted outcome. Train only the action taken, with seeded randomized alternatives during training and known annotations only. No remasking action after call eight."
unchanged: "Immutable source bytes, encoder, source query coverage, four learned output heads, hard ontology constraints and partial-label semantics. No logic-guidance expansion."
execution: "Every real slot receives eight actual proposal evaluations in training and extraction. No settled-slot freezing or stale graph context; no claim of equal runtime to early-exit inference."
migration: "learned_output_heads_v3; prod_train --import-v2 SOURCE_BUNDLE NEW_OUTPUT_DIRECTORY verifies and imports into a fresh directory outside the source. Compatible weights/Adam, loader and token/LR schedule are retained; only the replacement decider and retained-context markers start fresh. No service restart or implicit rewarm."
changed_from_A2: "Remove settled logits/loss/labels, slot freezing, early exit and synthetic frozen-tail readouts; replace wrong-now remask BCE with taken-action next-proposal outcomes. All four output heads remain. Retained labels cannot be silently changed by terminal or hard-rule decisions."
decision: "User approved implementation on 20 October 2026 after clarifying that LED-style retention stays and only the remasking objective changes."
verification: "217 focused CPU tests passed; one GPU case ignored; actual v2 import CLI preserved step77,450000 tokens,loader,LR schedule and compatible Adam. Standalone CPU refinement executed8 calls/7 outcomes with the dense graph oracle. Full local Vulkan extraction blocked by missing plane/subgroup support. No CUDA throughput or quality result; existing Spark run untouched."
implementation: "Common retained state and eight-live-call rollout; acceptance/replacement and outcome modules/losses; reproducible independent exploration; shared protected readout; strict checkpoint/import/config/calibration and diagnostic callers. See design contract for tensor layouts and limits."
```


```yaml
amendment_of: EXP-004
amendment_id: EXP-004-A4
status: DEPLOYED_20261021
user_direction: "Adopt a faithful Codpula adaptation (joint distribution over the query's annotation fields, trained jointly) for the extra supervision it gives; no gating experiment, only a CUDA safety trial before deployment. Highest-ROI design, not the smallest."
design_contract: "docs/references/joint_circuit.md"
model: "Hidden-state chain (K=32) over relation and four span endpoints; leaves reweight the existing relation/pointer distributions with bounded content terms; query-gated transitions; exact conditionals by matrix products. Parameters K(R+9H+4K+10) = 182,016."
use: "Inside all eight calls: joint greedy proposals for A3 acceptance, conditional-marginal soft-state feedback given supplied endpoints and the other fields' visible retained values, six dependency features (decider 118 inputs). Terminal boundary candidates and non-retained relation choice from the circuit."
training: "Per call, coupling loss = joint minus factorized log-likelihood over consistent gold combinations of fully known queries; unknown or partial queries contribute exactly zero."
migration: "learned_output_heads_v4; prod_train --import-v3 keeps every tensor, Adam state, loader and LR schedule; decider first layer widened by six zero input rows."
verification: "CPU suites pass (affected tests 49 + 53; earlier full runs 176 + 113 before fixes). Spark CUDA: all dre-relations GPU tests and root CUDA tests pass; remaining failures need production bundles, diagnosis variables or BURN_DEVICE=ndarray by design. Safety trial from A3 step 6073: 20 finite updates, validation F1 0.1010, CUDA pool peak 73.9 GB; seconds per update median ~68 s vs A3 ~30 s, inflated by first-time kernel compilation (unmeasured at steady state)."
deployment: "runs/prod/exp004-a4-20261021 from v4 import of A3 step 6073, started 21 October 09:05:40 UTC; A3 run stopped at 6073 and remains resumable. A3 reference: native F1 0.0773 at 5850, 0.0839 at 6000."
```

```yaml
amendment_of: EXP-004
amendment_id: EXP-004-A5
status: IMPLEMENTATION_20261023_CPU
user_direction: "Combined A5: exactly five added encoder blocks (two LocalGlobalRelaySparse,two Gdn2,one SwiGlu),H2 with one mention attention layer and scorer width1024,and ten refinement rounds. Span rounds1–3 form a linked predicted bank; relation rounds4–10 use the provided-entities computational path."
design_contract: "docs/references/a5_mentions_first.md"
evidence: "A4h native validation,216 rows: step8250 proposed P/R/F1=0.716/0.114/0.1971,provided F1=0.4647,output-inventory span_recall=0.482. Step7650 FN1261=747 missing_span+301 wrong_boundary_or_no_answer+213 wrong_relation,pair coverage0.463. The entity inventory precedes Fact filtering but excludes retained-NO_RELATION/zero-mass rows and NONE roles; all-query coverage remains unmeasured."
model: "Spread five new blocks: L W N D F | H W N D F | D H | H W N D F | D H F_2048 (20 blocks; new at positions 11,12,18,19,20; old blocks 11-15 remapped to 13-17). New Gdn2 at existing size (4 heads,k32/v64; existing kernels); one SwiGlu d_ff2048 needs per-block config. Declared body25,685,047→35,929,510 params(+39.88%). Existing blocks unchanged. Mention head: H2 with one attention layer, scorer width1024. Ten rounds: spans1-3, relations4-10."
import: "Explicit prod_train --import-v4 SOURCE NEW_OUTPUT preserves the source bundle and writes NEW_OUTPUT/latest plus mentions_first_import.json. New oHC write_scale=0,mixer projection columns8..16=0,mix_bias=0; preserve nonzero mix_scale so new blocks can learn. Original blocks,16-relay sidecar,readouts,IDs/Adam/loader/token counters stay unchanged. Denoiser and decider embeddings8→10 copy row7 twice with zero new moments and preserved IDs/counters. W/rho come from checksummed saved training shards using the bundled tokenizer; config records the inventory and normal resume never rescans. Failed imports remove their output. Native A4 remains strict eight-round rollback."
historical_v6_implemented_chain: "Historical only: cached encoder/H2; three span calls; retained-first linked bank; seven relation calls; declared50:50→25:75 curriculum. This is not v8 behavior. Corrected v8 uses learned per-document formation/commitment and explicit deterministic1:1 gold/predicted episodes, with shared learned-alias pooling in provided training/inference."
policies: "A5 model multilingual_diffusion_relation_extractor_exp004_a5; learned_output_heads_v5; posterior policy9; length_scaled_mentions_first_exp004_a5_20261023. A4 keeps its model,learned_output_heads_v4 and original policy8 hash. No stale calibration reuse."
prechecks: "Final-A4 all-query endpoint coverage, simulated proposer recall/precision versus relation F1, and faithful Fact-threshold replay; no training. Threshold tuning cannot repair the missing-span/no-pair buckets."
training: "Import final A4 explicitly,analogous to --import-v3. Measure representative memory/s-update first, then train the single combined configuration 20M source tokens, validating on native1000 at1M/5M/10M/20M; stop at10M if coverage and proposed F1 are not moving. No ablation pilots, capacity search or A4 control run (user decision). Time 2.3-3.8 days is an assumption."
selection: "Native1000 validation is development/selection only. Native216 is historical context. Native test is opened only for the final selected checkpoint."
later: "Looping, wider GDN-2 and further encoder growth are possible later experiments, not part of A5."
provenance: "Per the user the encoder was distilled; teacher, objective and token count are not recorded in the repository. Completed records establish supervised warm-start/consolidation and encoder imports/unfreezing."
execution: "A4 continues to112.2M source tokens; GPU work for A5 waits for its endpoint. Implementation and CPU tests proceed now."
```

EXP-004-A3 above remains in source; A4 adds the circuit to its rollout without changing retention, outcome-trained remasking or the eight-call budget.
EXP-004-A2 above is historical after A3: its wrong-now supervision, settled head and early-exit behavior are no longer in current source. Existing A2 production checkpoints/runs remain unchanged until an explicit import and deployment.

EXP-002 and EXP-003 above are historical records. After EXP-004 the span proposer, the joint scorer, the 64/96
candidate cap, bank-aware adaptation and the old masked-pointer mode no longer exist in the code; their numbers
describe runs made before the change.

## 4. Reference gates (spec §0.2 and §15.1: read the source before coding the component)

Each gate produces a short note in `docs/references/<component>.md` with arXiv version, repository URL and
**commit SHA**, the exact equations used, and any discrepancy found, and adds its entry to the implementation
manifest (M5). If the reference is unavailable or contradicts the spec, that component stops and the
discrepancy is reported (spec §0.2); no substitute is invented.

| Gate | Read | Must decide from the source, not from this plan |
|---|---|---|
| G1 | Burn 0.22 sources | Custom-op pattern of §1 executed end to end on Vulkan with `fusion` on (M0); `unfold`/blocked-gather availability for the blocked attention oracle. |
| G2 | SentencePiece docs + Rust binding [1,2,15,16] | Which Rust binding exposes offsets and byte-fallback pieces; whether `spm_train` with the §1.1 flags is available locally; the zero-width intermediate-byte-piece offset convention. |
| G3 | oHC §3.6, §5, quaternion appendix [3,20] | Quaternion-pair parameterization of `Q`, how gates produce the quaternions, initialization of `Q≈I`, `γ_l` and the four-stream offsets/scales. |
| G4 | WNet §4.1–4.2, Eqs. (6–7) [5,17] | Exact undecimated decomposition (which filters per level, dilation schedule, how the 5 bands are formed), therefore what "reconstruction" the §11.6 test checks; **whether the wavelet filters are fixed constants or trainable parameters** (if the reference does not settle it, record the discrepancy and ask the user); gate initialization; boundary handling when a level's filter support exceeds the document length (`PadMode::Reflect` panics if padding ≥ length). |
| G5 | Lngram §2.2–2.5, App. A, official repo [6,7,18] | Counterfactual surrogate gradient definition; context-aware readout; how positions before the first full n-gram and across document boundaries are handled (prefix padding). |
| G6 | GDN-2 §3.1 Eqs. (8–12), official repo [8,19] | Exact gate parameterizations (decay, erase, write), q/k normalization and short convolutions, and the official chunked algorithm; whether value columns of the state evolve independently (as the §3.4 compact form suggests), which decides if the scan may split the value axis across workgroups. |
| G7 | Longformer [22], ETC [23], HF Longformer attention [24]; BigBird [25] for comparison only | Masked local/global attention semantics and separate local/global projections as the reference for spec §3.1.2; how [24] handles positions for global tokens, to fix our relay convention (no rotary phase on relays unless the reference says otherwise); whether relay positions use the stage's oHC controller parameters (spec §2.1.1 asks to record it). |

## 5. Repository layout (spec §11 module boundaries)

Single crate, `src/` module tree mirrors spec §11 so reviews can match code to spec sections:

```text
src/text/{normalization_offsets, tokenizer_sentencepiece, multilingual_embedding, document_windows}.rs
src/encoder/{ohc_streams, local_attention, wavelet_dyn, lngram_single_table, gdn2_bidirectional, swiglu, backbone_15}.rs
src/kernels/{windowed_attention, gdn2_scan}/{ops, cube, autodiff, reference_f64}.rs   # §1 pattern + CPU oracle
src/entities/mention_pool.rs
src/relations/{candidate_pairs, source_annotation_mask_overlay, source_boundary_pointer_heads, soft_state,
               global_cross_attention, graph_mixer, diffusion_scheduler, energy_guidance,
               factor_constraints, evidence_head}.rs
src/train/{losses, multilingual_sampling, loop, checkpoint_bundle}.rs
src/eval/metrics_language_slices.rs
src/bin/{gpu_probe, extract, train, param_count, bench}.rs
tests/   # §7 acceptance tests
references/manifest.json   # per-component reference versions and oracle hashes (M5)
vendor/cubecl-wgpu/        # cubecl-wgpu 0.11.0 + storage buffer-byte counter (§8.2), via [patch.crates-io]
```

Configuration: one `#[derive(Config)]` tree mirroring spec §13 YAML; checkpoint contents are defined in M5.

## 6. Milestones

Order follows spec §11 and §15.1. Each milestone ends with all its listed tests running and passing on the Vulkan
device; an ignored or skipped required test counts as not passed. Test names refer to §7; comparison and
measurement rules are §8.1–8.2.

### M0 — Platform and custom-op spike (gate G1)
- Done: `gpu_probe` runs forward + backward on the Arc GPU; dtype support recorded.
- Toy CubeCL op with the attention signature shape (two float inputs, one `Int` input, tuple output; e.g. a
  per-row scaled add plus a per-row reduction) built with the full §1 pattern: `#[backend_extension(Cube,
  Autodiff, Fusion)]`, `#[fusion(meta = …)]` per method, `impl … for CubeBackend`, handwritten `Autodiff<B, C>`
  with a backward method, `Tensor` wrapper. Run it between ordinary tensor ops so fusion is active.
- Accept: `custom_op_spike` — forward and gradients match the `f64` oracle under §8.1; the oracle's own
  gradients pass the finite-difference check; the shader/autotune cache is reused between runs; the allocation
  log records the op's buffers. Memory instruments (§8.2): the storage counter rises by exactly `buffer.size()`
  for a known allocation and returns to its baseline after dealloc; allocate → drop a nonempty storage →
  recreate a storage leaves no stale bytes; `reset_peak()` works; the counter's and the fdinfo sampler's deltas
  for a large known allocation are reconciled, with the difference explained by Vulkan size rounding and the
  documented exclusions (equality is not expected).

### M0b — Kernel feasibility gate (before M3)
Measures the two custom kernels at the spec's training shape. It does **not** measure the 15-stage model; the
model-cost gate is M8.
- Windowed local-attention kernel spike (§2.2, forward + backward) at `B∈{1,4}`, `T∈{512,1024,2048,4096}`, tile
  sizes within the §2.2 budget, compared with the blocked tensor-op version and the dense masked oracle at
  `T=1024`.
- GDN-2 scan kernel (forward + backward, Eqs. (8–12) as confirmed by G6, which completes before this item),
  checked against a CPU `f64` reference. Measured variants, all at `T=2048`, `B∈{1,4}`:
  - geometry: one workgroup per (batch, head, direction) — 4 workgroups per direction at `B=1`, 16 at `B=4`;
    both directions in one launch vs two launches; if G6 confirms independent value columns, value-axis splits
    into 2, 4, 8 workgroups per head;
  - checkpoint interval `C∈{16,32,64}`: checkpoints cost `(T/C + 1)·8 heads·8 KiB` per document per stage
    (`C=32`: 4.06 MiB), against 128 MiB per document per stage (512 MiB at `B=4`) for saving every state;
  - replay: each `C`-step segment is recomputed from its checkpoint into global scratch (`C·8 KiB` per workgroup,
    256 KiB at `C=32`, which cannot sit in the 48 KiB shared memory); the reverse sweep keeps the state and its
    adjoint (8 KiB each) in shared memory.
- Record per variant: forward and backward time, required bytes (retained inputs, saved outputs, checkpoints,
  scratch), logical live-bytes peak, driver-resident sampled peak and storage buffer-byte peak, all per §8.2.
- Accept: `docs/benchmarks/m0b.md` holds only measured numbers (no whole-model extrapolation), including the
  saving of the windowed kernel over the blocked tensor-op version; `attention_kernel` and `gdn2` (the spike's
  subset: one direction, forward and backward vs the `f64` reference, reset and padding) pass at the spike's
  shapes. The user decides whether the kernels are fast enough to proceed. A slow serial GDN-2 scan is
  evidence about that implementation only, not about GDN-2 or the locked shape; the chunked parallel form
  (after G6) is the next option before any deviation is proposed. No expansion past M2 until the decision is
  recorded.

### M1 — Source and annotation semantics (spec §0.1, §6.1, §9; tests §11.1)
- Immutable source snapshot type (owned bytes + sha256), half-open byte spans, annotation overlay with
  observed/masked fields, output JSON (§9) built only from byte offsets.
- NFC with an alignment map that is a monotone list of segment pairs (raw byte range ↔ normalized byte range).
  Segments split before each character with canonical combining class 0 and `NFC_Quick_Check=Yes`; each segment
  is normalized on its own. Segment boundaries are the positions that exist in both coordinate systems:
  normalized→raw is exact there; a raw offset inside a segment maps outward (span start to segment start, span
  end to segment end) and the span is flagged as widened. Supplied entity spans keep their raw endpoints verbatim;
  outputs slice those raw endpoints. Logical-order offsets for RTL text.
- Accept: `source_overlay` (the `Alice founded Acme.` example with masked subject, predicate, object and evidence
  and exact substring reconstruction; and the provided-entity variant whose observed subject/object pointers are
  bitwise unchanged), `nfc_alignment` (piecewise normalization equals whole-text NFC on random valid UTF-8 incl.
  combining marks, ZWJ, emoji, Hangul jamo, Arabic/Hebrew; raw→normalized→raw is the identity at segment
  boundaries; composed/decomposed fixtures such as `e\u{301}`/`é` map to the same normalized segment; every
  output span slices the original bytes from its retained raw endpoints).

### M2 — Tokenizer (spec §1; gate G2; tests §11.2)
- Load SentencePiece `.model`, assert unigram + byte fallback + identity normalization + no whitespace collapse
  + no dummy prefix from the model proto; encode with token→raw-byte offsets through the M1 map.
- Training script with the exact §1.1 `spm_train` flags; vocab checksum stored in the config.
- Accept: `tokenizer_contract` — `decode(encode(NFC(text))) == NFC(text)` on the regression-language list of
  §1.1; zero unintended `<unk>`; per-script bytes/token and byte-fallback share reported.

### M3 — Embedding, oHC wrapper, SwiGLU and the schedule builder (spec §1.2, §2, §2.1, §3.5; gate G3)
- Factorized embedding `[V,256]→[256,512]` and the four-stream initialization (projected features with trainable
  per-stream scale/offset, near-identical but perturbed, per G3).
- Quaternion-pair `SO(4)` construction and the oHC read/write wrapper (§2.1).
- SwiGLU stage: `nn::SwiGlu(512→1024)` + `nn::Linear(1024→512)`.
- `Backbone15` builder from the schedule `[L,W,N,D,F]×3`. It returns an error naming any operator kind that is
  not implemented yet; it never builds with placeholders. The full-backbone contract is tested in M8, not here.
- Accept: `ohc`, `embedding_contract`, `swiglu`, `schedule_builder` (error on missing operator kinds).

### M4 — Local attention and wavelet (spec §3.1, §3.2; gate G4; tests §11.6)
- Local attention: the §2.2 kernel through the §1 pattern, plus RoPE, `W_O` and the `doc_lo/doc_hi` limits.
- Wavelet: per G4, including filter trainability; sigmoid gates `[B,T,5,8]` broadcast over 64 channels; value
  branch and output projection per §3.2.
- Accept: `attention_kernel`, `wavelet`, `local_copy` (synthetic local-copy task learns on the GPU); kernel source
  review (§8.2): key loops limited to the window tiles, every buffer allocated through the allocation log.

### M4b — Hybrid local + global-relay attention, stages 6 and 11 (spec v1.3 §2.1.1, §3.1.2, §3.1.3; gate G7)
- `dre-attention`: dense masked `f64` reference over `T+16` positions per document; the §2.2 kernel extended with
  the 16 relay keys of the query's document in the same online softmax, forward and backward (§2.3); relay
  queries through Burn `attention` with a document mask over all valid source tokens of the document + its
  relays; separate source and relay Q/K/V/O; stage 1 keeps the relay-free path.
- `dre-ohc`: relay stream initialization `[16,4,512]` (`learned_per_slot_four_stream`) broadcast to `[N_doc,16,4,512]`;
  oHC read/write of the relay bank at stages 6 and 11 with the G7 controller choice.
- `dre-encoder`: schedule `[L,W,N,D,F,H,W,N,D,F,H,W,N,D,F]` (operator kind `local_global_relay_sparse`), relay bank
  threaded through the backbone, passed through unchanged at every non-`H` stage, never read out into
  `H_early`/`H_final`; synchronous source/relay update per stage.
- Accept: `relay_attention_reference`, `relay_mask_geometry`, `relay_single_softmax`, `relay_projection_contract`,
  `relay_source_validity`, `relay_no_dense_allocation` (§7); kernel source review (§8.2) extended to the relay tile.

### M5 — One-stream baseline and training infrastructure (spec §11 step 3, §8.1, §8.3)
The spec's one-stream baseline: factorized embedding → one residual stream of local-attention and SwiGLU layers
(count is a config value; the budget-matched A0 variant is fixed after the M8 parameter count) → mention pooling
(§5) with gold entity spans → directed pair features → single-pass relation head.
- Training loop: AdamW (lr `2e-4`, weight decay `0.05`), linear warmup + cosine, clipping 1.0, dropout config,
  `NO_RELATION` weighting that keeps hard negatives; temperature-balanced language/script sampling; bucketing by
  token length and candidate count; packing only with `doc_lo/doc_hi` limits and recurrent-state resets.
- Checkpoint bundle (§8.3): Burnpack weights, config, the exact tokenizer `.model` file and its checksum,
  normalization/alignment code version, ontology file and version, label order, relation-slot corruption
  schedule, seeds, ablation switches. Implementation manifest `references/manifest.json`: per component, spec
  section, reference note, arXiv version, repository URL + commit SHA, oracle source path + sha256.
- Accept: `mention_pool`, `sampling_bucketing`, `packing_equivalence`, `optimizer_config`, `checkpoint_roundtrip`,
  `manifest_contract`; trained one-stream baseline reaches a recorded synthetic-task F1 (D2 data later).

### M6 — Lngram (spec §3.3; gate G5; tests §11.5)
- Bit extraction, 4-bit route symbols, exact addresses `g^{(n)}` for n∈{2,3} as `Int` tensors, lookups into
  `[64·16², 8]` and `[64·16³, 8]` tables, prefix handling per G5, context-aware readout, optional 3-tap
  bidirectional smoothing.
- Gradient path exactly as defined by G5; plain STE only as a labeled comparison.
- Accept: `lngram`.

### M7 — Bidirectional GDN-2 (spec §3.4; gate G6; tests §11.7)
1. CPU `f64` scalar reference of Eqs. (8–12) per token, per head.
2. Tensor-op reference in Burn (step loop) for short sequences — slow, used only as a test oracle.
3. CubeCL forward and backward scan through the §1 pattern, with the geometry and checkpoint interval chosen in
   M0b; FP32 state and decay accumulation; padded positions leave the state unchanged; state resets per document.
4. Reverse direction = same op on the reversed valid prefix, outputs realigned; concatenate to `[B,T,512]`.
5. A chunked parallel form only after G6 confirms the official chunked algorithm and it matches step 3 under §8.1.
- Accept: `gdn2`; kernel source review (§8.2): no buffer with two full-length token axes, every buffer allocated
  through the allocation log.

### M8 — Full encoder, phase-1 baseline, model-cost gate (spec §2, §8.2 phase 1; tests §11.3–4)
- `Backbone15` with all six operator kinds (v1.3 adds `local_global_relay_sparse` at stages 6 and 11) and the relay
  sidecar; early bank tap after stage 5, final after stage 15; the M5 head and training loop on top.
- Parameter-count binary replaces the §12.1 planning envelope with an actual count; v1.3: rerun it with the two
  relay stages (relay Q/K/V/O, relay initialization, any relay-side oHC parameters) and record the total in
  `docs/benchmarks/m8.md` with the code version; `backbone_contract`'s §12.1 subtotal becomes `55,275,520`.
- v1.3 cost: integrated forward + backward time and memory of the encoder with the relay stages vs the v1.1
  encoder at the same shapes (exploratory; A15 is the controlled comparison).
- Model-cost gate (exploratory under D6): integrated forward + backward time, logical live-bytes peak,
  driver-resident sampled peak and storage buffer-byte peak (§8.2) at `B∈{1,4}`, `T∈{512,1024,2048}`, with a
  per-stage breakdown and the GDN-2 checkpoint setting recorded, in `docs/benchmarks/m8.md`. The user decides
  whether the training shape is acceptable; a change is a spec deviation (EXP format).
- Accept: `backbone_contract` (v1.3 schedule and relay sidecar), `config_contract` (v1.3 `backbone.local_attention`
  and `backbone.global_relay_attention` keys), `module_shapes`, `stream_diversity`, `ohc_gradient_norms`,
  `relay_two_hop`, `relay_persistence`, `relay_ohc`, `no_text_head` (encoder part), loss decreases on synthetic data.

### M9 — Banks, `SparseGlobalAttention1/2`, soft annotation diffusion in provided-entity mode (spec §4, §4.1, §5, §6, §8.1)
- Early/final K/V banks projected once, by `SparseGlobalAttention1` (stage 5) and `SparseGlobalAttention2`
  (stage 15); two independent cross-attention reads over all valid positions; graph
  interaction among slots sharing an entity, as attention over an explicit neighbor list (dense masked version
  only as a small-`M` oracle); the configured neighbor cap (16) is enabled only after a coverage measurement
  shows how many entity-sharing edges it drops; max degree is logged.
- Candidates: all ordered pairs of distinct provided entities; candidate-pair recall reported. Slots are processed
  in chunks of a configured size: per step, `S1` for every chunk, then one graph update over all slots, then
  `S2` and the heads for every chunk.
- Soft field embeddings (§6.3), step embedding, update rule (§6.5) with `η=0.5`, 8 refinement rounds (EXP-004-A2;
  earlier `K_diff=4`), progressive visibility; relation head `[B,M,R]` and evidence heads `[B,M,T]×2` with their loss.
- Training touches only annotation fields. The original corruption and self-conditioning path (§8.1) was removed with
  EXP-004 (`training_loss`, corruption and `SelfConditioningSchedule` are deleted): the joint phase-2 objective,
  used by production and by synthetic `train --phase 2`, feeds predictions back in every round (M10).
- v1.2 work items (`docs/spec_v1_2_changes.md`), done 14 Oct 2026, all in `dre-relations` unless stated:
  1. `GlobalRead` (`read_early`/`read_final`) and the bank projections of `SourceBanks` are replaced by two
     standalone modules `SparseGlobalAttention1` (stage-5 bank) and `SparseGlobalAttention2` (stage-15 bank),
     each owning its `W_Q,W_K,W_V,W_O`, a once-per-batch `project_bank`, and `source_bank_stage()` 5 / 15
     (`src/sparse_global_attention.rs`); the phase-1 baseline head reads through its own `SparseGlobalAttention2`
     instance; root `src/model.rs` asserts at compile time that the bank stages equal the encoder's
     `EARLY_BANK_STAGE`/`FINAL_BANK_STAGE`; `src/bin/param_count.rs` rows renamed. Bundles saved before the change
     no longer load (new record paths of the denoiser and the baseline head).
  2. `AnnotationDenoiser::run`/`step` return empty `[B,0,·]` outputs for `M=0` without calling either layer
     (`run` reports 0 steps); `SlotPlan::tensors` accepts `M=0`.
  3. Tests: `sparse_global_reference`, `distant_needle`, `sparse_global_isolation`, `sparse_global_budget` (own
     test binary), the `[B,8,M,T]` shape and `M=0` checks in `denoiser_contract`, a
     zero-candidate row in `large_m`, and the separate `byte_fallback_offsets` test.
- v1.3: the relays never enter the banks, keys, pointer or evidence candidates. The dedicated
  `sparse_global_source_only` acceptance test is not implemented.
- Accept: `denoiser_contract`, `global_read_addressability`, `sparse_global_reference`, `distant_needle`,
  `sparse_global_isolation`, `sparse_global_budget`, `diffusion_state`,
  `source_immutability`, `joint_training_step_preserves_features_and_observed_boundaries`,
  `joint_chain_scores_every_refinement`, `large_m`, `byte_fallback_offsets`, `no_text_head` (full model), denoiser cost
  with supplied candidate lists of `M∈{8,32,64,256}` added to `docs/benchmarks/m8.md`.

### M10 — Source-boundary pointers and the end-to-end mode (EXP-004; spec §0.1 mode 2, §1.3, §5, §6.2.1, §8.1)
Replaces the span proposer, its trainable scorer (EXP-002), the 64/96 candidate cap and the old masked-pointer
mode, with their options, docs and tests, in the same change. The provided-entities mode is unchanged.
- `dre-relations`: `SourcePointerContext::new(plan, h_final, docs, none_embedding)` over `SourcePointerDocument`s
  (row, document, first token, source text, token byte offsets); `PointerHead` with four token heads (subject
  start/end, object start/end; `PointerLogits.token [B,M,T+1]`, index `T` = `NONE`) and four in-piece byte heads
  (`PointerLogits.byte [B,M,L]`, `L` = longest raw piece in bytes + 1, invalid UTF-8 boundaries masked). The end
  query adds the soft start embedding; byte logits combine the query and the chosen token feature with sinusoidal
  offset features. `PointerState` holds the four token fields, visibility/observed flags and observed offsets.
- Queries: `denoiser.source_queries` (`SourceQueryConfig { minimum: 64, density_numerator: 10, density_denominator: 29 }`,
  `validate()`), `count = max(minimum, ceil(T·n/d))` with exact integer ceiling and no cap (177/707/1413 queries at
  `T` = 512/2048/4096); `SlotPlan::queries(layout, counts)`; `source_pairs` = learned common vector + learned
  projection of sin/cos query-index features. Measurement in EXP-004 `query_count_rule`.
- Training (`PointerTargets`, `PointerHead::loss_fields`): Hungarian matching on relation + token + gold-token-conditioned
  byte NLL, mention-coherent minimum over exact alternatives, winning mention as target; unknown fields weight 0;
  unmatched queries `NO_RELATION` (relation only) on exhaustive Re-DocRED documents; Re-DocRED mention-boundary
  loss over every raw annotated mention (mean over queries and roles of the exact four-head boundary probability)
  (spec §6.2.1, §8.1).
- Decoding: start/end token + byte to raw byte offsets through the context helper; `eval_modes` and `extract` run
  the proposed mode on these heads; validation keeps the native-216 cohort, champion = proposed-mode strict F1.
- Learned output heads (EXP-004-A1, user approved 19 October 2026; spec §6.2.2): `BoundaryPairScorer` chooses each
  span among 64 top-8 × top-8 candidates plus `NONE`, `FactOutputDecider` decides which facts are output,
  `DuplicateFactDetector` links duplicate facts (one representative per linked group), and `SameEntityLinker`
  groups output mentions into entities. They train jointly in phase 2 and are used by default by `extract` and
  `eval_modes`. Modules: `dre-relations` `boundary_pair.rs` (with the final query hidden state carried on the
  pointer step output), `fact_output.rs`, `duplicate_fact.rs` and `same_entity.rs`; the joint objective and targets
  in the root production loop; the four root model fields with their config, import, checkpoint and parameter
  inventory; extraction, guidance and evaluation callers.
- Retained-answer refinement (EXP-004-A3, user approved 20 October 2026; spec §6.2.3): `RefinementDecider`
  (`refinement_decider`) accepts/replaces four structured fields and estimates keep/remask next-proposal
  correctness for six fields. Training/extraction/validation execute eight live calls, with no settled head or
  early exit. A separate reproducible stream explores training actions; unknown targets have no loss.
  Per-round reporting includes real actions, acceptance/replacement/retention and strict F1.
- Accept: the `exp004` CPU tests of §7, including the learned-heads row.

### M11 — Long documents (spec §13 `max_tokens`, `document_chunking`; decision D5)
- Window planner over token offsets, per-window encoding, owner assembly of `H_early`/`H_final`, document-level
  source-boundary queries, entities and denoising as in D5.
- Accept: `long_documents`.

### M12 — Inference CLI and output contract (spec §9)
- `extract` binary: raw UTF-8 and optional entity mentions in, §9 JSON out; mode flag from M10; every span
  verified to slice the original bytes before output; loads a checkpoint bundle.
- v1.2 work item (spec §4.1.2), done 14 Oct 2026: a source without any token returns
  `ExtractError::EmptySource` from root `src/extract.rs` before tokens, entities or the `DocumentLayout::packed`
  panic in `dre-core` are reached (test `empty_source_is_invalid_input` in `tests/source_immutability.rs`).
- v1.2 work item: the config's precision label states the accepted working baseline
  (`fp32 (EXP-001, accepted working baseline)`, root `src/config.rs`).
- Accept: `output_grounding`, `cli_end_to_end` (mixed-script inputs incl. a >4096-token document, both modes, and
  the empty-source error); `source_text_unchanged` computed, not asserted; `manifest_contract` covers every
  implemented component.

### M13 — Energy guidance and exact constraints (spec §7, §8.1; tests §11.10)
- Level 1 type masks and local exclusions first, then learned energy trained with the ranking loss
  (`softplus(m + E(R_gold) − E(R_neg))` on corrupted plausible graphs; rerank variant before per-step gradients),
  then exact solving on small components with an explicit fallback status in the output.
- Accept: `energy_rank_loss`, `constraints`.

### M14 — Evaluation, calibration and ablations (spec §10)
- Metrics by language/script on the true class prior, calibration (ECE/Brier), candidate-pair recall, contradiction
  rate; gold-span and predicted-span results reported separately.
- Synthetic suites usable without D2 data: local copy, distant needle, multi-sentence evidence, code-switching.
- Ablation switches A0–A18 as config flags; each run records wall-clock, driver-resident sampled peak (reported as
  the spec's peak device memory) with the storage buffer-byte peak alongside (§8.2), parameters, tokens/s. A9
  runs after M13, A13 after M10, A0 uses the M5 baseline. v1.3 adds A15 (`[local,local,local]` vs
  `[local,hybrid,hybrid]` at equal train tokens, seeds and controlled compute), A16 (8 vs 16 relays), A17 (one vs
  two hybrid stages), A18 (four-stream oHC vs eight-stream xHC); these and A4 also record distant-evidence recall
  and calibration, and run only after `relay_two_hop` and `relay_persistence` pass (spec §10).
  Comparison runs start only after D6 (success gates and the calibrated-output criterion) is recorded.
- Accept: `relay_budget_ablation` (§7).

### M15 — BF16 conformance path on the DGX Spark GB10 (decision D1, EXP-001)
- CUDA is selected by `--features cuda`; Vulkan remains the default build. The Spark aarch64 target uses
  lld to resolve backward references in bundled LLVM static archives.
- `dre_core::Precision` and `EncoderConfig::with_precision` make casts explicit. BF16 storage/matmuls keep
  FP32 norm/softmax/LSE accumulation, GDN-2 gates/state/checkpoints/adjoints, losses and optimizer masters.
- The BF16 comparison is against the original unquantized f64 reference. The tolerance, component decisions,
  error statistics and B=4 T=2048 synchronized encoder forward/backward timings are in
  [`docs/references/precision.md`](docs/references/precision.md).
- `scripts/cuda_gates.sh` serializes Spark tests, checks Xid counts around every group and applies a 600-second
  deadline with SIGKILL escalation. Existing shared inference services are never stopped.
- Accept: `bf16_tolerance` (§7).

## 7. Acceptance tests

Every test uses at least one non-default size (e.g. `V=4099`, `T=777`, `R=17`, `M=5`, `E=11`) besides the spec
values, so shape contracts cannot pass by accident.

| Test | Checks (spec) | Milestone |
|---|---|---|
| `custom_op_spike` | §1 custom-op pattern on Vulkan with fusion and autodiff | M0 |
| `source_overlay` | four-field `Alice founded Acme.` masking; provided pointers unchanged (§0.1, §15.1.1) | M1 |
| `nfc_alignment` | segment-pair map, widening flag, raw-endpoint slicing (§1.1) | M1 |
| `tokenizer_contract` | unigram / byte fallback / identity / whitespace / dummy prefix; round trip; no `<unk>` (§1.1, §15.2) | M2 |
| `embedding_contract` | `[V,256]`, `256→512`; four streams pairwise different, differences below the init perturbation, offsets/scales receive gradients (§1.2) | M3 |
| `ohc` | `QᵀQ≈I`, `det Q≈1` at init and for random gates (§2.1, §15.2) | M3 |
| `swiglu` | `W_g,W_v: 512×1024`, `W_o: 1024×512`, 1,572,864 weights per stage (§3.5) | M3 |
| `schedule_builder` | refuses missing operator kinds | M3 |
| `attention_kernel` | forward and `dQ,dK,dV` vs `f64` oracle (§8.1) at `T∈{1, 100, 256, 257, 777, 2048, 4096, 4097}`; query/key tile edges, document edges in packed rows, padded rows (gradients exactly 0); allocation log: no buffer with two full-length token axes (`[Bq,Bk]` tiles allowed), every buffer grows at most 2× from `T=2048` to `T=4096`; fusion observer around the kernel call only, at `T=777, B=2` (no other axis of size 777): no tensor with two 777-sized axes (§8.2) | M0b, M4 |
| `wavelet` | five `[B,T,512]` bands; G4 reconstruction identity; boundaries incl. `T` < filter support; finite gradients vs `f64` oracle; sigmoid gate activation and G4 initialization; measured receptive field vs §3.2 estimate (§3.2, §11.6, §15.2) | M4 |
| `local_copy` | synthetic local copy learned (§0.2 table) | M4 |
| `relay_attention_reference` | stages 6/11 hybrid attention (kernel + relay-query attention) vs the dense masked `f64` reference over `T+16` positions per document, forward and gradients to `Q_H,K_H,V_H,Q_G,K_G,V_G` (§8.1), at `T∈{1, 100, 257, 777}` with padding and packed rows (correction §6 preamble; spec §3.1.3) | M4b |
| `relay_mask_geometry` | from the reference weights: `source_i` has nonzero weight only on its ±128 window and the 16 relays of its document; `relay_a` only on its document's nonpadding source positions and relays; stage 1 has no relay inputs (spec §3.1.3 test 2) | M4b |
| `relay_single_softmax` | per source query, window and relay weights sum to 1 together (one normalization); differs from the average of two separate softmaxes on a fixture where they disagree (§3.1.3 test 3) | M4b |
| `relay_projection_contract` | per hybrid stage, source and relay Q/K/V/O are distinct parameters; stage 6 and stage 11 share none (§3.1.3 test 4) | M4b, M8 |
| `relay_source_validity` | perturbing padding or another packed document changes neither this document's source outputs nor its relay states; relays carry no offset or span id (§3.1.3 test 9) | M4b |
| `relay_no_dense_allocation` | allocation log + fusion observer at `T=777`: no tensor with two 777-sized axes in the hybrid stage, no per-query `TopK(T)`; buffers grow at most 2× from `T=2048` to `T=4096` (§3.1.3 test 8, §8.2) | M4b |
| `mention_pool` | multi-mention attention pooling; directed pairs differ under swap (§1.3, §5) | M5 |
| `sampling_bucketing` | empirical language/script frequencies match the temperature target; buckets by length and candidate count (§8.3) | M5 |
| `packing_equivalence` | packed rows give the same outputs as separate documents (§8.3) | M5, M8 |
| `optimizer_config` | AdamW/warmup/cosine/clip/decay values from config (§8.3) | M5 |
| `checkpoint_roundtrip` | save bundle, load in a fresh process: identical tokenizer ids and parameters, outputs on fixtures match under §8.1 (autotune may pick other kernels across processes); every §8.3 artifact present and loadable | M5, M9 |
| `manifest_contract` | every implemented component has a manifest entry; recorded oracle hashes match the files (§15.3) | M5, M12 |
| `lngram` | address round trip, no aliasing in the declared space, prefix positions and document boundaries per G5; table gradient nonzero only on indexed rows and summed for repeated indices (vs `f64` oracle); with AdamW at weight decay 0 and fresh state only indexed rows change after one step (with the default decay and momentum, other rows legitimately change); discretizer gradient equal under §8.1 to an independent `f64` implementation of the G5 surrogate (no finite differences through the discrete addressing); finite-difference checks only for the table/readout/projection paths with addresses held fixed; nonzero discretizer gradients on the G5 toy task; route entropy / key utilization / code entropy per script emitted (§3.3, §11.5) | M6 |
| `gdn2` | kernel vs `f64` reference forward and backward (§8.1); gate shapes `α,b: [B,T,4,32]`, `w: [B,T,4,64]` per direction; channel decay and separate erase/write present (§15.2); reset and padding; forward/reverse alignment; `T` up to 4096; BF16 tolerance in M15 (D1) (§3.4, §11.7) | M0b, M7 |
| `backbone_contract` | 15 stages, schedule `[L,W,N,D,F,H,W,N,D,F,H,W,N,D,F]` (stage names `local`, `local_global_relay_sparse` at indices 0, 5, 10), 3 Lngram, 3 SwiGLU, 4 streams, relay sidecar `[N_doc,16,4,512]`, `d=512`, banks at stages 5 and 15 with `T` source positions only (§2, §2.1.1, §3.1.3 test 1, §15.2) | M8 |
| `config_contract` | every §0 baseline dimension and §13 YAML value in the default config, including `backbone.local_attention` (`pure_local_stages [1]`, `hybrid_local_global_stages [6,11]`, radius 128) and `backbone.global_relay_attention` (16 slots, 8×64 heads, stages [6,11]) | M8 |
| `relay_two_hop` | intermediate non-attention stages set to identity: a source change at `j` outside `i`'s window changes the relay state after stage 6 and `i`'s output after stage 11, and does not change `i` after stage 6 (§3.1.3 test 5) | M8 |
| `relay_persistence` | on a constructed task, gradients from a stage-11 loss reach the stage-6 relay state and the relay initialization (nonzero, finite); relay bank bitwise unchanged across stages 7–10 (§3.1.3 test 6) | M8 |
| `relay_ohc` | source and relay write-backs at stages 6 and 11 use the oHC update; `QᵀQ≈I`, `det Q≈1` for the mixing term on relay positions; finite gradients (§3.1.3 test 7) | M8 |
| `module_shapes` | every parameter shape follows its formula under a non-default config | M8 |
| `stream_diversity`, `ohc_gradient_norms` | streams stay pairwise distinct after training steps (metric reported per stage); gradient norms 1-stream vs 4-stream reported (§0.2 table, §11.4) | M8 |
| `no_text_head` | `V=4099`, a size no other axis of the test config has. (1) typed model outputs are only relation `[B,M,R]`, boundary pointers `[B,M,T+1]` and in-piece bytes `[B,M,L]`, evidence `[B,M,T]` with distinct axis types; (2) a fusion observer (§8.2) around forward + backward of the model (oracles excluded) sees `V`-sized axes only on the `[V,256]` table, its gradient and optimizer tensors, and no matmul with any `V`-sized operand (catches a tied-embedding output); custom ops are opaque to the observer, so their allocation logs must contain no `V`-sized buffer and their source review no vocabulary input; (3) no module other than the token table has a `V`-sized parameter (§6.6, §15.2) | M8, M9 |
| `denoiser_contract` | two standalone modules `SparseGlobalAttention1/2` with independent parameters and bank stages 5 / 15, `Q [B,8,M,64]`, `K,V [B,8,T,64]`, weights `[B,8,M,T]`, output `[B,M,512]`; banks bitwise identical across steps; zeroing either layer's `W_O` changes the logits; `M=0` gives empty outputs without calling either layer (§4.1.3 tests 1 and 4, §6.4, §15.2) | M9 |
| `global_read_addressability` | for every valid position `t` of a `T=777` document, a query built to match key `t` puts its largest weight on `t`; padded positions get zero weight (§11.8) | M9 |
| `sparse_global_reference` | each layer vs an `f64` scaled-dot-product reference incl. padding and packed documents; gradients to `W_Q`, `H_early`, `H_final` under §8.1 (FP32; BF16 in M15) (§4.1.3 test 2) | M9 |
| `distant_needle` | trigger placed early, in the middle and at the end of a `T=2048` source (and of a 1900-token source whose padding holds stronger decoys), far outside radius 128; with designed `W_Q,W_K,W_V,W_O`, each layer's matching slot query puts >0.999 of every head's weight on the trigger, its argmax pointer is the trigger index, and a position-coding value channel read back returns that index (§4.1.3 test 3) | M9 |
| `sparse_global_isolation` | perturbing `H_early` only changes the S1 read and perturbing `H_final` only the S2 read before later computation (§4.1.3 test 4) | M9 |
| `sparse_global_budget` | own test binary: over one episode, exactly `2·K_diff` read calls per chunk with query `[B,heads,C,Dh]`, keys/values over all `T`, mask/scores `[B,heads,C,T]`, query lengths summing to `M` per layer and step, total score work `2·K_diff·B·heads·M·T`; `M=0` calls no read; no tensor with two `T`-sized axes in the inference episode or a self-conditioned training step's forward + backward (fusion observer, `T=777`) (§4.1.3 test 6) | M9 |
| `sparse_global_source_only` (not implemented) | bank key/value length equals the source token count; encoder relays appear in no bank, key, pointer or evidence candidate (§4.1.3 test 7, correction §6 test 10) | M9 |
| `diffusion_state` | `Z` nonnegative and normalized; observed fields bitwise frozen; `ρ` nondecreasing and reaching 1 per schedule; a masked field can change its top label after `ρ>0`; exactly `K_diff` steps, never more than `max_refinement_steps`; batch equivalence with variable `M`; no gold labels reachable at inference (§6.5, §11.9) | M9 |
| `source_immutability` | source sha256 and `input_ids` unchanged after every step (§6.6, §15.2) | M1, M9 |
| `joint_training_step_preserves_features_and_observed_boundaries` | one joint training step leaves `H_early`/`H_final`, the final key bank and evidence values unchanged, and observed provided boundaries stay observed through every round (§15.2; token IDs are checked by `source_immutability`) | M9 |
| `joint_chain_scores_every_refinement` | the chain loss is the mean over rounds of the document-normalized relation and evidence NLL; a final-round-only evidence loss reaches round zero only without detaching between steps, and trains the final step embedding in both cases (§8.1) | M9 |
| `large_m` | all-pairs enumeration with `n∈{9,15}` provided entities (`M=n(n−1)∈{72,210}`): every ordered pair present exactly once. Chunk sizes `{1,7,64}` match the unchunked output under §8.1, including cross-chunk graph neighbors; a zero-candidate row gives exactly zero logits. The `n=33` and supplied-list `M∈{65,200,1000}` cases are not covered by this test (§4.1.3 test 5) | M9 |
| `byte_fallback_offsets` | byte-piece mention positions survive packing; chunk sizes `{1,7}` match unchunked predictions; every document token span maps to UTF-8 character boundaries (§4.1.3 test 5) | M9 |
| `exp004_*` decoding | CPU only (`crates/dre-relations/tests/span_pointer.rs`): start/end token + in-piece byte decode to raw UTF-8 byte offsets that slice the immutable source on character boundaries, incl. multi-byte scripts, byte-fallback pieces (empty offset 0) and in-piece boundaries; `NONE` = token `T`, byte 0; spans are decoded through the 65-option `BoundaryPairScorer` path, where reversed and invalid spans are masked candidates and `NONE` is explicit (no clamping, no fallback span; the independent start/end argmax decoder and its `InvalidOrder` status are removed); no byte-width cap; the end head matches a full-source factorized reference with gradients; all four heads score every source token plus `NONE` with no window: at `T=513` a token 512 positions away (outside ±128) gets finite scores, perturbing it changes all four heads and gradients reach it from all four (`exp004_unicode_inpiece_decode_and_none_cpu`, `exp004_variable_piece_width_has_no_byte_cap_cpu`, `exp004_full_source_end_factorization_reference_and_gradient_cpu`, `exp004_partial_progress_and_context_detach_cpu`, `exp004_full_document_heads_score_distant_tokens_cpu`, `exp004_actual_tokenizer_reaches_every_raw_boundary_cpu` (with the real SentencePiece fixture tokenizer every raw UTF-8 character boundary of NFC-normalized inputs, including whitespace and control characters, is reachable as an endpoint and maps back to the same raw offset)) (§6.2.1, §6.2.2) | M10 |
| `exp004_*` supervision | CPU only: unknown fields, non-exhaustive sources and gold relations beyond the query count have zero loss and are never negatives; unmatched queries get `NO_RELATION` only on exhaustive Re-DocRED documents; Hungarian matching is global and handles overflow; matching-loss gradients reach token and byte heads (`exp004_sparse_boundary_loss_unknowns_and_adjoints_cpu`, `exp004_hungarian_is_global_and_handles_overflow`, `exp004_unknown_query_has_zero_relation_and_evidence_gradient`) (§6.2.1, §8.1) | M10 |
| `exp004_*` batched loss | CPU only: one `joint_query_batch_loss` call per mode equals the sum of independent per-document losses (relation, evidence, four-field pointer, mention) with sparse gradients, continues each document's RNG exactly, deduplicates shared boundary records and prepares RNGs once, its segmented mention log-sum-exp is stable with gradients matching an `f64` reference, and zero-weight rows are selected out before the softmax so empty, unknown or fully masked rows give finite values and zero gradients (`exp004_batch_loss_matches_document_means_rng_and_sparse_gradients`, `exp004_batch_loss_deduplicates_boundaries_and_prepares_rng_once`, `exp004_batch_mention_segments_keep_stable_logsumexp_and_f64_gradients`, `exp004_batch_zero_source_row_and_unknown_later_document_have_finite_zero_mass`; plus the two packed parity tests) (§6.2.1, §8.1) | M10 |
| `exp004_*` query count | CPU only: `max(64, ceil(10·T/29))` with exact integer ceiling and no cap (177/707/1413 at `T` = 512/2048/4096), query plans independent of entities; the measurement counts unique positive triples with evidence duplicates collapsed and explicit negatives separately (`exp004_query_formula_and_entity_independent_plan_cpu`, `exp004_rational_percentile_rule_scales_without_a_fixed_maximum`, `exp004_evidence_duplicates_and_partial_source_explicit_negative_counts`) (§6.2.1) | M10 |
| `exp004_*` outputs and import | CPU unless noted: every output fact's selected subject/object spans must belong to the entity groups it references; strict scoring uses the selected spans only, entity groups count only for coverage, and evaluation ignores wrong groups (including one oversized wrong group), keeps the unknown-alias rules and records exact and rated per-round counts (`extract::exp004_tests::exp004_fact_grounding_requires_selected_mentions_in_referenced_groups`, `eval::modes::tests::exp004_selected_fact_spans_ignore_bad_groups_and_preserve_unknown_alias_semantics`); the posterior-policy fingerprint (version 6) binds the learned remask and output rules and the query rule, not generic controls, calibration rows reject the obsolete adjustment fields, and temperatures change only the diagnostic relation confidence, never the raw distribution or the winning label (`eval::calibration::tests::exp004_policy_fingerprint_binds_learned_remask_output_rules_and_queries_not_generic_controls`, `eval::calibration::tests::exp004_calibration_rows_reject_obsolete_adjustment_fields`, `eval::calibration::tests::exp004_temperature_changes_confidence_not_raw_distribution_or_winner`); the extract CLI has only the energy control and no hard-rule override (binary test `exp004_cli_has_only_energy_control_and_no_hard_rule_override`); GPU, Spark only: relation temperatures are diagnostic while fact confidence stays raw, and the mandatory hard projection keeps positive facts with energy on or off (`exp004_relation_temperatures_are_diagnostic_and_fact_confidence_remains_raw_gpu`, `exp004_mandatory_hard_projection_keeps_positive_facts_with_energy_on_or_off_gpu`); the old exact byte-interval de-duplication test and the old guidance test for byte-identity rules and self-pair drops are removed; the step-5250 source import keeps weights and Adam state and applies encoder 1e-5 / denoiser 2e-4 learning rates (EXP-004) | M10, M12 |
| `exp004_*` phase-2 pair freeze | CPU only: in phase 2 the pair-encoder parameters get no gradient and keep their values, while the encoder inputs through the pair features and the heads still receive gradients; phase-1 pair training followed by a phase-2 resume keeps the pairs fixed and replays the update exactly; with a primed AdamW (weight decay on) the frozen pair weights and every Adam moment and step count stay unchanged, and loading a snapshot uses the target's gradient flags and freezes the pairs again (`production_pair_freeze_tests.rs`: `exp004_phase2_pair_parameters_freeze_but_encoder_inputs_and_heads_receive_gradients_cpu`, `exp004_phase1_pair_training_then_phase2_resume_keeps_pairs_fixed_and_replays_update_cpu`; `production_import.rs::exp004_frozen_pair_adam_stays_unchanged_and_snapshot_uses_target_grad_flags`; the production replay test also checks the pairs stay fixed) (EXP-004) | M10 |
| `exp004_*` learned output heads | CPU (EXP-004-A1, spec §6.2.2): `BoundaryPairScorer` candidate order, reversed/cross-document/invalid-span masks and valid UTF-8 source decoding, provided spans kept fixed; candidate-attention cross-entropy reaches the encoder and the final query hidden state, with empty rows; a gold span outside the top-8 candidates or an unknown target gives exactly zero loss and gradient rather than a `NONE` target, and the marginal gold-span cross-entropy and its gradients match an `f64` reference; padding the last query-role tile (3 real roles to 4) leaves outputs, losses and input and weight gradients unchanged, with zero gradient on dummy rows; the selected-span feature is the mean over tokens whose raw cover overlaps the chosen interval (a preceding whitespace piece excluded, empty byte pieces inside included), with exact means and source gradients; exactly zero losses and gradients for unknown targets in all four heads, unknown rows removed before any neural work and an all-unknown head kept out of optimizer updates; binary cross-entropy at extreme (±1000) and zero logits matches an `f64` reference in value and gradient for both labels; `FactOutputDecider` inputs all detached; exact symmetry of `DuplicateFactDetector` and `SameEntityLinker` features and outputs under swapping the pair; `SameEntityLinker` host features are Unicode-aware, its pair list stays inside documents and its interior mean excludes the endpoint tokens; unknown duplicate matches never become negatives; transitive, order-independent grouping of linked facts and mentions (mentions keep their byte spans), with the highest `FactOutputDecider` probability kept as the representative and ties to the lower source index; finite nonzero soft-F1 gradients against an `f64` reference; padding the last binary-head tile leaves values and input and parameter gradients unchanged; scored roles whose boundary target is unknown (per-role mask `forward(candidates, score_gradients: &[bool])`) run without recorded score gradients on the same autodiff device with the same dropout, training flags and RNG, giving identical logits, choices, features and RNG continuation and no score-head gradients, and the mixed known mask matches a dense known-only loss and its gradients; observed roles never reach the candidates or network (checked with a deliberately broken network), while the pooled selected spans keep their gradients to `DuplicateFactDetector` and the encoder (`src/train/production_learned_heads_tests.rs::exp004_root_zero_boundary_targets_keep_duplicate_encoder_span_gradients_without_score_gradients_cpu`, which now covers both unobserved roles with zero cross-entropy and observed roles that bypass scoring); observed roles bypass scoring entirely: no 65-option rows (S = 0), the exact raw provided spans, and fixed `FactOutputDecider` span and byte confidence 1, `NONE` mass 0 and all boundary, token and byte entropies 0 (`src/train/production_learned_heads_tests.rs::exp004_root_observed_roles_bypass_scoring_and_feed_fixed_fact_confidences_cpu`); with truly unobserved fields and independent annotations, the source fixture keeps the exact raw gold choices (deterministic unit-test endpoint logits with an equal-score tie resolved by the CPU first-index argmax) and gives finite nonzero gradients to the scorer MLP, attention and score projection and to the encoder (`src/train/production_learned_heads_tests.rs::exp004_root_source_fixture_keeps_unobserved_gold_choices_and_real_head_gradients_cpu`; the logit controls exist only in this fixture); a provided slot with one unobserved role predicts an off-alias source span (bytes 6–13, `founded`) with unknown facts and no forced identity, keeps the source unchanged, invents no negatives, keeps the `FactOutputDecider`, `DuplicateFactDetector` and `SameEntityLinker` targets for it unknown, keeps the exact original alias match, builds the decoded-span pair-encoder and energy projection independently of the original one with the unchanged row, and keeps the original rank labels, native proposal, cache, energy and encoder gradients and the frozen pair encoder (`src/train/production_learned_heads_tests.rs::exp004_root_partial_provided_ranking_keeps_original_pairs_labels_and_encoder_gradients_cpu`); the provided-observation preparer fixes subject start/end and object start/end independently, so an available role is kept when the other is unavailable, counts each affected query once as unavailable (also when both roles are missing) and keeps the known relation labels and the record unchanged, through the real `SlotPlan`, `SourcePointerContext`, entity spans, preparer and `PointerState` (`src/train/production_query.rs::exp004_provided_observation_preparer_preserves_each_available_role_and_counts_queries_cpu`); checkpoint, import and native resume with reuse of the step-5250 source parameters. The old fixed-rule de-duplication test is removed. Tests — `boundary_pair.rs`: `exp004_boundary_candidates_order_utf8_document_masks_and_fixed_spans_cpu`, `exp004_boundary_attention_ce_reaches_encoder_and_final_query_with_empty_rows_cpu`, `exp004_boundary_unknown_outside_top8_marginal_ce_and_gradients_f64_cpu`, `exp004_boundary_role_padding_preserves_values_and_gradients_cpu`, `exp004_boundary_selected_span_mean_uses_raw_cover_overlap_cpu`, `exp004_boundary_score_gradient_policy_preserves_dropout_rng_and_downstream_gradients_cpu`, `exp004_boundary_observed_roles_bypass_poisoned_network_and_candidates_cpu`, `exp004_boundary_mixed_known_mask_matches_dense_known_loss_and_gradients_cpu`, `exp004_boundary_provided_onehot_features_and_gradients_are_finite_cpu`, `exp004_boundary_zero_width_interiors_are_zero_with_finite_gradients_cpu` (audits of the existing guarded feature producers for one-hot provided values and zero-width interiors; no clamp added); `learned_output.rs`: `exp004_binary_unknown_rows_have_finite_zero_loss_and_gradients`, `exp004_binary_soft_f1_has_finite_nonzero_gradients`, `exp004_link_components_are_transitive_and_order_independent`, `exp004_binary_execution_padding_preserves_values_and_input_parameter_gradients`, `exp004_binary_bce_extreme_known_logits_and_zero_match_f64_values_and_gradients`; `fact_output.rs`: `exp004_fact_loss_selects_unknown_before_mlp_and_detaches_all_inputs`, `exp004_fact_all_unknown_skips_nonfinite_neural_inputs`, `exp004_fact_provided_onehot_and_zero_features_have_finite_actual_head_gradients`, `exp004_fact_zero_layer_interiors_have_finite_actual_parameter_gradients`, `exp004_fact_zero_prediction_and_zero_positive_mass_have_finite_actual_head_gradients`, `exp004_fact_empty_rows_have_empty_outputs_and_no_parameter_gradients` (numerical audit; the three non-empty cases backpropagate the real BCE and soft-F1 through the head and require all ten parameter gradients to exist and be finite, with three rows padded to four, one-hot and zero inputs, zero layer interiors set only in the test, saturated logits of ±1000, and zero positive and zero predicted mass; the empty-row case requires empty outputs and a constant zero loss, runs backward through an unrelated anchor, and requires all ten head parameter gradients to be absent; all nine input groups stay detached in every case; no runtime math, clamp, schema or target change); `duplicate_fact.rs`: `exp004_duplicate_features_and_inference_are_symmetric_cpu`, `exp004_duplicate_targets_never_turn_unknown_matches_into_negatives`, `exp004_duplicate_unknown_pairs_are_selected_before_neural_forward`, `exp004_duplicate_components_choose_highest_score_then_source_index`, `exp004_duplicate_all_unknown_keeps_parameters_out_of_optimizer_updates`, `exp004_duplicate_degenerate_geometry_and_gradients_are_finite_cpu` (IoU and distance divisions are safe because `FactLocation::validate` rejects zero-length spans first); `same_entity.rs`: `exp004_same_entity_host_features_are_symmetric_and_unicode_aware`, `exp004_same_entity_pair_list_stays_inside_documents`, `exp004_same_entity_logits_are_exactly_swap_symmetric`, `exp004_same_entity_interior_mean_excludes_endpoint_tokens`, `exp004_same_entity_unknown_pairs_give_zero_loss_and_gradient`, `exp004_same_entity_groups_are_transitive_and_keep_byte_spans`, `exp004_same_entity_degenerate_inputs_give_finite_features_and_gradients` (empty strings and other degenerate inputs give finite features and gradients), `exp004_same_entity_nonfinite_unused_tokens_preserve_real_head_values_and_gradients_cpu` (a code fix in `same_entity.rs`: before the row-wide prefix sum for the interior mean, positions outside the strict interiors of the mentions actually used are set to zero, because a NaN or Inf at an unrelated earlier token could otherwise enter another mention's interior through the prefix subtraction; endpoints are gathered separately and unchanged; the test checks that NaN and ±Inf at unused tokens leave the real head's outputs, loss and source, type and all ten parameter gradients equal to a clean run); GPU, Spark only: `boundary_pair::tests::exp004_boundary_attention_ce_cuda` (`#[ignore]`, run with `--features cuda --lib ... -- --ignored --exact --test-threads=1` and `DRE_TEST_GPU=1`; a CUDA-enabled CPU filter shows 10 passed, 1 ignored for `boundary_pair`) | M10, M12 |
| `exp004_*` / `refinement_v2_*` config and import | CPU (EXP-004-A3): strict v3 native policy and eight-call config; decider `512H+599060` plus `4H` retained markers; actual v2 model/Adam import preserves compatible tensors, parameter IDs, optimizer scalars, loader and token/LR schedule, rejects incompatible or corrupt source members, and keeps source bytes unchanged. New decider/marker state initializes separately; subsequent Adam update retains module learning rates. Earlier step-5250 import checks remain for that historical entry point. | M10, M12 |
| `exp004_project_facts_*` | CPU (13 tests): the final hard projection of learned facts (`ConstraintSolver::project_facts`, `docs/references/guidance.md`) ignores `NO_RELATION` scores, keeps underflowed positive labels and self groups, ranks hard conflicts by `FactOutputDecider` probability before relation score, relabels positive alternatives before any repair, rechecks group cardinality and exclusion after grouping, applies structural rules over the transitive union of learned groups and trusted canonical identities (cardinality and antisymmetry hold across different provided IDs with the same canonical ID), keeps native exceptions, never hard-excludes on predicted types, stays hard-valid in limited search while trying every allowed positive extension and reporting local conflicts, matches an independent exhaustive reference on exact components, and rejects invalid metadata without panicking (`ignores_nr_scores_and_keeps_underflowed_positives_and_self_groups`, `hard_conflicts_use_fact_probability_before_relation_score`, `relabels_positive_alternatives_before_any_hard_repair`, `rechecks_final_group_cardinality_and_preserves_native_exceptions`, `hard_types_do_not_use_predicted_types`, `limited_search_is_hard_valid_and_reports_local_conflicts`, `limited_search_tries_every_allowed_positive_extension`, `exact_objective_matches_independent_exhaustive_reference`, `rejects_invalid_metadata_without_panicking`, `rechecks_exclusion_after_learned_subject_grouping`, `preserves_trusted_canonical_cardinality_across_provided_ids`, `preserves_trusted_canonical_antisymmetry_across_provided_ids`, `unions_learned_and_trusted_equivalence_transitively`, each prefixed `exp004_project_facts_`) | M10, M13 |
| `exp004_*` / refinement policy losses | CPU (EXP-004-A3, spec §6.2.3): eight real calls and immutable snapshots; eight acceptance/seven outcome decisions; hiding retained input without deleting the answer; supplied/padded fields unchanged; coherent raw-byte span alternatives; taken-arm next-proposal labels only; zero unknown gradients; discordant replacement targets; separate arm reductions; deterministic action replay across packing/retry; exact retained posterior readout; all four output-head gradients; no source-token-gap candidate. The central 20 October run passed 217 focused checks across core/root packages, with one GPU case ignored. CUDA execution remains pending. | M10, M14 |
| `exp004_mode_separation_gpu` | GPU, Spark only (`tests/pointer_modes.rs`): provided-entity and source-boundary modes produce separately labeled results on mixed scripts; supplied boundaries report probability 1, `NONE` mass 0 and null `boundary_selected_options`, while proposed roles report an option index below 64 (§6.2, §6.2.2) | M10 |
| `exp004_*` tiled mention pooling | CPU, plus GPU tests ignored unless run with `DRE_TEST_GPU=1`: mention pooling in fixed tiles of 64 mentions (span score computed once over the source; partial-tile padding built on the host by `SlotPlan::tensors`, one finite dummy key per dummy row, removed afterwards) matches an independent dense reference in values and in source, score and projection weight and bias gradients for 131 overlapping mentions over 3 tiles in packed documents, with zero gradient on padding; the A3 step-5826 shape (two single-token mentions, one partial tile, width 512) matches the untiled expression under twelve buffer-placement shifts on CPU and Spark CUDA (plain and autodiff); rows with no mentions do not project the source. | M10 |
| `exp004_*` execution padding | CPU: query/byte/token execution padding preserves real values and gradients; original source keys and NONE remain available; source banks/metadata are reused; provided embeddings stay equivalent; source-chain chunking with `RefinementDecider` preserves eight-call values/actions and gradients, with zero padded gradients. Action randomness is keyed by logical occurrence/document/local slot, never physical packing position. | M10 |
| `exp004_*` phase-2 regrouping | CPU only: cross-shape merges reach the expected smoke-class batches (executed at B2/B16 and B4/B16) without losing a query, respect the actual maximum axes and both budgets, keep groups that cannot merge as they are, are complete and within budget for skewed shape mixes, and keep document identity, mode mix and evidence RNG through regrouping and recovery (7 real documents at B8: no extra RNG stream, exact recovery replay); batch sizes are powers of two and padded batch rows are empty but count against the token and query budgets; the densest high-Q rows are never left in an extra group (four highest-Q rows in one group and the other 13 non-empty rows at B16, deterministic, full inventory and budgets); normal resume rejects packing policies v2, v3 and v4 and restores v5 exactly (`tests/production_packing.rs::exp004_cross_shape_regrouping_reaches_two_smoke_class_batches_without_query_loss`, `exp004_cross_shape_merges_obey_actual_max_axes_and_keep_physical_exceptions`, `exp004_mixed_regrouping_is_complete_and_budget_safe_for_skewed_shapes`, `exp004_regrouping_and_recovery_preserve_document_identity_mix_and_evidence_rng`, `tests/production_packing.rs::exp004_padded_batch_rows_are_empty_and_count_against_token_and_query_budgets`, `tests/production_packing.rs::exp004_dense_8896_provided_queries_survive_the_reduced_physical_budget_cpu` (synthetic shape fixture, not recovered data: at `max_padded_slots` 8,192 one B16/T512/Q1024 batch becomes two B8/T512/Q1024 batches while all 8,896 supplied queries, document and pair keys, gold label sets, evidence and loss weights are kept), `tests/production_checkpoint.rs::exp004_normal_resume_rejects_old_packing_and_restores_current_policy_exactly`) | M10 |
| `exp004_*` fixed batch and document axes | CPU only: `DocumentLayout::with_document_padding` rounds the document capacity up to the next power of two without truncating, keeps real rows and their logical documents unchanged and gives padded documents the empty range `T..T-1`; appended empty batch rows and inactive documents are never logical documents; encoder padding (embedding, oHC, FFN, readout, relay initialization) from `B2/D3` to `B4/D4` leaves real values and all thirteen parameter gradients unchanged and gives padded positions zero gradients; padded batch and document axes keep real inputs, queries and `NONE` masks; the batched relay read matches the per-document computation in values and gradients, and a `B4/D8` padded layout matches `B2/D3` in values, source and relay leaf gradients and all eight projection weight and bias gradients; the shared rotary gather matches the per-document rotary and an `f64` reference; padding the batch (B2 to B3/B4 plus inactive documents up to D8) leaves losses, source, query and pointer gradients, `NONE` gradients and RNG unchanged (`exp004_document_capacity_keeps_real_rows_and_empty_ranges_cpu`, `exp004_inactive_document_axis_is_not_a_logical_document_cpu`, `exp004_document_capacity_never_truncates_cpu`, `exp004_encoder_empty_row_document_padding_helpers_cpu`, `production_query.rs::exp004_fixed_batch_and_document_axes_keep_real_inputs_queries_and_none_masks_cpu`, `relay::batch_tests::exp004_batched_relay_read_matches_legacy_values_and_gradients_cpu`, `relay::batch_tests::exp004_relay_batch_padding_preserves_values_leaf_and_parameter_gradients_cpu`, `relay::batch_tests::exp004_document_position_gather_matches_legacy_rotary_and_f64_cpu`, `training_query_batch_tests.rs::exp004_batch_padding_preserves_loss_source_query_pointer_gradients_and_rng`) | M4b, M10 |
| `exp004_*` dirty padding in encoder producers | CPU only: (passed in the central CPU run, `runs/exp/exp004-heads-20261019/cpu-dirty-padding.json`, each case 1/1; spec §6.6 padding contract) padded positions filled with NaN, ±Inf or ±1e30 (and empty or fully inactive rows) leave all real input and parameter gradients equal to a clean run. Code fixes: oHC stream initialization selects valid positions before its input and after its offset; Lngram selects valid positions on the pre-norm input and on the current and alternative lookup rows before the surrogate arithmetic, and in smoothing selects before the norm, before the tap multiply and on the output, while the valid-prefix projection biases are unchanged. The wavelet already selected its input before the projection and gets a test only. Stages, readout and relays have no layout or API change. (`dre-ohc --lib tests::exp004_ohc_stream_init_dirty_padding_preserves_parameter_gradients_cpu`; `dre-lngram --test lngram`: `exp004_lngram_dirty_padding_preserves_all_parameter_gradients_cpu`, `exp004_lngram_incomplete_ngrams_select_poisoned_lookup_rows_before_surrogate_arithmetic_cpu` (an unused table row set to NaN for both surrogates), `exp004_lngram_smoothing_dirty_padding_preserves_input_and_parameter_gradients_cpu`; `dre-wavelet --test wavelet exp004_wavelet_dirty_padding_preserves_all_parameter_gradients_cpu`; `dre-encoder`: `exp004_embedding_dirty_padding_preserves_projection_and_table_gradients_cpu`, `exp004_swiglu_dirty_padding_preserves_input_and_all_projection_gradients_cpu`, `exp004_backbone_dirty_streams_preserve_banks_and_actual_gradients_cpu` (embedding, SwiGLU and the full backbone with dirty padded streams keep the banks and real gradients unchanged); `docs/references/ohc.md`, `docs/references/lngram.md`) | M3, M4, M6, M10 |
| `exp004_*` dirty padding in denoiser, attention and GDN-2 | CPU only (passed in the central CPU run, `runs/exp/exp004-heads-20261019/cpu-dirty-padding.json`, each case 1/1; spec §6.6 padding contract) (`docs/references/refinement.md`, section "Padding selection and unused branches"): padding is selected out before projections, normalization, nonlinear features and weighted reductions, not multiplied by zero. Denoiser: invalid source positions are removed before the bank projection and projected padded keys and values are zeroed; query assembly removes padded pairs, padded state and zero-visibility distributions before the matrix products, uses step 0 for padded embedding lookups, and zeros padded queries before graph interaction and padded head outputs afterwards; the supplied-pair baseline follows the same rule; exact visibility endpoints skip the unused branch. Normal update: the convex formula is unchanged for `0 < eta < 1`; `eta = 1` returns the prediction without the old-state term and `eta = 0` returns the old distribution without normalizing unused logits (production still requires `eta > 0`); observed pointer predictions are removed before posterior normalization; remask, active and observed decisions use boolean conjunction. Local attention, relay attention and RoPE select padding before their projections and pairwise products; GDN-2 removes padding before projection, the causal short convolution removes inactive shifted values before its learned weights, and padded recurrent results are removed before output normalization and projection. No real logit or supervised target is clamped. (`exp004_denoiser_nan_source_and_query_padding_preserves_eight_round_outputs_and_gradients_cpu`, `exp004_zero_visibility_and_nan_query_state_padding_have_finite_actual_gradients_cpu`, `exp004_baseline_nan_source_and_pair_padding_preserves_outputs_and_gradients_cpu`, `exp004_normal_update_eta_endpoints_ignore_unused_nan_operands_and_gradients_cpu`, `exp004_remask_observed_nan_predictions_and_padded_flags_have_finite_actual_gradients_cpu`, `exp004_remask_onehot_zero_singleclass_and_change_features_have_finite_gradients_cpu`, `local_attention_nan_padding_outputs_and_gradients_cpu`, `relay_attention_nan_source_and_document_padding_outputs_and_gradients_cpu`, `gdn2_causal_depthwise_nan_padding_preserves_values_and_actual_gradients_cpu`; the GDN-2 test covers the production short-convolution producer against an independent `f64` reference, not the GPU-only full recurrence). These fix concrete invalid-value paths; they are not shown to cause the native-validation failure | M4, M4b, M7, M9, M10 |
| `exp004_*` dirty padding in entity and pair features | CPU only: (passed in the central CPU run, `runs/exp/exp004-heads-20261019/cpu-dirty-padding.json`, each case 1/1; spec §6.6 padding contract) inactive positions with NaN or ±Inf are selected out before any arithmetic, so real outputs and gradients stay equal to a clean run. Code changes (entities and plan): one shared half-open range union of missing source positions (`source_union_missing`) is used by mention pooling, `SameEntityLinker` and the pointer sibling path, and `SlotTensors` caches the optional `mention_source_missing` mask, also without autodiff; unused source positions are cleaned before the global span-score network; missing gathered span and mention vectors are selected out before weighted pooling and scoring; for an unknown type the type-embedding contribution is selected to zero instead of multiplied by zero (the looked-up row may itself be non-finite); padded subject and object vectors are zeroed before their product, padded distance and confidence are cleaned before the projection, and padded pair outputs are selected; empty inputs, including no entities with padded physical slots, produce zeros. In `src/train/production_learned_heads.rs` the original provided-mode rank loss selects out padded slots before the local projection, using `plan.slot_count()` and the row lengths: a plan with no padding allocates no mask, and a padded plan uploads only a boolean `[B,M,1]` mask. (`entities.rs`: `exp004_pair_encoder_dirty_source_padding_preserves_outputs_and_actual_gradients_cpu`, `exp004_entity_pool_missing_mentions_and_unknown_types_select_nonfinite_values_before_scoring_cpu`, `exp004_pair_padding_selects_nonfinite_endpoints_geometry_and_confidence_before_projection_cpu`, `exp004_pair_encoder_empty_entities_and_padded_slots_have_zero_outputs_without_projection_cpu`; energy in `dre-relations`: `exp004_energy_dirty_padding_preserves_real_outputs_and_actual_gradients_cpu`, `exp004_energy_unknown_nonfinite_scores_are_selected_out_before_softplus_cpu`, so non-finite scores of unknown rows are removed before the softplus). Audit of the training loop: no `Tensor::empty` with a nonzero size is produced under `src/train`, `physical_input_data` fills every ID with padding before copying the real tokens, and the remaining numeric masks in `production_remask_targets` are detached observed/remasked flags and a boolean-comparison settled count that feed no network input or parameter gradient, so they are left unchanged; empty allocations elsewhere in the relations crate all have a zero-sized axis. The cleaning never clamps or replaces active real values. This removes invalid values from inactive positions; it is not shown to cause or resolve the native-validation failure | M9, M10, M13 |
| `exp004_*` dirty padding in pointer and boundary code | CPU only (passed in the central CPU run, `runs/exp/exp004-heads-20261019/cpu-dirty-padding.json`, each case 1/1; spec §6.6 padding contract): physically padded source hidden states in the pointer context are set to 0 before any arithmetic; missing queries and ignored losses are selected out before arithmetic; observed token values are gathered directly; the strict-interior and selected-cover prefix sums exclude unused source positions through `source_union_missing`. Non-finite values at real, used positions stay visible. No `PointerState` shape or API change (`boundary_pair::dirty_tests`: `exp004_pointer_dirty_padding_preserves_real_outputs_and_gradients_cpu`, `exp004_pointer_inactive_visibility_and_observed_operands_are_selected_cpu`, `exp004_pointer_zero_weight_dirty_logits_have_zero_gradients_cpu`, `exp004_boundary_dirty_unused_source_prefixes_preserve_values_and_gradients_cpu`) | M10 |
| `exp004_*` host-built indices | CPU only (the six tests below passed in the central CPU run, `runs/exp/exp004-heads-20261019/cpu-index-debug.json`, each 1/1): `debug_assert`s on the host-built upload indices and physical tensor shapes in the plan, entity and remask selectors, with no device readback. Source-query sentinels (`usize::MAX` subject/object) are kept out of the tensor conversion; `pair_entities` starts at 0 and subject/object at −1. The entity-index debug check bounds against the actual flat entity bank. The audit also found that the unused method `plan.document_entity_count` overcounts when an empty physical row sits between two non-empty rows; this is reported only, not repaired here, and is not identified as the cause of the CUDA illegal-address failure (`dre-relations --lib exp004_source_query_upload_keeps_sentinels_out_of_entity_gathers_with_padded_rows_cpu`; root: `exp004_root_compact_selectors_preserve_physical_batch_padding_full_roles_and_assignments_cpu`, and three tests that run only with debug assertions: `exp004_root_host_index_rejects_usize_sentinel_before_cast_cpu`, `exp004_root_host_index_rejects_i32_overflow_before_cast_cpu`, `exp004_root_host_index_rejects_negative_sentinel_before_upload_cpu`). After an ordinary `FactOutputDecider` failure the opt-in diagnostic also captures all four actual token-probability rows and the outside mask of the failed pointer row, with a CPU `f64` reference for the entropy, one-hot and non-finite checks and the mapped feature columns 3–6, using borrowed references only, with no recomputation and no readback in healthy runs (`exp004_failed_pointer_row_capture_preserves_actual_values_mask_and_cpu_entropy_reference_cpu`); no entropy formula was changed. The CUDA `packed_gather_equivalence` oracle now expects zero for padded endpoints and their gradients, matching the earlier gather cleaning. After the training out-of-bounds failure at step 5438, a static audit added more debug-only assertions, with no math, key, query or loss change and no device readback: in `training_query.rs` the Hungarian assignment's rows and columns are unique and target labels and tokens fit `i32`; in root `production_query.rs` each packed query range is real and in the same document, document-local matched queries, gold, relation labels, annotated spans and source-document endpoints are in range, and the global query offset is applied once; in `production_remask_targets` the gold fields' packed owner, physical row, shapes and alternative counts are consistent. ProdTrain's gradient-shape check `production_recovery::assert_gradient_shapes` is now called at all three places where fresh gradients are collected with `from_grads` (`production_loop`, `production_gradient_diagnostics`, `production_diagnosis`), without draining or reinserting gradients and with no GPU readback; it is compiled only in test and debug builds (`cfg(any(test, debug_assertions))`), so an ordinary release build has no added traversal, readback or synchronization; the binary for the step-5438 production resume is built with `CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true`, which turns these host guards (and the other `debug_assert` index checks above) on in the deployed release. ProdTrain's recovery audit found that `finish_microbatch` only reports a deferred buffer error and that `GradientsAccumulator.grads` swaps its state out empty, so draining, synchronizing and reinserting gradients does not count them twice; its other debug-only guards check the replanned local document index, the row token and query axes and the flattened `i32` range. Tests (passed 1/1 each in `runs/exp/exp004-heads-20261019/cpu-training-layout.json`; `train::production_recovery::tests`): `exp004_replanned_microbatch_rejects_invalid_local_indices_and_axes_cpu`, `exp004_gradient_shape_guard_rejects_broadcastable_wrong_parameter_dimensions_cpu`, and `exp004_gradient_accumulation_drain_and_restore_preserves_different_batch_shapes_cpu` (the actual `Linear` parameter gradient over a B3 and a B1 microbatch with drain and reinsert equals a joint backward). No model, label, query, key or RNG change. Status: production is stopped at the native step-5438 checkpoint (the clean stop wrote 5438 and removed 5437; the user accepted 5438 in place of the unavailable 5437), and its immutable copy and manifest are hash-verified (`runs/exp/exp004-heads-20261019/native-5438-preserved.json`: manifest sha256 `05ce7e9b454a7d098c73c17535a9e70af14c456040551662fac1a08bd1d9ccaf`, model sha256 `feade0220f937c89f91b00cb8f988def48e47b15beea94fdbe76226406230a16`). The same central CPU run (`runs/exp/exp004-heads-20261019/cpu-training-layout.json`) also passed the ten existing training regressions affected by these changes. A CUDA memcheck of the real training on the frozen binary, meant to cover steps 5439 (the failing batch) and 5440, was ended with SIGTERM after 4,612.814 s in total. Step 5439, the failing batch, was committed just before the exit (loss 7.548772454, gradient norm 10.87304705, 8,149 tokens, 3,766.712 s logged; logical batch hash `11157c24d767dd5efc01e3c760b567ff97313c0359bd069e0999ec01e91c8504`). Because the process was stopped, memcheck wrote no summary and recorded no error counts (log sha256 `6f20aa4c89324325ebbf9d8e6525b03acf30e33365bdde71c67302a5371f0b64`), so this is not a clean memcheck pass and it identified no producer; its output went only to an isolated directory and the step-5438 source checkpoint is unchanged. The dense mask layouts and host guards are a plausible fix but are not proven to remove the failure. No cause has been identified. It found no producer of the failure, added no new test, and the failure is not resolved | M9, M10 |
| `exp004_*` relay mask layout | CPU and CUDA (`docs/references/relay_attention.md`; the two CPU tests passed in `runs/exp/exp004-heads-20261019/cpu-index-debug.json`, each 1/1, and the CUDA test passed under `compute-sanitizer --tool memcheck` with 0 errors, `runs/exp/exp004-heads-20261019/materialized-mask-probe.json`): the relay read's outside mask (built by the private `relay_outside_mask`, called from `relay_read`) is materialized as a full `[D, H, 16, T + 16]` boolean tensor through the new shared helper `materialized_attention_mask` (expand, flatten, restore) instead of a broadcast layout with stride 0, and the generic-mask test and timing callers use the same helper; the CUDA test checks the production helper's physical strides and storage bytes before attention; the main agent's CUDA memory-sanitizer run on the old code reported 2,241 errors, reading up to 231 bytes past a 512-byte allocation, and in the D8/H8/R16/T48 fixture the old mask had 512 bytes of storage for 65,536 logical elements; no kernel, weight or attention math changed (`relay_batch_tests.rs`: `exp004_relay_mask_materializes_broadcast_layout_and_preserves_all_logical_values_cpu`, `exp004_eight_head_relay_read_matches_independent_dense_mask_values_and_gradients_cpu`, CUDA `exp004_cuda_production_relay_dense_mask_storage_and_attention_match_independent_oracle`) | M4b, M10 |
| `exp004_*` boundary candidate mask layout | CPU (test passed 1/1 in the central CPU run, `runs/exp/exp004-heads-20261019/cpu-training-layout.json`; `docs/references/span_pointer.md`): the `BoundaryPairScorer` candidate-attention outside mask is expanded from `[rows, 65]` to `[rows, 4, 65, 65]` and stored densely (flatten and reshape) before `mask_fill`, as for the relay mask; keys, queries, losses and math are unchanged; not shown to cause the training illegal-address failure (`boundary_pair::tests::exp004_boundary_attention_mask_is_dense_with_f64_values_and_gradients_cpu`: logical mask, dense strides, and `f64` masked-softmax values and gradients over three differently masked rows, including a `NONE`-only padded row) | M10 |
| `exp004_*` sparse global read mask layout | CPU and CUDA (`docs/references/refinement.md`, lines 117–121; the CPU test passed 1/1 in `runs/exp/exp004-heads-20261019/cpu-training-layout.json`, the CUDA test has not run yet): the outside mask shared by `SparseGlobalAttention1/2` (`read.rs` `read_weights`) was expanded from `[B, C, T]` to `[B, H, C, T]` with a zero stride on the head axis; the new `materialized_read_mask` expands, flattens and restores it before `mask_fill` and keeps the same full mask for the backward pass, used by both layers' forward and weights; no module, kernel, vendored code, network math, query or key change. This is a layout guard only and is not identified as the cause of the step-5438 failure (`exp004_s1_s2_eight_head_masks_are_dense_and_read_gradients_match_oracle_cpu`; CUDA `exp004_cuda_s1_s2_dense_masks_preserve_full_read_values_and_gradients`) | M9, M10 |
| `exp004_*` physical document cap | CPU only: with `max_documents_per_microbatch` set, 171 real examples are replanned through the actual physical input, layout and `SlotPlan` so every physical microbatch has a document axis of at most 64, while document IDs, token IDs, query counts, annotations and gold stay unchanged; the option is omitted from JSON when unset, 0 is rejected, the configured limit writes no recovery entry or event, and an ordinary exact resume requires the recorded value to be unchanged (a new value needs an explicit restart) (`src/train/production_query.rs::exp004_configured_document_cap_replans_real_shapes_without_losing_supervision_cpu`, `src/train/production_loop_regressions.rs::exp004_document_cap_options_are_recorded_and_checked_on_native_resume_cpu`) | M10 |
| `exp004_*` non-finite gradient diagnostics | CPU only (`src/train/production_gradient_diagnostics.rs`): when a phase-2 step finds a non-finite gradient, it saves the pre-step model and optimizer and the pre-batch loader in a free gradient-spike slot, or under a unique gradient-nonfinite step-suffixed name when both slots are taken, so no earlier capture is overwritten; before the snapshot, a `nonfinite_gradient_detected` event records the failed step's own weighted losses (the total and all 11 named terms, from the original readbacks); the report names the exact parameter group, paths, IDs, shapes and NaN/Inf counts, with the physical placement, seeds and batch hash; with the retry option off, each of the 11 loss components is rerun on a fresh same-seed graph, one gradient set at a time, with a flushed report each (skipped when the retry option is on); no update is applied from the non-finite gradients (no suppression or partial step); since the 19 October 2026 recovery decision (EXP-004-A1 `nonfinite_gradient_recovery`) the same batch is then recomputed once and the run stops only if it is non-finite again when the retry is used up, the CLI maps the `NONFINITE_GRADIENT_RETRY_EXHAUSTED` error prefix to exit status 78 (the existing `RestartPreventExitStatus`, so the service is not restarted) while every other error keeps exit status 1, and the supervisor does not replay a run whose retry is used up even if its journal advanced (binary tests: `tests::exhausted_nonfinite_gradient_retry_is_fatal_without_reclassifying_other_errors`, a unit test of the exit classification, and `tests::supervisor_does_not_replay_an_exhausted_nonfinite_retry_even_if_the_journal_progressed`, which runs a real CPU subprocess); the resume state always writes four recovery keys (`nonfinite_gradient_retries` and `nonfinite_gradient_failures`, starting at 0; the pending `nonfinite_gradient_batch` {step, batch_hash, failed_attempts, plan_identity}, null when none is open; and the policy transition history, starting empty); states saved before the change read them as these defaults, and counters 1/1 with no pending retry is a valid completed retry; the existing resume fixtures and `exp004_normal_resume_rejects_old_packing_and_restores_current_policy_exactly` set these values training-loop recovery tests (`src/train/production_gradient_recovery_tests.rs`): the first retry keeps the weights and Adam state and then applies exactly one update (the final Adam check compares the semantic state, i.e. step and rank scalars, record paths and each named moment by parameter ID, dtype, shape and exact element bytes, not the serialized buffer bytes, whose padding and order may differ); a second non-finite result on the same batch uses up the budget; with the option off a failure is recorded without a retry; the pending batch record survives resume serialization; a retry after resume rejects changed physical plans or seeds; and a resume may turn the option on only as a flag-only change (`exp004_nonfinite_retry_keeps_weights_and_adam_then_applies_exactly_one_update_cpu`, `exp004_second_nonfinite_on_same_batch_exhausts_retry_budget_cpu`, `exp004_disabled_retry_records_failure_without_retry_cpu`, `exp004_pending_nonfinite_batch_survives_resume_serialization_cpu`, `exp004_retry_rejects_changed_physical_plans_or_seeds_after_resume_cpu`, `exp004_resume_may_enable_retry_only_by_a_flag_only_change_cpu`). Central CPU check, 19 October 2026: the six recovery tests, the two CLI tests and the native counter round trip passed; the first recovery test initially failed only on its byte comparison of the serialized Adam buffers (1,560 vs 1,544 bytes), and after the test-only change to the semantic Adam comparison it passed on its rerun, with no runtime code change; NaN, +Infinity and -Infinity are written as explicit strings, never as JSON null (the tests make no assumption that the failed total was finite) (`exp004_fatal_gradient_snapshot_preserves_existing_spike_evidence_cpu`, `exp004_nonfinite_gradient_report_identifies_exact_parameter_paths_and_counts_cpu`, `exp004_diagnostic_nonfinite_numbers_never_disappear_as_json_null_cpu`). Diagnostic only; the cause of the step-5268 failure is not identified | M10 |
| `exp004_*` invalid probability output | CPU (binary tests): an error with the exact `INVALID_PROBABILITY_OUTPUT` prefix exits with status 78 (in `RestartPreventExitStatus`, so the service is not restarted) and the supervisor does not replay the run even if its journal advanced; the existing non-finite gradient prefix keeps its handling and every other error keeps exit status 1. This is a fatal stop, not a clamp or retry (`tests::invalid_probability_output_is_fatal_without_reclassifying_other_errors`, a unit test of the exit classification; `tests::supervisor_does_not_replay_invalid_probability_output_even_if_the_journal_progressed`, which runs a real CPU subprocess). The validation error is raised where the existing raw relation-confidence check already fails: that error gets the `INVALID_PROBABILITY_OUTPUT` marker with the query and predicate, and other overlay errors are not reclassified (`exp004_invalid_relation_probability_is_fatal_without_clamping_or_reclassifying_other_output_errors_cpu`, on a real overlay). For this run, validation can be made serial as an execution control, not a model change: `DRE_VALIDATION_DOCUMENT_WORKERS=1` in production (default 4 unchanged) or `eval_modes --threads 1` streams the documents directly on the calling thread, with no Rayon pool or other OS thread, and both report the actual worker count, execution path and wall-clock time (`exp004_validation_document_worker_control_uses_serial_real_dispatch_and_reports_actual_count_cpu`: caller thread ID, peak of 1, order, option parsing and report). The service script carries the setting: `scripts/prod_service.py install` writes `Environment=DRE_VALIDATION_DOCUMENT_WORKERS=N` into the unit (default 4); `start` without the variable keeps the installed value, while an explicit value changes only that line and reloads the daemon; `launch.json` records the count as a top-level number `validation_document_workers`; checkpoints and options are unchanged (Python tests in `tests/test_prod_service_exp004.py`: `test_install_validation_workers_default_and_ascii_integer_grammar`, `test_invalid_validation_workers_prevent_install_and_start`, `test_start_overrides_only_validation_workers_and_records_runtime_snapshot`, `test_start_without_worker_environment_preserves_installed_one`, `test_start_requires_installed_unit_before_probes_or_systemctl`). Validation routes: the three held-out native validation calls keep the strict `extraction_validation` path and its split guard unchanged, while the two checked-diagnostic calls (records whose split is not validation) explicitly request the new `extraction_diagnostics` path, which uses the same worker control but records no per-round readouts and selects nothing; the purpose is set at each call, never switched by the record's split, and no record is rewritten or filtered. The native path still rejects non-validation records before any network work and keeps its defaults (the fixed 216/1000 native cohort and the 8 per-round proposed-mode curves); checked diagnostics use the unchanged checked data and leave calibration and training untouched (`exp004_native_scope_rejects_nonvalidation_and_checked_scope_disables_round_curves_and_selection_cpu`: the shared split guard and network readout flag, plus no selection, a null phase, empty curves and single-worker metadata for checked diagnostics). Before the marked error is returned, all five validation and checked routes catch only that typed marker (`production_checkpoint::INVALID_PROBABILITY_OUTPUT`) and save the current model, Adam state, current post-step loader and native counters both to `diagnosis/invalid-probability-<step>-<suffix>/latest`, where the suffix is the first unused number starting at 0 (so a second capture at the same step cannot overwrite the first), and to the native `latest`, so the evaluated weights are kept even when no periodic checkpoint was due; earlier captures are never overwritten, and an I/O error during the capture still ends in the marked stop. There is no inference retry, clamp, suppression or change to the model math (`src/train/production_gradient_diagnostics.rs`: `exp004_invalid_probability_capture_is_narrow_and_always_terminal_cpu`, `exp004_invalid_probability_snapshot_never_overwrites_an_earlier_capture_cpu`). The single-worker setting applies only to validation; the training network already runs from one caller, and the CPU tokenizer, preparer, prefetch, workers and host solver stay parallel and unchanged. The existing fatal range check of the learned output heads now records the head name with the first invalid index and value, without clamping or changing the math (`src/learned_output.rs` `probability_error_tests::exp004_probability_error_reports_actual_head_first_index_and_value_without_clamping_cpu`: all three head names, the first actually invalid entry, valid values unchanged), and native and production validation errors carry the mode, source, language and document ID. An ignored native probe can be pointed at one document, source and language and checks, before and after the networks, the finiteness of every `FactOutputDecider` feature group, the `DuplicateFactDetector` base and geometry features, the source hidden states and the boundary pooling, and the actual `FactOutputDecider` logits and sigmoid. An audit of the nine `FactOutputDecider` feature producers found no unsafe formula and made no runtime change (local relation energy is an FP32 linear map; the five incident and weighted rule energies are polynomials without log, division or infinite masks, and the hard forbidden mask does not feed any feature; entropies clamp the log at 1e-30; observed byte and span values are 1/0; geometry uses safe `ln(1+width)` and signed absolute gaps). `src/train/production_learned_heads_tests.rs::exp004_root_provided_onehot_fact_features_and_real_head_gradients_are_finite_cpu` uses a real provided fixture with finite raw relation logits in [−1024, 0] driven to one-hot and checks that all nine feature groups are finite, all 22 entropies are 0, the output is finite and in range, the BCE and soft-F1 are finite, the MLP's first, second and output layers get finite nonzero gradients, and every `FactOutputDecider` input is detached from the encoder. Pointer entropy fix: in the full-history failure, and again in a later full serial run (139.320 s) at the Spanish REDFM document 14655-0 recorded in `docs/benchmarks/exp004.md`, the `FactOutputDecider` output probability at index 131 was NaN, and which input caused it is unknown until the post-failure dump of the nine input groups. Separately, the pointer entropy now selects the positions outside the document (`context.outside`) to 0 before computing `p`, the log and the sum, while a NaN at a real valid position is not masked (`exp004_pointer_entropy_selects_dirty_inactive_channels_before_arithmetic_and_has_finite_gradients_cpu`: the real producer with NaN and ±Inf outside the document gives finite analytic gradients and zero gradient outside). This repairs a padding path in that producer that could turn invalid values in inactive channels into a bad entropy (shown by the new test, which passed in the central CPU run, `runs/exp/exp004-heads-20261019/cpu-dirty-padding.json`, together with the failed-row diagnostic test); it is not shown to have occurred in the full-history failure, and it is not a fix for that failure. Opt-in diagnostic `DRE_DEBUG_INVALID_FACT_INPUTS=1`: only after an ordinary `FactOutputDecider` output failure, it dumps the actual stored input groups with their dimensions, first non-finite entry and row context, without recomputing anything, adding a barrier before the networks or reading back by default (`exp004_failed_fact_input_diagnostic_reads_actual_groups_at_the_failed_row_cpu`: it reads the nine real tensors at the failed row, not an unrelated row). Central CPU check (`runs/exp/exp004-heads-20261019/cpu-safe-features.json`, `ndarray` backend, one test thread): eleven numerical-feature regressions passed, each 1/1 — boundary one-hot and zero-width interiors, `SameEntityLinker` degenerate inputs including empty strings, `DuplicateFactDetector` degenerate geometry, `RemaskDecider` one-hot, zero and single-class features, the four `FactOutputDecider` cases (one-hot, zero interiors, zero positive and predicted mass, empty rows), the root provided-mode producer, and the head-name, index and value error report. The feature formulas they cover already existed; no model math was changed, and these results do not identify the cause. After the relay-mask fix, the full serial native-216 validation failed again after 450.721 s (provided mode, `sredfm`, `nl`, document 4570897, `FactOutputDecider` row 239): the object-end entropy input was −Inf while its actual token-probability row was a finite one-hot vector with CPU entropy 0, and all other inputs were finite (`docs/references/precision.md`, "Non-finite entropy from a finite one-hot input"); an approved change computes the entropy with explicit selection and uses constants for observed boundaries: the shared `learned_output::probability_entropy` now replaces `p = 0` by 1 before the log and sets those product terms to 0, with no clamp or epsilon, so a zero entry contributes value 0 and gradient 0; every positive entry gives the exact `−p·log p` (entries below the former `1e-12` clamp change), and NaN or negative entries propagate NaN, which the later finite checks reject (passed in the central CPU run, `runs/exp/exp004-heads-20261019/cpu-selected-entropy.json`: `exp004_probability_entropy_exact_zero_onehot_and_allzero_have_finite_gradients_cpu`, `exp004_probability_entropy_preserves_invalid_mass_errors_cpu`); in `boundary_pair.rs` the 65-option and byte entropies of unobserved roles use that shared function, and the candidate token log features replace zero or absent inputs by 1 before the log and then select the existing `log(1e-30)` value, while positive probabilities keep their exact log and real NaN or Inf stay invalid; observed-role constants were already correct and are unchanged, and no target loss changed (passed in `runs/exp/exp004-heads-20261019/cpu-selected-entropy.json`: `exp004_boundary_log_features_select_zero_and_absent_before_log_f64_cpu`, `exp004_boundary_output_entropy_zero_underflow_and_tiny_positive_f64_cpu`, and `exp004_boundary_provided_onehot_features_and_gradients_are_finite_cpu`, which now expects the selected-zero derivatives). For the root's observed-field constants, `BoundaryCandidates.field_observed` (`[B, Q, 4]`, one flag per boundary field, sharing the existing `state.observed` tensor without readback or upload) lets a partly observed scored role keep its observed fields; the existing candidate-order and zero-width-interior tests now check full and partial flags (passed in `runs/exp/exp004-heads-20261019/cpu-selected-entropy.json`). At the root, the pointer entropy of an observed field is exactly 0, taken from `BoundaryCandidates.field_observed` (also for partly observed roles), while unobserved fields keep their true distribution and error behaviour; the posterior-policy fingerprint adds the exact entropy policy and the observed remask constants, with the schema still at version 6 (CPU test passed in `runs/exp/exp004-heads-20261019/cpu-selected-entropy.json`: `exp004_root_pointer_entropy_observed_flags_are_exact_with_awkward_tail_and_finite_gradients_cpu`; the ignored CUDA test `exp004_cuda_root_onehot_entropy_and_mixed_fact_features_are_exact_and_finite` passed on the GPU in 60.261 s (`runs/exp/exp004-heads-20261019/selected-entropy-probe.json`; its fixture needed two compile fixes and an exclusive end for an empty token span, with no production code change); it runs the real root builder and `FactOutputDecider` gradients at H = 512, R = 942, Q = 240, K = 189 with all-observed and mixed one-hot/uniform inputs). With the entropy and observed-constant changes, the ordinary full serial native-216 validation (216 documents, one inline worker, the immutable step-5298 bundle, evaluator `8705baf4…`) passed in 1465.371 s (`runs/exp/exp004-heads-20261019/native216-worker1-selected-entropy-verified.json`, output sha256 `37fce44b43aeef083720ebd3683ba6b556a70d8d4fd94eb85be3b20dc09f1ded`); this avoids the failing evaluation but does not identify the kernel cause. The first production validation at step 5300 then completed and `best/` was written and verified (`runs/exp/exp004-heads-20261019/first-validation.json`, status `first_validation_and_best_verified`): proposed-mode strict F1 0 (tp 0, fp 0, fn 1,409; 16 positive slots emitted, 337 of 3,299 gold spans matched), provided-mode F1 0.4634 (tp 585, fp 531, fn 824); all 8 per-round proposed curves, the six per-field remask rates, the settle statistics and tokens per second are present. These are first-checkpoint quality results, not a fix of the earlier failure. Diagnostic follow-up (user request, after the step-5300 validation; code and tests not landed or run yet): from the next validation on, the proposed-mode report also gives (a) the distribution of the raw `FactOutputDecider` probability over proposed slots, namely mean, median, 90th and 99th percentiles and the fraction above 0.5; (b) a strict F1 under a raw slot gate that outputs a slot when its relation argmax is not `NO_RELATION` and neither boundary is `NONE`, read from the same final state with no extra network forward; and (c) from training, in the step metrics: `learned_head_supervision.fact_output.positive_rate`, the sum of known positive targets over the sum of known targets across physical modes and microbatches (unknown and padded targets excluded; JSON null when no target is known), next to the existing known, positive and gradient-presence fields; and a top-level `fact_output_soft_f1_loss`, the existing `1 − soft-F1` term taken detached from the same `FactOutputDecider.loss` call and weighted exactly like `fact_output_loss` (per physical mode by real mode documents over logical documents, summed over physical microbatches; not recomputed globally). It adds one scalar to the existing batched loss readback, no per-query readback, and is reset with the other values when a non-finite gradient retry discards a step. Tests (passed in the central CPU run, `runs/exp/exp004-heads-20261019/cpu-fact-diagnostics.json`, each 1/1): `exp004_root_fact_soft_f1_diagnostic_matches_existing_loss_without_changing_gradients_cpu` (real root provided mode with a constant 0.5 `FactOutputDecider`: the existing BCE plus soft-F1 value and the analytic bias gradient are unchanged, the diagnostic is detached and unknown counts are ignored) and `exp004_fact_training_positive_rate_pools_known_counts_and_serializes_empty_as_null_cpu` (unequal microbatches of 1 and 9 known targets give 1/10, not a mean of rates; no known target gives null); the existing `exp004_root_unknown_head_targets_are_constant_zero_without_input_or_head_gradient_cpu` and `exp004_unrated_partial_batch_has_no_targets_or_backward_work` now also expect the diagnostic to be zero. The evaluation side passed in the same run: `eval::slot_diagnostics::tests::exp004_proposed_fact_distribution_pools_slots_not_document_quantiles_cpu` (the probability quantiles pool all proposed slots instead of averaging per-document quantiles), `eval::slot_diagnostics::tests::exp004_raw_slot_argmax_includes_nr_and_preserves_first_tie_cpu` (the raw-gate argmax includes `NO_RELATION` and keeps the first index on ties), and `eval::modes::tests::exp004_selected_fact_spans_ignore_bad_groups_and_preserve_unknown_alias_semantics`, extended to the same-state raw-gate case. The diagnostics have not yet been seen in a GPU validation (first expected at step 5350). These are report-only: the checkpoint-selection metric (normal strict proposed-mode F1), the model, the 0.5 decision and every threshold are unchanged, and nothing is fitted on test data. At step 5450 the run reports the actual number and fraction of proposed slots whose `FactOutputDecider` probability is above 0.5 (the slots it keeps) together with the raw-gate F1; if almost none are kept while the raw-gate F1 is above 0, that is reported as a possible `FactOutputDecider` collapse for the user to judge, with no fixed numeric cutoff and no automatic model change. Step 5450 was not reached. At the two validations that ran, the fraction of proposed slots above 0.5 was 0.1307 at step 5350 (normal proposed F1 0.0042, raw-gate F1 0.0178) and 0.4210 at step 5400 (normal proposed F1 0.0356, raw-gate F1 0.0574), which does not indicate a collapse. The normal proposed F1 alone does not show this: at step 5300 it was 0 while 16 positive slots were emitted, all of them unscored. Before that change, the cause of the invalid probabilities was not identified, and the serial single-worker run on the native-216 cohort also failed (document 6456857), so concurrency is not established as the cause | M10 |
| `long_documents` | `T∈{4096, 4097, 10000}`: each position owned exactly once, ties to the earlier window; window boundary rules of D5 (attention limits, per-window relays, GDN-2 resets, wavelet/Lngram edges); entities and evidence crossing window overlaps map to original byte offsets; no span or relation duplicated by window overlap; global reads cover all positions (D5) | M11 |
| `output_grounding` | offsets refer to the original UTF-8 source; no generated surface strings (§9, §15.2) | M1, M12 |
| `cli_end_to_end` | raw bytes to §9 JSON in both modes, mixed scripts, long input; an empty source returns the invalid-input error (§4.1.2, §11.11) | M12 |
| `energy_rank_loss` | ranking loss values vs hand-computed cases (§8.1) | M13 |
| `exp004_*` batched energy ranking | CPU (`tests/energy_batching.rs`, 3 tests): one `energy_training_losses` call per physical mode matches independent `f64` per-document energies, gradients and finite differences with unknown and padded rows masked and the RNG continued exactly; a batch with only unknown documents gives a constant zero loss with no energy parameter gradients and no RNG draws; categorical energies reuse the cached local scores when the final topology changes (`exp004_batched_energy_matches_independent_document_values_gradients_and_rng`, `exp004_batched_energy_unknown_only_is_constant_zero_without_parameter_gradients_or_rng_draws`, `exp004_projected_categorical_energy_reuses_local_scores_with_changed_final_topology`; `docs/references/guidance.md`) | M10, M13 |
| `constraints` | hard rules always hold on declared tractable components; declared exceptions and uncertain-type cases are not excluded; dense components report the fallback status (§7.2, §11.10) | M13 |
| `relay_budget_ablation` | A15–A18 runs record wall-clock, parameter count, peak memory (§8.2), multilingual F1, distant-evidence recall and calibration at equal train tokens and seeds (correction §6 test 12, spec §10) | M14 |
| `bf16_tolerance` | every module and both custom kernels in BF16 (FP32 sensitive ops) vs the FP32 path and the `f64` oracles under a recorded BF16 tolerance; overflow checks on GDN-2 state and attention logits (D1, EXP-001) | M15 |

## 8. GPU-specific engineering notes

### 8.1 Numerical comparison rules
- Elementwise pass condition `|x − ref| ≤ atol + rtol·|ref|`, with `ref` the CPU `f64` oracle. FP32 defaults:
  `rtol = 1e-4`, `atol = 1e-5·max(rms(ref), s₀)`, where `s₀ > 0` is the test's declared scale for that quantity
  (default: its rms on the test's non-degenerate fixture), so `atol > 0` even when `ref` is all zero. A test may
  change the defaults only with a recorded reason based on the error of a plain FP32 tensor-op version of the same
  computation against the same `f64` oracle. Elements the design defines as exactly zero (padded rows, gradients
  of masked positions) must be exactly 0.
- Every comparison reports max absolute error; max relative error over elements with `|ref| > atol`, or "none:
  all `|ref| ≤ atol`" when no element qualifies; and the p50/p99 of `|x − ref| / (atol + rtol·|ref|)` (denominator
  always positive).
- **Differentiable paths.** The `f64` oracle's analytic gradient is checked by central differences in `f64` along
  ≥8 random unit directions `v`: pass if `|⟨∇f, v⟩ − d| ≤ 1e-7·max(‖∇f‖₂, g₀) + 1e-6·|d|` with
  `d = (f(x+hv) − f(x−hv)) / 2h`, `h = 1e-6·max(rms(x), 1)`. `g₀ > 0` is the test's declared derivative scale
  (default: `‖∇f‖₂` at the test's non-degenerate fixture, the same fixture that sets `s₀`), so a correct gradient
  at a stationary point (e.g. `f = x² + x³` at `x = 0`: `d ≈ 1e-12`) passes, and a near-zero directional
  derivative cannot fail on relative error alone. Inputs are drawn away from points where the function is not
  differentiable (e.g. clamp edges). GPU gradients are then compared with the oracle gradients under the
  elementwise rule.
- **Discrete paths** (Lngram bits and addresses, any hard threshold). Finite differences are not used through
  them: the true derivative there is zero or undefined, while the G5 surrogate is intentionally nonzero. The GPU
  surrogate gradient is compared under the elementwise rule with an independent `f64` implementation of the
  surrogate written from the G5 reference note (and with the official implementation's output on a fixture if
  G5 finds a runnable release). The surrogate is never altered to pass a finite-difference check.

### 8.2 Measuring time and memory
- **Time:** wall clock between `device.sync()` calls (`burn-tensor-0.22.0/src/device.rs:619`); 3 discarded warm
  passes, then 20 timed; median and p10/p90 reported; first pass reported separately.
- **Required bytes:** computed from shapes for every retained input, saved output and scratch buffer of an op;
  this is the number the linear-in-`T` criteria use.
- **Allocation log (custom ops).** Each custom op's `CubeBackend` code creates every buffer through one helper of
  ours that, under a test feature, records op, buffer name, axis names, shape and bytes. It is the only view of a
  custom op's internals: fusion sees a custom op as one node with its declared inputs and outputs
  (`burn-ir-0.22.0/src/operation.rs:31–45`, `burn-fusion-0.22.0/src/custom.rs:1–7`). Kernel source review
  (M4, M4b, M7) confirms that every allocation goes through the helper, that no buffer has two full-length token
  axes, and that no loop traverses keys beyond the radius-limited window of its queries plus, at stages 6 and 11,
  the 16 relay keys of the query's document (for documents of ≤129 tokens that window is the whole document,
  which is correct). `[Bq,Bk]` tiles are allowed; attention work per head is about `T·(Bq + 256 + Bk)·64`
  multiply-adds (plus `T·16·64` for the relay tile) and storage is linear in `T`.
- **Observed shapes.** A `burn::backend::fusion::observer::FusionObserver` installed with `FusionObservation::new`
  sees every operation registered with fusion, forward and backward, with its input/output shapes
  (`burn-fusion-0.22.0/src/observer.rs:42–56,95`; `OperationIr::nodes`, `burn-ir-0.22.0/src/operation.rs:2209`).
  Procedure: `sync`, install, run only the implementation under test (oracles run outside this window), `sync`,
  drop (`observer.rs:69–73`). Checks identify an axis by a size no other axis of the test configuration has
  (`T=777`, `V=4099`), never by sizes that can coincide (e.g. `T=1`). The observer is process-wide, so these
  tests run in their own test binary or with `--test-threads=1`.
- **Logical live-bytes peak** (a model on the registration timeline, separate from the device numbers). Walking
  the observed operations in registration order, each tensor is counted once by tensor id: tensors that exist
  before the observation window (parameters, optimizer state, inputs) are a constant computed from their shapes;
  an operation adds its outputs' bytes when registered and removes an input at its last use (`OperationIr::Drop`,
  `burn-ir-0.22.0/src/operation.rs:137`, or a `ReadWrite` use, `burn-ir-0.22.0/src/tensor.rs:19–26`). Custom ops
  additionally add only the **scratch** part of their required-bytes breakdown while they run (retained inputs and
  saved outputs are already counted as tensors), validated against the allocation log. `ReadWrite` only marks the
  tensor as consumable; in-place reuse is not assumed. Execution order, allocator padding and fusion that never
  materializes intermediates are not modeled.
- **Driver-resident sampled peak** (reported as the spec §10 "peak device memory"). The GPU is bound to i915
  (`/sys/class/drm/card1/device/driver` → `i915`, though `xe` is also loaded). A background thread reads, every
  1 ms during the measured passes, `/proc/self/fdinfo/<fd>` for every fd of this process that points to
  `/dev/dri/*`, keeps one entry per `drm-client-id` (Mesa opens its own render-node fd), and sums each of
  `drm-resident-*` and `drm-total-*` over memory regions (`system0`, `stolen-local0` on this machine). The run's
  peak is the maximum resident sample (total reported alongside). It covers every buffer object the driver
  attributes to this process's DRM clients (tensor buffers, wgpu staging, shader, descriptor and command-buffer
  memory) but can miss a spike shorter than the sampling
  interval; the interval and sample count are reported with the number.
- **Storage buffer-byte peak** (CubeCL storage-owned buffer bytes; reported alongside). No high-water counter
  exists in the installed sources: CubeCL's storage keeps only a current byte count (`WgpuStorage.allocated`,
  `cubecl-wgpu-0.11.0/src/compute/storage.rs:157,167`; `ComputeStorage::bytes_allocated`,
  `cubecl-runtime-0.11.0/src/storage/base.rs:105`), and wgpu's `InternalCounters.hal.buffer_memory` is a current
  value (`wgpu-types-30.0.1/src/counters.rs:9–75,127`). Added in M0: a vendored copy of `cubecl-wgpu` 0.11.0
  under `vendor/cubecl-wgpu` with its normalized manifest and version kept, selected with
  `[patch.crates-io] cubecl-wgpu = { path = "vendor/cubecl-wgpu" }` and the `Cargo.lock` source updated. Its
  `WgpuStorage::alloc` / `dealloc` (`storage.rs:144–170`) update a process-wide atomic current-bytes counter
  (`buffer.size()` on both sides) and its high-water mark; a new `Drop for WgpuStorage` (the type has none,
  `storage.rs:14–22`) subtracts the buffers still in its map, so each buffer is subtracted exactly once.
  API: `device_memory() -> (current, peak)` and `reset_peak()` (peak := current). Covered: buffers of the main
  pools, the readback staging pool and the uniform pool (`cubecl-wgpu-0.11.0/src/compute/mem_manager.rs:31,76,92`),
  including page padding. Excluded: wgpu upload staging created by `Queue::write_buffer` for uniform writes
  (`compute/stream.rs:701–710,785–802`), Vulkan `requirements.size` rounding (`backend/vulkan.rs:233,270–280`),
  HAL destruction deferred until queued work finishes (the counter subtracts when CubeCL drops its entry),
  timestamp query buffers (`compute/timings.rs:230,239`) and non-buffer allocations. Exact for what it covers.
  Measurement: warm passes, `sync`, `reset_peak()` and start the sampler, measured passes, `sync`, read both peaks.
- **Per-pool report (supplementary).** `Client::memory_report(MemoryScope::Device)`
  (`cubecl-runtime-0.11.0/src/client.rs:1497`; types re-exported through `burn::cubecl`,
  `cubecl-core-0.11.0/src/lib.rs:50–53`) lists per pool its kind, usage and `pages_peak`
  (`cubecl-runtime-0.11.0/src/memory_management/base.rs:101–153`). Reported as per-pool evidence only; per-pool
  maxima are not summed into a device peak. The client comes from `Runtime::client`
  (`cubecl-runtime-0.11.0/src/runtime.rs:19`) or a `CubeTensor`'s `client` field
  (`burn-cubecl-0.22.0/src/tensor/base.rs:22`).
- **Post-step snapshots.** The same fdinfo keys read once after `sync`; labeled as snapshots. Weights and
  optimizer state are read once before the first step and reported separately.
- Benchmarks keep CubeCL's persistent autotune cache enabled (`cubecl-runtime-0.11.0/src/tune/tune_cache.rs:165–195`)
  and record whether it was loaded.

### 8.3 Other notes
- **Shared memory with the CPU.** The GPU allocates from system RAM (~26 GiB available per `free -g` when
  measured). Training logs the post-step snapshot, the driver-resident sampled peak and the storage buffer-byte
  peak per step (`reset_peak()` and sampler restart at each step start, §8.2) and picks `B×T` buckets from M8
  measurements, not estimates.
- **First-pass cost.** The first-ever pass took 26 s and later first passes ~1.4 s, which points to shader
  compilation/caching (not yet profiled). Benchmarks report the first pass separately from warm medians.
- **Kernel launch count.** Per-token loops in tensor ops (GDN-2 reference) are test oracles only; the training
  path uses the M7 kernel. Local attention uses the M4 kernel, and stages 6 and 11 its relay extension (M4b);
  other operators get kernels only if M8 profiling shows a need.
- **Fusion.** Keep `fusion` on; every custom op provides its `Fusion` implementation (§1).
- **Dtype.** D1 selects component-gated BF16 mixed precision on Spark CUDA, retaining FP32 for sensitive
  arithmetic and failed component gates. `fp32` remains available on both backends. Explicit module-boundary
  casts and independent f64 gate evidence are documented in `docs/references/precision.md`.

## 9. Commands

```sh
cargo run --release --bin gpu_probe      # device, dtype support, attention fwd+bwd smoke test, matmul throughput
cargo run --release --bin bench          # M0b / M8 measurements per §8.2
cargo test --release                      # unit + acceptance tests on the Vulkan device
```

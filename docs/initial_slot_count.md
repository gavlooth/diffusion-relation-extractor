# Let the count network choose the initial slots

Proposed design · [H188 frozen comparison](../experiments/ledger/H188-initial-slot-count.json) · [Current behavior](references/level_clock_and_stop.md)

**When a document has no slots, open the most probable number of missing
facts. Once it has slots, let the trained action network choose whether to
add more, refine the existing ones, or finish.** A slot gives the circuit
one place to predict a relation and its two arguments. It can also predict
EMPTY. Opening 19 slots does not require returning 19 facts.

For example, at checkpoint 13076 the count network favored 19 slots on
12 first calls. The action network chose one on all 12. Under this design
all 12 start with 19. On the next call the network can inspect those
predictions before deciding whether there is any reason to add another.
Revisions can still change a predicted relation or either argument pair.

## Why use the existing count network?

[H187](../experiments/results/H187-action-attribution.md) found that 57 of
60 trajectories stopped on their second call. The action network had only
two first-call comparisons among 17 action labels in 69 updates. The count
network already gets a direct target on eligible fully labelled states.
With zero slots, the number of missing facts is the entire inventory.

| Design | Evidence and expected benefit | Cost and effort |
|---|---|---|
| Give the shared action network more first-call examples | It can learn a different initial choice, but later examples still update the same ranking. Two labels give little evidence about how much sampling would suffice. | Low code effort. More initial comparisons require extra full continuations or displace later comparisons. |
| Train a separate initial action network | Removes direct sharing of ranking weights. Could learn when a count that differs from the mode improves terminal F1. The observed two comparisons still have to teach that choice. | A second full scorer adds about 1.33 million parameters at width 512, plus optimizer state, migration and supervision. Highest effort. |
| **Use the count mode while empty** | Removes the second ranking of the initial count. Both H187 resets that recovered first-call quality picked this count. Later decisions retain their trained weights. | Zero new parameters, labels or model passes. Small selector and sampler changes. Extra slots can dominate total time. |

Across 60 first calls the four saved H187 variants (current, actions,
new projections and inherited readout) had identical count modes. The
degraded selector deviated 44 times, including 32 singletons. Following
the modes would open 792 slots across the draws, up from 228. The two
resets that followed the modes agreed on every document's first-call
right, wrong and missed counts. They also changed later decisions.
H188 isolates the initial choice with the trained later policy in place.
Growth-free refinement remains an open problem. In H187 the degraded
model gained 0.00 points [0.00, 0.00] after its last opening. The action
reset gained 1.08 [−1.60, 3.77] at 157.95 seconds for full extraction.
The timing covers all calls. A wider start can raise recall while later
refinement still adds little.

## One decision per row

Use the physical slot count before opening. A training row can start at
call index zero with surviving slots. A slot holding EMPTY is still a slot.
Batch padding and the number of facts emitted so far have no vote.

Let `m` be the first maximum of the existing normalized count distribution
over zero through the remaining space. This is the learned model's best
guess under exact-count error. The terminal F1 test below measures its
value for extraction.

| State before the call | Decision | Effect |
|---|---|---|
| No slots, positive `m` | Continue with `m` | Run the clock with `m`, open the slots and run the ordinary circuit call. |
| No slots, `m = 0` | Finish with zero | Use the natural terminal path. Count and report empty exits on documents with known positives. |
| Slots exist | Joint choice of finish, refine, or add `n` | Use the current scores, legal room, tie rules and clock. Finish opens nothing. Refine continues with zero additions. |
| Last allowed call | Apply the same empty-row rule. For populated rows compare the mode against finish as today. | A positive opening at the ceiling gets forced circuit completion. Record natural and ceiling exits separately. |

The zero-mode rule removes the current option to override zero on an empty
row. An exact tie with zero also chooses zero. H187 contained no such
initial modes. Test both true empty cases and missed positives before
deployment. A genuine mode of one still opens one. The rule sets no minimum
inventory, confidence cutoff, growth multiplier or permanent total.

## Learning and implementation

1. Replace the compulsory-positive mask in `choose_opening_actions` with
   the empty-row decision. In a mixed batch compute the existing dense
   scores and select the result per row on the device. Preserve the mode
   passed to the counterfactual clock for populated finish rows. The
   executed opening on a natural finish stays zero. Use the same function
   for extraction, attached calls, ordinary rollouts and probe siblings.
2. Keep the existing count likelihood. Each fully labelled in-support
   state trains on its missing count. Retained history and the current
   frame contribute once each under the existing per-document mean.
   Partial inventories and counts outside support supply no count label.
   Keep the scoring-only resize separate from executed openings.
3. Remove the injected initial index from the action-probe candidate list.
   Keep the keyed document lottery and draw among its existing positive
   indices strictly before the machine limit. Skip an empty list. Keep
   the denoiser's exposure sampler intact, including initial exposure.
   In `ActionProbe.alternative_action`, reject rows with zero physical slots
   before considering an early finish. This applies to both the ordinary
   and parked paths. Skip a comparison that cannot run. Never resample
   it on a different document or call.
4. On populated rows keep the paired difference in final document F1
   with common sibling draws, legal projection and each action's own
   clock. Log eligible, selected, labelled, early-finish and skipped
   comparisons by call and slot count. Recheck the cost per realized
   comparison before changing the sampling rate.

This removes empty-row action ranking and its alternative training
branches. One count network, one action scorer and one clock remain.
The scorer still learns through shared document memory during replay.
Later gradients can therefore change future count estimates indirectly.
Log both the mode and executed count to distinguish that drift from a
selector override. Model tensors, AdamW state and saved loader state keep
their existing layouts. No checkpoint conversion or permanent switch is
needed. Use a separate output directory for any later training comparison.

### Verified code locations at 66a51a76

| Location | Relevant behavior |
|---|---|
| [count.py](../dre/head/count.py#L119) lines 119–147 and 202–230 | One input per document trajectory, with document and slot pools. Dense count logits extend to the widest row. Each row has its own support and log-softmax over counts. |
| [trajectory.py](../dre/head/trajectory.py#L15) lines 15–34 and [actions.py](../dre/head/actions.py#L32) lines 32–60 | Detached FP64 probabilities mask padding and normalize across counts. A dense score for each legal count combines a common continuation value and count-dependent terms. |
| [reverse.py](../dre/extract/reverse.py#L146) lines 146–186 and [rules.py](../dre/head/rules.py#L19) lines 19–38 | One decision per row precedes the clock and slot creation. Each slot contains five fields. Final completion distinguishes natural finish from the machine limit. |
| [objective.py](../dre/train/objective.py#L413) lines 413–448, 451–530 and 709–762 | The probe injects zero separately. Forward survivors can exist at call zero. Complete labels supervise count history and current state before the scoring resize. |
| [labels_clock.py](../dre/train/labels_clock.py#L196) lines 196–263 and [objective.py](../dre/train/objective.py#L307) lines 307–323 | Active and parked comparisons can use an earlier natural finish. The loss replays memory with gradient and keeps the count law detached. |

## Evidence required before changing training

**First measure cost.** Use the [H185 production shapes](../experiments/results/H185-joint-opening-actions.md)
for forward and backward timing, then replay complete updates on the
largest token, span, fact, comparison and slowest batches before any launch.
At 32 rows with 257 count choices the new selection touches 32 mode
values. Both policies already compute the full scores. Estimate negligible
extra selector time and memory. The existing model's hardest measured
update took 254.67 seconds and the largest of the five peaks was 54.95 GB.
The initial slot increase is 3.47× on the saved cohort. As planning cases,
H187 took 42.22 s and 3.32 GB for short trajectories, 63.90 s and 6.65 GB
at transfer, and 157.95 s and 28.27 GB with repeated broad openings after
the reset. These are measurements of other policies. H188 end-to-end
latency, throughput and peak memory still need measurement.

**Then isolate the change.** Replay 13076 on the same 15 documents and
four trajectory keys per document. Pool all four within each arm. The
first-call proxy from H187 is 11.55% versus 6.64% F1. Predict a gain of
several points at the last call. A first-call recovery followed by a flat
terminal result fails the proposed explanation as a sufficient repair.
Use the registered paired document test with a true-positive guard.
Report false positives, missed facts, unjudged outputs, capacity exits,
later openings, duration and memory. The full reset's 333 false positives
and 9,524 openings illustrate the risk of runaway growth. Charge any
increase against the recovered recall. The design has no guaranteed
upper limit on later growth beyond the existing machine ceiling.

**Check the diffusion contract separately.** This is an extra decoder
adaptation under [S1, S2 and D1–D11](references/soft_diffusion.md#contract).
Verify immutable source and supplied values, forward corruption and
detached feedback, revisable soft inputs, same-state training and
extraction, cross-slot dependence and exact circuit-only terminal scores.
The count decision has no role or endpoint axis. A role's two pointers
retain their joint alias, reveal and revision rules. Test populated-row
parity, empty and mixed batches, zero and tied modes, real singleton
documents, exhausted space, positive opening on the final allowed call,
and skipped active and parked comparisons. Check gradients and restore.
Report first, settled and last F1, fixed and rematched gold likelihood,
paired coverage, intervals and post-growth gain. The frozen test addresses
the decoder. A separate matched adaptation comparison is required to
judge the change to training.

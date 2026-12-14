# Refinement likelihood on the three pinned documents

## Finding

Two mechanisms must be separated. Gold can leave its first-call slot as that slot specializes in another fact. Separately, a fact can actually become unlikely throughout the document. The saved clock trajectory contains the second failure too: Ali Akbar Moradi’s birth date becomes unlikely even at its best slot.

The original reports cannot separate these mechanisms because their rematched statistic changes targets from three facts to 86. That is a measurement defect, repaired here without changing the model, extraction decisions, or the fixed-target number.

## What the numbers mean

The fixed-target number measures a gold fact at its first-call slot, with every other slot summed out. Predicted held values are removed as hard evidence, but remain inputs to the denoiser. This is not the probability of the final fact list.

All reports below use the same three Re-DocRED validation documents (34, 29 and 23 labelled facts; 86 total), cohort SHA256 `5b0d57e416269ecbe49a20f2da3dba5bf35a037a507b83a0f739027053cfa63f`, and weights from optimizer step 12400. All are proposed-entity reports: supplied mentions do not enter these likelihoods.

**Only one slot per document and trajectory opens at call 1.** There are three likelihood targets, not 86, and not many initial slots. The pooled first-call count of 12 slots includes four trajectories per document; likelihood uses trajectory zero only. The later high-birth saved states are different trajectories, identified below.

The old rematched number includes every currently assigned fact. Python also counts `None → slot` as a move. Its terminal means therefore mix the three initial targets with 83 newly assigned targets. The fixed-target mean keeps its three-fact denominator unchanged.

## Saved first and last calls

| Saved report | First → last fixed log P (3 facts) | First → last rematched log P (3 → 86 facts) | Last moved, as saved | First → last F1 |
|---|---:|---:|---:|---:|
| rust-12400.json | -0.666406 → -0.393100 | -0.666406 → -9.855554 | 0 | 0.045455 → 0.319444 |
| baseline.json | -0.666407 → -0.346345 | -0.666407 → -9.446758 | 83 | 0.045455 → 0.344371 |
| silence-LocalAttention.json | -0.665321 → -0.308645 | -0.665321 → -9.733475 | 83 | 0.022727 → 0.358621 |
| grassmann-cutover-gold.json | -0.717861 → -1.756191 | -0.717861 → -11.190684 | 84 | 0.022727 → 0.275862 |
| identity-30.json | -0.717861 → -1.756185 | -0.717861 → -11.190685 | 84 | 0.022727 → 0.275862 |
| held-value-choice-30.json | -0.717861 → -4.595952 | -0.717861 → -11.737873 | 85 | 0.022727 → 0.253165 |

The Rust row is `rustreferenceruns-work/record-zero.json`, the slot-Grassmann-zero reference, not the original production readout with 26 right and 40 wrong. The 30-block identity warm start and the earlier Grassmann cutover report agree to rounding; inserting identity blocks did not introduce another trajectory change here.

| Report | Fixed log P: last minus first | Paired document-bootstrap 95% interval |
|---|---:|---|
| Python 20-block baseline | +0.320062 | [+0.057079, +0.652735] |
| 30-block identity | −1.038324 | [−3.934897, +0.742665] |
| Learned held-value choice | −3.878091 | [−7.742708, +0.084846] |

These are real declining point estimates, but three-document intervals do not establish a population decline. F1 rises chiefly while slots are added: identity is 0.022727 → 0.275862, whereas its growth-free pair is 0.251748 → 0.275862; learned choice is 0.022727 → 0.253165, versus 0.238994 → 0.253165 without further growth.

## Where the fixed-slot decline occurs

| Document | Identity: first → last fixed log P | Initial targets changing slot | Learned choice: first → last fixed log P | Initial targets changing slot |
|---|---:|---:|---:|---:|
| Çağlar Söyüncü | −0.582101 → −4.516997 | 1 | −0.582100 → −4.558511 | 1 |
| Robert K. Huntington | −0.279613 → −0.202352 | 0 | −0.279612 → −0.194767 | 0 |
| Ali Akbar Moradi | −1.291870 → −0.549206 | 0 | −1.291871 → −9.034578 | 1 |

For Python, subtract the 33/28/22 newly assigned facts from each saved moved count. Every initial target stays at its original slot in the 20-block baseline. In the identity report, the entire negative contribution comes from Çağlar; the other two improve. With learned choice, the two declining targets are precisely the two changing slot.

Placement follows held-value agreement and then source order, not the largest circuit probability (`dre/train/targets.py:80–97,116–162`). Thus movement establishes reassignment under training’s rule, not successful recovery of the fact’s probability.

## CPU replay of the saved clock states

The source tensors, facts and pre-call states came from `~/dre-scratch/clock-and-stop/baseline-full-{0,1,2}.pt`. Each saved call was replayed independently with the matching saved build, the recorded opening decision and last-call flag, and weights `~/dre-scratch/reference/12400/weights.safetensors`. No source encoder was run. The same initially assigned fact was queried at slot zero and at the current placement; slots are zero-based.

These saved trajectories have 17, 23 and 16 calls and are **not** the original identity report’s trajectories (trajectory zero there has 17, 17 and 16 calls). They cannot repair that report’s missing fact-level scores. Their first-call log probabilities agree with its first-call values to about 0.000002; later states differ.

The first fact is date of birth (`wikidata:P569`) in each document. Ali’s slot zero later holds birthplace (`wikidata:P19`), another valid labelled fact. Calling that held value wrong without specifying the birth-date target would be misleading.

At Ali’s final saved frame:

- Birth-date log P at the original slot is −8.470242; training’s new placement is slot 1, at −8.972111.
- The best of all 50 slots is slot 13, at −6.299999. No held slot agrees with the birth-date fact.
- Even the union over all slots has probability at most `50 × exp(−6.299999) = 0.09182`, below the first-call probability `exp(−1.291872) = 0.27476`. This upper limit alone proves a genuine same-fact loss on this saved trajectory; it is not merely harmless slot movement.

### Attribution on the final saved frames

Every column queries the same gold event at slot zero. Interventions retain slot count and cached source. “No soft evidence” sets the two evidence coefficients to zero; “no soft input or evidence” removes the previous marginal input too; “no held predicted values” hides predicted discrete values in the neural input while retaining the marginal input. Supplied fields remain fixed.

| Document | Saved final frame | No soft evidence | No soft input or evidence | No held predicted values | All hidden |
|---|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | -0.415526 | -0.415682 | -0.415598 | -0.541049 | -0.713892 |
| Robert K. Huntington | -0.191126 | -0.198132 | -0.198215 | -0.288427 | -0.401144 |
| Ali Akbar Moradi | -8.470242 | -8.470558 | -8.471057 | -1.343081 | -1.426804 |

Ali gains 7.127161 log units when held predicted values are hidden, but only loses 0.000815 when all soft input/evidence is removed. Thus off-target held-state conditioning, not excessive marginal-feedback strength, carries this replay’s large suppression. This intervention hides all predicted held fields in the document; it does not isolate a single field or establish a production correction.

The trained relation input-strength ceiling is about 0.00000883; the endpoint ceiling is 0.043271. Evidence coefficients after softplus are 0.180081 and 2.354985 (`dre/head/field_query.py:125–137`; `dre/head/denoiser.py:63–68`). All five input strengths at the probed terminal slots are zero because their fields are held. Other slots can still affect the probe through cross-slot reads.

### High-birth saved states

The `~/dre-scratch/doc-memory-count/old-policy-states` files really do have 33, 30 and 33 slots after their first call, eventually 256. They are not evidence that the pinned reports opened that many at call 1. Their saved pre-call states give:

| Document | Saved call | Slots | Slot-zero log P | Current placement | Same-fact log P there |
|---|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | 33 | -0.986420 | 2 | -2.904487 |
| Çağlar Söyüncü | 16 | 256 | -0.355759 | 0 | -0.355759 |
| Robert K. Huntington | 1 | 30 | -0.234941 | 0 | -0.234941 |
| Robert K. Huntington | 21 | 256 | -0.201235 | 0 | -0.201235 |
| Ali Akbar Moradi | 1 | 33 | -0.572662 | 0 | -0.572662 |
| Ali Akbar Moradi | 24 | 256 | -0.488034 | 0 | -0.488034 |

Here slot zero is a reference position, not necessarily this trajectory’s initial assigned slot: document 0 already places the fact at slot 2 in its call-1 saved state. All six states have zero supplied fields. The call-0 states have no slots and no gold event to query.

## Assessment of the four hypotheses

| Hypothesis | Evidence and conclusion |
|---|---|
| (a) Slot movement | Supported for the original declining terms: one initial target moves in identity and two in learned choice. The “many slots at call 1” premise is false for those reports. Movement is not sufficient to explain away every loss: the saved Ali trajectory also loses likelihood at its best slot. |
| (b) Grassmann replacement | The saved 20-block baseline improves fixed log P; the attention-removed cutover declines. The mean first-call shift is only −0.051455, versus the much larger late difference. Silencing LocalAttention alone still improves −0.665321 → −0.308645. Removing both attention families and relays reproduces the identity report’s final 20 right / 39 wrong, but that saved run has gold measurement off. The evidence locates the trajectory change at the source cutover, not the identity depth expansion; it does not isolate one encoder operator’s causal contribution to late gold likelihood. |
| (c) Feedback or accepted revision | Direct soft feedback is not the main cause in the saved failing frame. In the learned-choice report, trajectory zero has **zero accepted revisions throughout both declining documents**, Çağlar and Ali; accepted replacement cannot directly explain their declines. Held fields selected during ordinary filling can still specialize a slot away from the initial target. A retry’s same-law probability increase is about its sampled released scope, not the labelled fact on a later denoiser frame (`dre/head/rules.py:80–126`); even a positive union gain is not a gold-likelihood guarantee. |
| (d) Measurement | Confirmed target-set/moved-count defect in rematching. No evidence of a wrong document normalizer, duplicate alias mass, or supplied-mention effect. Both query numerators subtract the same document condition; paired aliases are deduplicated and retain start/end pairing (`dre/circuit/queries.py:425–465`). The actual alias-union regression passes. Fixed means divide by assigned facts, not documents or slot count (`dre/extract/readout.py:603–617,737–754`). |

The learned report has 23 attempted groups and 13 acceptances across all trajectories. Its one multi-acceptance call increases union log probability by 5.868927, versus summed individual gains 5.985901; neither quantity measures a gold event. These observations exclude neither failures on other trajectories nor indirect changes to later slot inputs.

## Report repair implemented

The current diagnostic selects the gold facts that had a slot at the first or settled anchor before computing each paired placement (`dre/train/diagnostics.py`, `a82f7ba3`). A later fact outside that anchor set does not compete for slots in the rematch. The report counts missing placements, zero-probability events and moves, and computes each paired mean over the events scored at both calls.

The original repair placed the full gold set before filtering to the first-frame targets. The results below describe that earlier implementation.

The fixed-target log P, circuit normalization, alias events, F1 and all extraction decisions are unchanged. Expected original-report moved counts become 0, 1 and 2 for the Python baseline, identity and learned-choice rows, rather than 83, 84 and 85. The terminal rematched denominator becomes three, not 86; its corrected numeric means cannot be recovered from the original reports alone.

Cost: no new model pass or parameter. For these documents, terminal target queries decrease from 89 to 6 (three fixed-slot queries plus either 86 or three rematched queries); full placement and the shared condition pass remain. This is a reporting repair, not a cure for the saved Ali retention failure.

Focused DGX CPU regressions passed: the real alias-union/placement diagnostic with an added initial-unassigned target case; the likelihood-count consumer; and the evaluator’s paired first/last report. The first attempt at the evaluator test lacked the copied ontology inventory; after supplying the existing inventory it passed. Test runtimes were 2.86 s for the first two passes plus that setup failure, and 1.68 s for the successful evaluator rerun.

## One proposed model fix, not implemented

**Sample own-trajectory training targets uniformly by completed call, rather than uniformly by noise level.** Keep the forward-corrupted rows and their paper-defined noise draw unchanged. On an own row, finish the detached trajectory, retain one eligible pre-call state by uniform reservoir sampling, and run the existing supplied-only clean-fact likelihood on that state with its actual level. The same source, soft state, placement, gold inventory and loss stay; no gold value enters extraction.

This is an extra training-distribution adaptation, not a paper mechanism. Its purpose is to train recovery/retention after a slot has specialized elsewhere, rather than forcing that slot to keep its original fact. The current content objective already removes predicted hard evidence correctly (`dre/train/objective.py:425–456`); do not change that projection.

Why this change: the current target level is uniform (`dre/train/corruption.py:67–76`), and own rollout stops when it reaches that level (`dre/train/objective.py:149–189`). In the saved Ali trajectory the final pre-call level is 0.000287122: this frame receives only about 0.0287% of own targets, compared with 6.25% under uniform sampling of its 16 calls, roughly 218 times as often. This sampling mismatch is demonstrated; its responsibility for the original report’s loss is not established.

[INFERENCE] Expected effect: more clean-fact updates on late, off-target held states, improving same-fact retention and correction without making predicted fields permanent. There is no guarantee that first-slot likelihood rises when a different valid fact occupies that slot; the repaired same-target rematched statistic remains essential.

Cost estimate from the recorded clocks only: uniform-level targeting executes about 4.69, 4.57 and 4.86 detached calls on average; obtaining each complete eligible trajectory requires 16, 22 and 15. Across these three trajectories that is about **3.75× the detached rollout work**, not 3.75× an entire training update. There is still one attached content loss, no new parameters and no extraction-time cost. A reservoir retains one selected state rather than every call. Current learned clocks may have different costs; a focused cost measurement would be required before building this proposal.

## Per-call evidence

### Source files and coverage

- `identity-30.json`: `~/dre-scratch/port/dre-main-30-results/identity-30.json`.
- `held-value-choice-30.json`: `~/dre-scratch/held-value-choice/held-value-choice-30.json`.
- `rust-12400.json` is the table’s short name for `~/dre-scratch/port/rustreferenceruns-work/record-zero.json`.
- Every other report name below is under `~/dre-scratch/port/dre-port-portextraction-results/`.

Original likelihood and F1 rows exist only at the first and terminal readouts, not at every intermediate call. The intermediate pressure records contain births, kept fields and revision counts, but no gold probability or readout F1; none is invented here. “Readout call” is the maximum terminal call over the four trajectories. “Gold call” is trajectory zero’s own call, which can be earlier. The F1 column is the pooled readout, not trajectory zero’s F1. A dash means not measured or not retained.

Replay tables provide all 56 saved clock calls. They are additional saved-state diagnostics, not replacement results for the original reports.

### baseline-goldoff.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | — | — | — | — | 0.057143 |
| Çağlar Söyüncü | 21 | — | — | — | — | 0.423077 |
| Robert K. Huntington | 1 | — | — | — | — | 0.066667 |
| Robert K. Huntington | 28 | — | — | — | — | 0.125000 |
| Ali Akbar Moradi | 1 | — | — | — | — | 0.000000 |
| Ali Akbar Moradi | 21 | — | — | — | — | 0.470588 |

### baseline.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | 1 | -0.472148 / 1 | -0.472148 / 1 | 0 | 0.057143 |
| Çağlar Söyüncü | 21 | 19 | -0.221776 / 1 | -7.536380 / 34 | 33 | 0.423077 |
| Robert K. Huntington | 1 | 1 | -0.269588 / 1 | -0.269588 / 1 | 0 | 0.066667 |
| Robert K. Huntington | 28 | 19 | -0.212509 / 1 | -13.012494 / 29 | 28 | 0.125000 |
| Ali Akbar Moradi | 1 | 1 | -1.257484 / 1 | -1.257484 / 1 | 0 | 0.000000 |
| Ali Akbar Moradi | 21 | 21 | -0.604749 / 1 | -7.774866 / 23 | 22 | 0.470588 |

### grassmann-cutover-gold.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | 1 | -0.582101 / 1 | -0.582101 / 1 | 0 | 0.000000 |
| Çağlar Söyüncü | 18 | 17 | -4.517014 / 1 | -9.099973 / 34 | 34 | 0.291667 |
| Robert K. Huntington | 1 | 1 | -0.279612 / 1 | -0.279612 / 1 | 0 | 0.066667 |
| Robert K. Huntington | 22 | 17 | -0.202351 / 1 | -15.607316 / 29 | 28 | 0.166667 |
| Ali Akbar Moradi | 1 | 1 | -1.291870 / 1 | -1.291870 / 1 | 0 | 0.000000 |
| Ali Akbar Moradi | 20 | 16 | -0.549208 / 1 | -8.712503 / 23 | 22 | 0.367347 |

### held-value-choice-30.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | 1 | -0.582100 / 1 | -0.582100 / 1 | 0 | 0.000000 |
| Çağlar Söyüncü | 18 | 18 | -4.558511 / 1 | -9.136925 / 34 | 34 | 0.315789 |
| Robert K. Huntington | 1 | 1 | -0.279612 / 1 | -0.279612 / 1 | 0 | 0.066667 |
| Robert K. Huntington | 18 | 15 | -0.194767 / 1 | -17.214729 / 29 | 28 | 0.115385 |
| Ali Akbar Moradi | 1 | 1 | -1.291871 / 1 | -1.291871 / 1 | 0 | 0.000000 |
| Ali Akbar Moradi | 19 | 19 | -9.034578 / 1 | -8.677151 / 23 | 23 | 0.326531 |

### identity-30.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | 1 | -0.582101 / 1 | -0.582101 / 1 | 0 | 0.000000 |
| Çağlar Söyüncü | 18 | 17 | -4.516997 / 1 | -9.099973 / 34 | 34 | 0.291667 |
| Robert K. Huntington | 1 | 1 | -0.279613 / 1 | -0.279613 / 1 | 0 | 0.066667 |
| Robert K. Huntington | 22 | 17 | -0.202352 / 1 | -15.607316 / 29 | 28 | 0.166667 |
| Ali Akbar Moradi | 1 | 1 | -1.291870 / 1 | -1.291870 / 1 | 0 | 0.000000 |
| Ali Akbar Moradi | 20 | 16 | -0.549206 / 1 | -8.712506 / 23 | 22 | 0.367347 |

### rust-12400.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | 1 | -0.472147 / 1 | -0.472147 / 1 | 0 | 0.057143 |
| Çağlar Söyüncü | 25 | 19 | -0.193296 / 1 | -7.656287 / 34 | 0 | 0.339623 |
| Robert K. Huntington | 1 | 1 | -0.269588 / 1 | -0.269588 / 1 | 0 | 0.066667 |
| Robert K. Huntington | 26 | 16 | -0.209781 / 1 | -13.408350 / 29 | 0 | 0.125000 |
| Ali Akbar Moradi | 1 | 1 | -1.257484 / 1 | -1.257484 / 1 | 0 | 0.000000 |
| Ali Akbar Moradi | 17 | 15 | -0.776223 / 1 | -8.627031 / 23 | 0 | 0.511628 |

### silence-KronHola.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | — | — | — | — | 0.000000 |
| Çağlar Söyüncü | 21 | — | — | — | — | 0.100000 |
| Robert K. Huntington | 1 | — | — | — | — | 0.000000 |
| Robert K. Huntington | 20 | — | — | — | — | 0.000000 |
| Ali Akbar Moradi | 1 | — | — | — | — | 0.000000 |
| Ali Akbar Moradi | 25 | — | — | — | — | 0.105263 |

### silence-Lngram.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | — | — | — | — | 0.000000 |
| Çağlar Söyüncü | 22 | — | — | — | — | 0.372881 |
| Robert K. Huntington | 1 | — | — | — | — | 0.066667 |
| Robert K. Huntington | 25 | — | — | — | — | 0.095238 |
| Ali Akbar Moradi | 1 | — | — | — | — | 0.000000 |
| Ali Akbar Moradi | 24 | — | — | — | — | 0.415094 |

### silence-LocalAttention.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | 1 | -0.493709 / 1 | -0.493709 / 1 | 0 | 0.000000 |
| Çağlar Söyüncü | 20 | 17 | -0.200917 / 1 | -7.428661 / 34 | 33 | 0.428571 |
| Robert K. Huntington | 1 | 1 | -0.263926 / 1 | -0.263926 / 1 | 0 | 0.066667 |
| Robert K. Huntington | 21 | 21 | -0.206971 / 1 | -14.145891 / 29 | 28 | 0.139535 |
| Ali Akbar Moradi | 1 | 1 | -1.238329 / 1 | -1.238329 / 1 | 0 | 0.000000 |
| Ali Akbar Moradi | 15 | 14 | -0.518046 / 1 | -7.577109 / 23 | 22 | 0.478261 |

### silence-LocalGlobalRelaySparse.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | — | — | — | — | 0.057143 |
| Çağlar Söyüncü | 19 | — | — | — | — | 0.301887 |
| Robert K. Huntington | 1 | — | — | — | — | 0.066667 |
| Robert K. Huntington | 49 | — | — | — | — | 0.083333 |
| Ali Akbar Moradi | 1 | — | — | — | — | 0.083333 |
| Ali Akbar Moradi | 17 | — | — | — | — | 0.418605 |

### silence-SwiGlu.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | — | — | — | — | 0.000000 |
| Çağlar Söyüncü | 74 | — | — | — | — | 0.105263 |
| Robert K. Huntington | 1 | — | — | — | — | 0.000000 |
| Robert K. Huntington | 18 | — | — | — | — | 0.000000 |
| Ali Akbar Moradi | 1 | — | — | — | — | 0.000000 |
| Ali Akbar Moradi | 20 | — | — | — | — | 0.000000 |

### silence-Wavelet.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | — | — | — | — | 0.057143 |
| Çağlar Söyüncü | 18 | — | — | — | — | 0.186047 |
| Robert K. Huntington | 1 | — | — | — | — | 0.066667 |
| Robert K. Huntington | 15 | — | — | — | — | 0.177778 |
| Ali Akbar Moradi | 1 | — | — | — | — | 0.000000 |
| Ali Akbar Moradi | 19 | — | — | — | — | 0.536585 |

### silence-both-attention-no-relays.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | — | — | — | — | 0.000000 |
| Çağlar Söyüncü | 18 | — | — | — | — | 0.291667 |
| Robert K. Huntington | 1 | — | — | — | — | 0.066667 |
| Robert K. Huntington | 22 | — | — | — | — | 0.166667 |
| Ali Akbar Moradi | 1 | — | — | — | — | 0.000000 |
| Ali Akbar Moradi | 20 | — | — | — | — | 0.367347 |

### silence-both-attention.json

| Document | Readout call | Gold call (trajectory 0) | Fixed log P / facts | Saved rematched log P / facts | Saved moved | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çağlar Söyüncü | 1 | — | — | — | — | 0.000000 |
| Çağlar Söyüncü | 19 | — | — | — | — | 0.326531 |
| Robert K. Huntington | 1 | — | — | — | — | 0.066667 |
| Robert K. Huntington | 28 | — | — | — | — | 0.163265 |
| Ali Akbar Moradi | 1 | — | — | — | — | 0.000000 |
| Ali Akbar Moradi | 17 | — | — | — | — | 0.304348 |


### Saved clock trajectory 0

| Call | Slots | First-slot log P | Same-fact rematched log P | Current slot | First-slot log P(EMPTY) | Accepted revision |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | -0.582100 | -0.582100 | 0 | -8.419454 | 0 |
| 2 | 3 | -0.220329 | -0.220329 | 0 | -2.387702 | 1 |
| 3 | 7 | -0.275900 | -0.275900 | 0 | -2.111518 | 0 |
| 4 | 15 | -0.302481 | -0.302481 | 0 | -1.940533 | 1 |
| 5 | 31 | -0.446708 | -0.446708 | 0 | -1.429296 | 0 |
| 6 | 40 | -0.471923 | -0.471923 | 0 | -1.376508 | 1 |
| 7 | 46 | -0.469057 | -0.469057 | 0 | -1.360953 | 1 |
| 8 | 47 | -0.448616 | -0.448616 | 0 | -1.414188 | 1 |
| 9 | 49 | -0.441005 | -0.441005 | 0 | -1.450670 | 1 |
| 10 | 49 | -0.420817 | -0.420817 | 0 | -1.521582 | 1 |
| 11 | 49 | -0.399104 | -0.399104 | 0 | -1.585224 | 1 |
| 12 | 49 | -0.396582 | -0.396582 | 0 | -1.594241 | 1 |
| 13 | 49 | -0.394723 | -0.394723 | 0 | -1.605865 | 0 |
| 14 | 49 | -0.393307 | -0.393307 | 0 | -1.616162 | 1 |
| 15 | 49 | -0.402697 | -0.402697 | 0 | -1.581764 | 1 |
| 16 | 49 | -0.402690 | -0.402690 | 0 | -1.581784 | 0 |
| 17 | 49 | -0.415526 | -0.415526 | 0 | -1.556570 | 1 |

### Saved clock trajectory 1

| Call | Slots | First-slot log P | Same-fact rematched log P | Current slot | First-slot log P(EMPTY) | Accepted revision |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | -0.279612 | -0.279612 | 0 | -12.767838 | 0 |
| 2 | 3 | -0.162979 | -0.162979 | 0 | -6.865706 | 0 |
| 3 | 7 | -0.164545 | -0.164545 | 0 | -6.937459 | 0 |
| 4 | 15 | -0.179100 | -0.179100 | 0 | -5.322114 | 0 |
| 5 | 29 | -0.189704 | -0.189704 | 0 | -4.377220 | 0 |
| 6 | 36 | -0.196225 | -0.196225 | 0 | -4.251534 | 0 |
| 7 | 41 | -0.193913 | -0.193913 | 0 | -4.550407 | 1 |
| 8 | 43 | -0.187335 | -0.187335 | 0 | -5.148404 | 1 |
| 9 | 45 | -0.190405 | -0.190405 | 0 | -5.127010 | 1 |
| 10 | 46 | -0.193148 | -0.193148 | 0 | -5.122947 | 1 |
| 11 | 46 | -0.192802 | -0.192802 | 0 | -5.197329 | 1 |
| 12 | 46 | -0.195122 | -0.195122 | 0 | -5.136477 | 1 |
| 13 | 46 | -0.193210 | -0.193210 | 0 | -5.250531 | 0 |
| 14 | 46 | -0.194223 | -0.194223 | 0 | -5.192444 | 1 |
| 15 | 46 | -0.194669 | -0.194669 | 0 | -5.257696 | 1 |
| 16 | 46 | -0.196141 | -0.196141 | 0 | -5.197651 | 1 |
| 17 | 46 | -0.189733 | -0.189733 | 0 | -5.277880 | 0 |
| 18 | 46 | -0.190925 | -0.190925 | 0 | -5.259507 | 0 |
| 19 | 46 | -0.192417 | -0.192417 | 0 | -5.211558 | 1 |
| 20 | 46 | -0.191542 | -0.191542 | 0 | -5.261959 | 1 |
| 21 | 46 | -0.190499 | -0.190499 | 0 | -5.329085 | 1 |
| 22 | 46 | -0.190495 | -0.190495 | 0 | -5.329009 | 0 |
| 23 | 46 | -0.191126 | -0.191126 | 0 | -5.331797 | 1 |

### Saved clock trajectory 2

| Call | Slots | First-slot log P | Same-fact rematched log P | Current slot | First-slot log P(EMPTY) | Accepted revision |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | -1.291872 | -1.291872 | 0 | -5.675269 | 0 |
| 2 | 3 | -1.604373 | -2.579850 | 1 | -2.131571 | 1 |
| 3 | 6 | -13.418128 | -3.843822 | 2 | -2.078085 | 1 |
| 4 | 13 | -11.271265 | -5.230724 | 3 | -0.749442 | 1 |
| 5 | 27 | -10.166580 | -5.072016 | 5 | -0.609551 | 0 |
| 6 | 38 | -9.459524 | -8.105655 | 17 | -0.533680 | 1 |
| 7 | 43 | -9.618407 | -10.213916 | 31 | -0.563138 | 1 |
| 8 | 47 | -9.298346 | -10.575587 | 31 | -0.542831 | 1 |
| 9 | 49 | -9.216800 | -10.515094 | 31 | -0.513071 | 1 |
| 10 | 50 | -8.751642 | -9.528643 | 31 | -0.550453 | 0 |
| 11 | 50 | -8.269147 | -9.445765 | 49 | -0.565775 | 1 |
| 12 | 50 | -8.459060 | -9.033284 | 1 | -0.561018 | 1 |
| 13 | 50 | -8.469736 | -9.008180 | 1 | -0.559898 | 1 |
| 14 | 50 | -8.454454 | -9.012078 | 1 | -0.565529 | 1 |
| 15 | 50 | -8.399874 | -8.927078 | 1 | -0.578401 | 0 |
| 16 | 50 | -8.470242 | -8.972111 | 1 | -0.571881 | 1 |

## Scope and reproducibility

All replay work used DGX CPU with `CUDA_VISIBLE_DEVICES=`, two OpenMP/PyTorch threads, `MemoryMax=20G` and `MemorySwapMax=0`. The clock/feedback replay completed in 209.95 s after loading; the final-slot scan was a separate 19.34 s command including process startup and loading. These are offline diagnostic costs, not training or extraction benchmarks. Replays use the saved code in `~/dre-scratch/clock-and-stop`, not the live training checkout.

No training, fresh extraction trajectory, GPU call, source encoding, paired comparison, ledger entry or launch note was made. Nothing under `~/dre-scratch/experiments/` was read or changed. The live run and its GPU lock were untouched. No model or sampling change from the proposal was implemented.

The original reports do not retain the fact-level rematched probabilities needed to reconstruct their corrected means. The clock and high-birth states belong to different trajectories. Consequently, the exact share of the original fixed-slot fall recovered at its new slot remains unmeasured; movement counts alone are not substituted for that missing evidence.

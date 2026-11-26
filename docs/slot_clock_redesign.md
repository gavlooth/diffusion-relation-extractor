# The decoder's clock: redesign

Branch `slots-born`, 2026-11-26. Registered as H109; nothing here is built yet.
Binding: `docs/references/soft_diffusion.md` (S1, S2, D1–D10), `docs/slots_born_design.md` §1, AGENTS.md (faithful first; no hand-set numbers; 20-minute tests).

## 1. The structure that forces the pathology

The reverse process has one level t. Today it is a label that decisions advance, and nothing that has been revealed moves it:

- `slot_born.rs:151-152`: an opening call sets t′ = t·(1 − openings/μ), where μ is the count law's mean.
- `slot_born.rs:154` (last opening) and `:158` (Continue): t′ = t/2.
- `extract.rs:905` and `reverse.rs:126-212`: the next call runs at t′ whatever the call revealed. Marks are drawn at the forward rate (t − t′)/t (`reverse.rs:148-152`). Then a marked proposal outranks a revealed field and re-masks it (`:176-193`). The dependence check then commits only the candidates with δ < threshold, or only the lowest-δ one (`:204-210`).

So births and the level follow the plan, while reveals follow what the decoder actually commits. The forward process ties all three to one t through each fact's τ (`slots_born_design.md:36-40`); the decoder unties them.

Measured consequences (H107 looks and H108 replay, candidate arm, final-A):

| Quantity | Value |
|---|---|
| Recorded level at the stop | about 0.03 (40 trajectories) |
| Terminal slots fully hidden at the stop | 66% (795 slots, six documents) |
| Hidden fields marked per call / marked held back / revealed | 31.7% / 58.4% / 8.9% |
| Fields re-masked per call | 9.2 |
| Level at calls 5–9 | 0.006–0.062 |
| Distinct trusted facts still missing there | trusted count or one less (18 crossings) |
| Level-conditioned count law (H108) on that level | zero cut on 20 of 40 trajectories: false completion |
| Stops | every one by the futility rule; U ≥ 3.4 at every decision, 43–155 at the H108 crossings |
| Dependence threshold off (1e9) | hidden fields vanish, but lists grow to 85–112 slots (Tartu) and stops are still futility stops |

The level falls about eightfold faster than the state, so any law that reads it says "late" about states that are early.

## 2. Constraints a fix must keep

- **D5 and the design note:** the level only decreases (`slots_born_design.md:33`).
- **D2:** a predicted field may be re-masked. A level read directly from the realised state would rise after a re-mask, and after newborn slots arrive with every field hidden. That breaks the first constraint.
- **The state is a sample:** its hidden share is one draw (independent τ per fact, the dependence deferral, a few slots), not the forward expectation.
- **Decoder slots are not forward slots:** the forward state holds surviving facts only. The decoder also holds slots it opened that are EMPTY, likely EMPTY, wrong or duplicates.

Inverting the hidden share and using the result as the level fails the first two constraints. The design below instead keeps a carried level and lets the state cap how far it may fall.

## 3. The design: a working level that falls only as far as the state supports

State per trajectory: the **working level** w (carried, never rises) and the **birth level** b (the lowest level whose births have been made; b ≤ w). Both start at 1.

**3.1 Supported level s(state), computed after every call.** This is the posterior mean of t under the forward process, given which fields of the present slots are revealed.

- Under §1, a fact has τ ~ U(0,1). It is present at level t iff t ≤ τ, and each of its fields is hidden with probability t/τ independently.
- A decoder slot j was born at level b_j (`TrajectoryState::birth_levels`, `reverse.rs:40, 61-68`; 1 for slots present from the start). Its fact's τ therefore lies in (t, b_j].
- Given presence, its field pattern (H_j hidden of the F_j unsupplied, unclosed fields) has likelihood
  ℓ_j(t) = (b_j − t)⁻¹ ∫_t^{b_j} (t/τ)^{H_j} (1 − t/τ)^{F_j − H_j} dτ, for 0 < t < b_j.
  With u = t/τ this is t·(b_j − t)⁻¹ ∫_{t/b_j}^{1} u^{H_j − 2} (1 − u)^{F_j − H_j} du: a finite sum of powers and at most one logarithm, exact on the host.
- Posterior: p(t | state) ∝ ∏_j ℓ_j(t)^{π_j} on 0 < t < min_j b_j, under the uniform prior on t (S2: t ~ U(0,1) in training).
  - π_j = 1 if slot j's relation is revealed and not EMPTY.
  - π_j = 0 if it is revealed EMPTY (a closed slot is not a forward fact).
  - π_j = 1 − P(EMPTY) from the circuit's pre-opening pass if the relation is still hidden (D8: the circuit decides presence).
- s = E[t | state]. The posterior mean is the Bayes estimate under squared error. It stays defined when the pattern carries little information: with one slot, the posterior is wide and the mean sits near the middle of the allowed range, not at an endpoint. That is what one sample supports.
- No count evidence enters s: the number of present slots is the count law's business, and counting decoder slots as survivors would let openings raise the level (§5).
- Because t < min_j b_j and the newest slots were born at the current w, s ≤ w whenever a call has opened slots. A fully hidden newborn is evidence of a level just below its birth level, not of an early document.

**3.2 Working level update.** After the call's joint draw and commits, the call planned t′ (unchanged opening rule, below). The new working level is

  w ← min(w, max(t′, s(state after the call))).

- If the state revealed what the plan expected (s ≤ t′), w falls to the plan.
- If reveals were deferred or re-masked (s > t′), w falls only to s, or not at all.
- w never rises (D5 and the design note), whatever a re-mask does to s (D2).
- The gap s − t′ is the work the call did not do.

**3.3 Births throttled by the birth level.** The opening rule (`slot_born.rs:97-163`) still decides c*, the openings and t′ from the count law at w. Births are made only for the part of the planned interval that lies below b:

- if t′ < b: open the planned openings and set b ← t′;
- else: open nothing.

After a stalled call, w and the law are unchanged, the next plan reproduces t′ ≥ b, and nothing new is born until w catches up. This removes the runaway: openings cannot outpace the work.

**3.4 Reveal marks** keep the forward rate (w − t′)/w (`reverse.rs:148-152`, with the working level for t). A stalled call marks the same share again, so deferred fields are offered again.

**3.5 The count law's baseline** becomes H108's posterior of the missing count under the forward deletion process, NegBin(k + n, w·μ0/(k + μ0)). Its algebra was verified in `experiments/tools/h108/reference.mjs` and H108 (a1). It is now fed a level tied to revealed work. The learned residual stays on top, reset to zero for any fixed-checkpoint look, as in H108.

**3.6 The stop, the futility rule, the call cap.** These are unchanged:

- The natural stop still needs c* = 0 and U < 1/2 at w.
- The futility rule stays as a net, and every stop is reported by kind.
- The call cap C stays a cost ceiling.

## 4. What it deletes and adds

| | Before | After |
|---|---|---|
| Carried level | t, set to the plan t′ every call | w, set to min(w, max(t′, s)) |
| Supported level | none | s(state), the posterior mean above (one function, host) |
| Birth level | none | b, throttles births |
| Count law baseline | level-blind p_H062(C = n̂ + m) | NegBin(k + n, w·q), H108 |
| Births | the planned openings, every call | the planned openings only when t′ < b |
| Reveal share | (t − t′)/t | (w − t′)/w |
| Opening rule (c*, openings, t′) | slot_born.rs:97-163 | unchanged |
| Stop: c* = 0 and U < 1/2 | yes | unchanged |
| Futility rule | stop mechanism | kept as a net, reported |
| Call cap C | ceiling | unchanged |

Parts that decide the trajectory's progress: four before (the carried level, the level update, the level-blind baseline, births = openings), five after (w, s, b, the update, the throttled births).

- **Deleted:** "the planned level becomes the next level" (the assignment from slot_born.rs:151-158 through slot_birth_plan to the next call); the level-blind baseline (`triplet_head.rs:411, 432` and its traces, as H108 registered); births made unconditionally from the planned openings.
- **Added:** s(state), b, the update rule.
- **Constants:** none. Each new quantity is derived from the forward process, the birth levels already stored and the circuit's EMPTY marginals.

## 5. Answers to the hard questions

- **(i) Slots that are not facts.**
  - Revealed-EMPTY slots are excluded (π = 0).
  - Hidden-relation slots enter by the circuit's presence probability, as an exponent on their likelihood. This is a decoder plug-in, not Bayesian conditioning, as in H108's n.
  - Wrong and duplicate filled slots count as facts: the decoder cannot tell them from right ones. If the decoder reveals the fields of wrong facts, s falls and w with it. That is the model's error showing, not the clock running ahead.
  - The count evidence (how many slots) is kept out of s. Otherwise opening slots would raise s, which raises the count law's missing mean (k + n)ρ/(1 − ρ), which opens more slots: a feedback loop.
- **(ii) What plans the next level.**
  - The unchanged opening rule plans t′. Its two factors (doubling, then halving) were chosen in the toy, not derived (`slots_born_design.md`, clocks table). That defect predates this design and is not addressed here.
  - The plan no longer becomes the level; it only bounds how far w may fall in one call and sets the reveal share and the births.
  - C stays the cost ceiling; no new constant is introduced.
- **(iii) Re-masking (D2).**
  - A re-mask raises s; w does not rise.
  - Re-masking then only stalls w and births until the field is revealed again. That is stable: w is monotone and never below 0, and s is a function of the state.
- **(iv) Progress and termination.**
  - w falls only when the revealed pattern supports it. The deferral fallback commits at least one field per call, but the same call may re-mask fields through the ranked competition (`reverse.rs:176-193`), so net progress per call can be zero.
  - This design therefore guarantees no faster termination. The worst case is unchanged: a trajectory runs to the futility net, or to the call cap C (320 operational) with its final joint draw.
  - What changes: the clock can no longer report completion that has not happened, and births can no longer outpace reveals.
  - If H107's reveal rates hold (8.9% of hidden fields revealed per call, 9.2 re-masked), many trajectories will stall and end by futility. That would show the binding defect is the reveal rule (the deferral and the re-mask competition), not the clock. That rule stays out of scope here.
- **(v) Training (D5, D6).**
  - Exposure runs own rows from the empty state until the clock crosses the row's sampled level (`production_triplet.rs:604-621`). With w the same rule holds, but a stalled w means more exposure calls before the crossing, within max_calls (cost, not correctness).
  - The opening rule, s, b and the update are one shared function in training exposure and extraction, so D6 holds.
  - The count target (distinct reference facts not represented) is unchanged. The count term's baseline reads w on own states and the drawn t on forward states, where w = t because no plan runs.
  - A trained statement needs exposure trajectories regenerated under this clock, which is outside the registered look.
- **(vi) Contract and adaptation.**
  - D5: the level only decreases. Kept, and the level now waits for the reverse steps' work.
  - D2: re-masking. Kept; it stalls the clock instead of breaking monotonicity.
  - D6: shared rule. Kept.
  - D8: the circuit's EMPTY marginals decide presence weights; the output is still the circuit's.
  - D1, D3, D4, D7, D9 and D10: unchanged.
  - No property is weakened.
  - This is a necessary adaptation: the forward process has no decoder-opened slots and no deferred reveals, and the task's unknown set size forces both. No MLP is added: every quantity is derived.

## 6. What would break it

- **The presence plug-in.** Weighting hidden-relation slots by π can bias s if the circuit's EMPTY marginals are miscalibrated. With 58–62% of slots EMPTY in the looks this matters.
- **Small samples.** At n = 1 the posterior is wide; s may hold w above the plan for a call or two. The (a1) test measures the spread at n = 1, 5 and 30.
- **The reveal deficit.** If the decoder keeps most fields hidden, w stays high and the count law keeps saying facts are missing, honestly. Trajectories then end by futility, and calls may rise. This design exposes that defect; it does not fix it.
- **Revealed wrong facts.** w falls while trusted facts are missing, because the model filled slots wrongly; the guardrails read terminal trusted missing.
- **Intermediate states are not logged.** Saved H107 logs carry per-slot field status only at each trajectory's terminal call (terminal_slot lines), not at intermediate calls. A replay of intermediate states therefore needs a logging-only addition, registered with tier (c).

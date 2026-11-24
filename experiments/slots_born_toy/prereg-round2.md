# Slots born during the diffusion: toy round 2. Written before running.

2026-11-24, before round 2's `check.ts` exists. Round 1 (`prereg.md`, `outcomes.md`) tested the rules of 3f4bc42. Round 2 tests the rules after the Astra review of 3f4bc42 (agent://SlotsCloseAstraReview) as adopted by Main, items 1–7. CPU, Bun. Exact sums where the clock does not depend on the state; otherwise Monte Carlo with a fixed seed, the same documents and random streams for every rule (paired), mean and standard error (SE) reported. Nothing is tuned after the run.

## Rules under test

- **Creation law.** As in round 1: the exact posterior q(m | n, t) of a belief about F, where n is the number of slots holding a distinct fact (the law reads contents). Beliefs:
  - prior-only: E's prior, negative binomial, mean 27.8, size 3 (as round 1);
  - reading: NB(mean = the document's true F, size 4). ASSUMED: a law that has read the document, centred, with a spread about that of H062's fitted law (prior RPS 7.12);
  - exact: F known;
  - Poisson(F): the tightest law the negative binomial family can express with the right mean (item 7).
- **F\*.** The largest expected F1 over lists "the n kept facts plus the first j newborns", where newborn j holds a fact if and only if m ≥ j. The F1 of an empty list on a document with no facts is 1.
- **Opening cut (item 1).** c\* = the number of j ≥ 1 with q(m ≥ j) > F\*/2. Opening is due if c\* ≥ 1.
- **Content change U (item 5).** The expected number of field values a second joint draw would change. The toy has no content, so U = 0, except in (d): a live duplicate counts 1/2, since it turns EMPTY with probability 1/2 at each call.
- **One call at level t:**
  - if opening is not due and U < 1/2: final call, nothing opened, the document stops;
  - else, if this is call C (the cost ceiling) or the clock gives t′ = 0: final call, open c\* slots;
  - else draw b ~ Σ_m q(m) Bin(b; m, β), with β = 1 − t′/t, when opening is due, and b = 0 otherwise.
- **Removal (item 3).** A newborn that finds no fact (spare), or a duplicate that turned EMPTY, stays a slot holding a revealed EMPTY. It costs one slot in every later call and is never dropped.
- **Clocks (item 5), with ceiling C = 12 unless stated:**
  - K1, uniform: t′ = t − 1/C (round 1; C sets the rates). Reference only;
  - K½, halving: t′ = t/2;
  - K2, doubling: t′ = t·(1 − min(1, (n + 1)/μ)), μ = E_q[m], when opening is due; t/2 otherwise.
- **Opening variants:**
  - O1, the rules above;
  - O2, the final call draws b ~ q(m) instead of opening c\*;
  - O3, intermediate calls open round(βμ) instead of drawing;
  - OLD, round 1's rules: uniform clock, gate μ ≥ 1/2, births drawn, spare dropped after its birth call, stop when not due and nothing changed.
- **Measured per document:** calls, slot-calls (slots processed, summed over calls, newborns included), facts lost (true facts never born), spare slots, ceiling hits, and the share of covered facts born at a final call (those get a single joint draw).

## Questions and outcomes, written beforehand

**(g) Newborn reveal in the birth call (item 2).** A fact present at level 0.5: the share of its fields still hidden there, under the forward process (ln 2 = 0.6931) and under the reverse with the old rule (reveal with (t − t′)/t) and with the τ-draw (τ ~ U(t′, t), hidden with t′/τ). Grids: uniform C = 12 and C = 48, and halving. Item 2 is wrong if the τ-draw differs from ln 2 by more than 1e-12 on any grid.

**(a) Exactness under the new clocks.**
- (a1) The plain reverse (draws at every call, the final call draws from q, no cut, no stop) on the halving grid, C = 12, by exact sums: fatal if the mass or the final-count total variation to the prior is off by more than 1e-9.
- (a1′) The same with K2 (its level depends on the state), by Monte Carlo: fatal if the total variation between the final count and the prior exceeds the largest of 20 replicates of the same number of direct draws from the prior, or the mean is more than 3 SE from the prior mean.

**(h) Low pressure.** Documents from Poisson(0.49) (P(at least one fact) = 0.39, the review's case), law = that prior. OLD against O1 with K½. Item 1 is wrong here if O1 loses at least as many facts as OLD.

**(f) Opening variants**, clock K½, E documents, prior-only and reading beliefs. O1 is kept unless O2 or O3 loses fewer facts than O1 under both beliefs by more than 2 paired SE. Item 1's "err toward opening at the last call" is wrong if O2 loses no more facts than O1 under both beliefs (within 2 paired SE). OLD is reported beside them.

**(k) Clocks**, under O1. E documents with the reading belief; and F known, F ∈ {0, 1, 2, 3, 5, 28, 100, 202}.
- A clock qualifies if its facts lost are at most K1's plus 2 paired SE, and its share of facts born at a final call is at most K1's.
- Of K½ and K2, the qualifying one with the fewest mean calls on E documents is kept.
- If neither qualifies, K1 stays, and item 5 is wrong for this toy.

**(n) The law's family (item 7).** E documents, F known against a Poisson(F) belief, O1, clocks K½ and K2. Item 7 is wrong if the Poisson belief loses no more facts than the exact one (within 2 SE).

**(c) Transfer**, under O1 with K½ and K2. The E-trained law on P documents, and P's own law; P with size 3 (as round 1) and size 1.9 (the review's fit-half value for SREDFM, calculated there, not checked here). This is a size, not a pass/fail.

**(d) Duplicates**, as round 1 with the new rules: F ∈ {5, 20}, d ∈ {0, 0.1, 0.3}, ceilings C ∈ {12, 24, 48}, clocks K½ and K2, laws L1 (counts kept slots) and L2 (counts distinct facts), both knowing F. Outcomes as round 1:
- loop (fatal): under L2, births per fact grow from C = 12 to C = 48 while coverage stays within 2 SE;
- no effect: L2's coverage equals L1's at every d > 0;
- also fatal: L2's coverage below L1's at some d.

**(t) Target-free hidden slots on partly labelled documents** (weighed, not adopted). The toy cannot test this: it has no content, and partly labelled documents carry no creation loss, so their slots never touch the creation law. They are left out of round 2, and the test belongs to a trained tier.

## What the toy leaves out

- Content: perfect except for the duplicates in (d). U is therefore zero elsewhere, and the toy cannot show what refinement calls buy.
- F\* comes from the exact law here; the readout estimates it from four trajectories (open, item noted by the review).
- Temperature 1. The law is a population optimum, not a network.

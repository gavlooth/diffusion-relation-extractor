# H055 offline tiers: the labelling chance in the partial-label event (2026-11-22)

Entry: `experiments/ledger/H055-labelling-model.json`. Raw results: `H055-labelling-model-tier0.json`, `H055-labelling-model-tier1.json`. Both ran on the remote CPU (Bun) in `/home/christos/dre-scratch/experiments/labelling-model`.

**Exploratory.** These two results were committed together with the first registration (`ce14185`) and before any review, so they are not prospective passes. After the H055Critic review the entry decides only the leave-one-out thinning test (section "Decision test" below). Corrections from that review: the tail push and placement figures are form B, while the zero expected score is form A; at π = 0.2 the toy's shared stop gradient stays negative (−0.41 against −0.51 today). The "45 of 64 relations" compares intervals with a pooled point on another denominator, and the zero rows are weighted estimates (see the entry's `critic_points_checked`).

## Tier 0: recursion against enumeration (`experiments/tools/h055/labelling-enumeration.ts`)

Toy chain: 2 states, 4 tuples, capacity 5 slots (1,365 lists), stop weights that depend on slot and state, label alternatives, one checked negative, a repeated label.

- **Exactness.** The recursion equals brute force for both forms (A: every placement counted; B: leftmost placement), for every π in {1e-6, 0.01, 0.2, 0.5, 0.9, 1} and three gate offsets. Worst relative difference: 2.2e-15.
- **Limits.**
  - At π = 1 both forms equal the exhaustive event (C = L, slot k holds A_k, END at L).
  - As π → 0, P/π^L equals today's event (form B) or the placement-weighted event (form A). The two are the same on lists that do not repeat a labelled tuple.
- **Stop gradient.** Constant hazard h, capacity 256, labelled tuple chance 0.05 per slot, two labels, d log P / d(shared stop offset):

| h | π | before the last label | after it | closed form after | boundaries crossed to the last label |
|---|---|---|---|---|---|
| 0.034 | 0 (today) | −0.83 | 0 | 0 | 24.3 |
| 0.034 | 0.05 | −0.53 | +0.59 | 0.587 | 15.6 |
| 0.034 | 0.2 | −0.26 | +0.85 | 0.850 | 7.5 |
| 0.034 | 1 | −0.07 | +0.97 | 0.966 | 2.0 |
| 0.009 | 0 (today) | −0.31 | 0 | 0 | 34.2 |
| 0.009 | 0.2 | −0.07 | +0.96 | 0.957 | 8.1 |

  Closed form of the tail push: π(1 − h)/(h + π(1 − h)). After the last label, the posterior stop chance per reached boundary is h + π(1 − h).
- **Expected score at the truth.** Observations are drawn from the toy model itself. At the true stop law, the expected stop score is 9e-13 (labelling model) against −0.196 (today's event) at π = 0.2, and −9e-12 against −0.383 at π = 0.5. The π score is about 1e-9.
- **Identifiability.** True π = 0.2. The best π for each gate offset is 0.12 at −2, 0.20 at 0 and 0.36 at +1. Along that ridge the expected log-likelihood changes by at most 0.021 nats per document, so π has to be fixed from measured data.

## Tier 1: π per source (`experiments/tools/h055/label-chance.ts`)

Data: the FullLabelling checked sample of 2026-11-19 (`/home/heefoo/dre-scratch/full-labelling/checked`; source labels from `pool-tasks/tasks.json`). It holds 230 training documents: REDFM 50 and SREDFM 180, 10 per language. On each document:
- the source's labels;
- the strong labeller's decisions on every candidate pair;
- a blinded adjudicator's verdicts on every labeller TRUE fact and on samples of FALSE and UNSURE decisions;
- the adjudicator's own listing of further facts, including facts on entities the source did not list.

π = source facts / facts of the complete list, as a ratio of sums with a document bootstrap (95%):

| source | documents | source facts per doc | complete list: labeller-confirmed | π | complete list: all on listed entities | π | complete list: with unlisted entities | π |
|---|---|---|---|---|---|---|---|---|
| REDFM | 50 | 3.36 | 12.5 | 0.27 [0.22, 0.34] | 19.3 | 0.17 [0.13, 0.24] | 21.8 | 0.15 [0.12, 0.21] |
| SREDFM | 180 | 4.06 | 22.3 | 0.18 [0.16, 0.21] | 48.9 | 0.083 [0.069, 0.099] | 56.7 | 0.072 [0.060, 0.084] |

- **Not missing at random.** By relation, 45 of 64 SREDFM relations and 4 of 14 REDFM relations have an interval that excludes the source's pooled share. Examples:
  - SREDFM: country 0.31, located in the administrative territorial entity 0.24, date of birth 0.31, country of citizenship 0.39; territory overlaps 0 of 1,081, significant place 0 of 678, part of 0.03.
  - REDFM: part of 0.07, owned by 0.45.

  So π must be set per (source, relation).
- **Position: not measured.** The adjudicator's listing was shown the source facts as known, so it holds none to compare against.
- **Data not available:**
  - The original DocRED and Re²-DocRED are not on the remote: `raw/redocred/data` has only Re-DocRED's `*_revised.json`. DocRED against Re-DocRED and Re-DocRED's own π are therefore not measured.
  - The tranche-1 export (1,580 documents) has no adjudication, so it is not used.
- **Caveats:**
  - Source facts are assumed true; they were not adjudicated.
  - The adjudicator's broad standard (document plus widely known facts) roughly halves π.
  - Ten documents per language give wide intervals per language (see the JSON).

## Decision test: which facts the source labelled (`experiments/tools/h055/thinning-loo.ts`, entry `983f699`)

Registered after the H055Critic review and committed before the run. Leave one document out on the 230 checked documents:
- **Reference list:** the source's facts plus the labeller TRUE facts the adjudicator judged true, as entity-level identities.
- **Control:** one labelling chance per source.
- **Treatment:** one chance per (source, relation), shrunk toward the source rate by the empirical-Bayes beta-binomial moment rule, with an odds offset fitted under the "at least one label" condition.
- **Fitting:** each held-out document's laws are fitted on the other documents of its source.
- **Scores:** log P(labelled subset | reference list, L), and −log P(L | reference list, L ≥ 1).

Reports: `H055-thinning-control.json`, `H055-thinning-treatment.json`. Verdicts: `H055-labelling-model.json`, from `decide.mjs`, paired canonical-document bootstrap, 2,000 resamples.

| source | documents | reference facts per doc | labelled per doc | subset log P, control → treatment | difference [95%] | count NLL difference [95%] | verdict |
|---|---|---|---|---|---|---|---|
| SREDFM | 180 (10 × 18 languages) | 22.1 | 4.06 | −8.22 → −6.00 | **+2.22 [+1.86, +2.61]** | −0.20 [−0.36, −0.04] | SURVIVES |
| REDFM | 50 (10 × 5 languages) | 12.5 | 3.36 | −4.97 → −4.87 | +0.09 [−0.44, +0.58] | −0.03 [−0.32, +0.25] | KILLED (no effect) |

- **SREDFM:**
  - The relation predicts which facts were labelled: the treatment scores the subset higher on 160 of 180 documents.
  - It also predicts how many facts were labelled better than one rate.
  - Dropping any one document moves the mean subset difference by at most 0.12 nats.
  - Fitted on the other documents (medians): source rate 0.174, shrinkage strength a = 3.0, odds offset −0.03.
- **REDFM:** no measurable effect at 50 documents, so on this reference REDFM keeps one rate.
- **Sensitivity, report only:** this uses the broad reference (UNSURE and FALSE decisions judged true, plus facts on unlisted entities, as single tuples without the sampling weights). SREDFM: 32.9 reference facts per document, subset +2.30, count NLL −0.12. REDFM: 16.9 per document, subset +0.22, count NLL −0.09. Both have the same sign as the primary result. No intervals are computed for the sensitivity.
- **What this supports:** relation-specific labelling weights for SREDFM on this reference. It does not support independence, exhaustiveness, a correct π level or a trained count improvement.
- **Owner decision still required:** "On partial documents, not labelling a fact would now train the model against that fact's existence and relation, even when the fact is true."
- **Run note:** after the run, the side file's report-only summary was fixed to count the broad list's own size (it had printed the primary list's size), and the test was run again. The per-document scores are identical; the evaluator digest in the reports is the fixed script's.

## Correction (2026-11-22, H056 review): the conditioning denominator

The entry's `mechanism` (registered, not edited) conditions the likelihood on at least one label by dividing by 1 − Σ_x P(x, avoids N) ∏_j (1 − π_j), that is P(V) − P(V, L = 0, N absent) with revealed evidence V. That is wrong. Only the selection L ≥ 1 is conditioned on; whether a negative is present is part of the observation. So the denominator is P(V) − P(V, L = 0), with the negatives not excluded in the zero-label pass. The written form leaves the zero-label lists that contain a negative in the denominator, as if they could be observed, so it does not sum to 1 over the observable outcomes. When c is revealed, the condition contains c = 1 and the negatives enter both terms: P(V, c = 1) − P(V, c = 1, L = 0). The offline thinning test above is not affected: it conditions a fixed reference list on L ≥ 1 without the chain or negatives. Found by agent H056Critic. Checked on a finite chain by `experiments/tools/h056/conditioned-chain.ts` (result `H056-conditioned-chain.json`); the corrected form is in `experiments/ledger/H056-labelling-recovery.json`.

# H056 test 0: check of the measurement (2026-11-22)

Asked by Main before the KILLED verdict (`H056-labelling-recovery.json`, commit e7572b0) is accepted: the control's posterior count given the labels averaged 10.0 against a strict count of 17.6, while H053 at 8064 drew 256 slots on every validation document. The entry and the verdict are unchanged.

## What was measured

Same 89 frames as test 0 (fork-8064 = H053 snapshot 8064, all-hidden, temperature 1, the record's entities supplied), count laws read from the chain (`posterior_count_laws`, `H056-frame-count-laws.json`; summary `H056-test0-check.json`, tool `experiments/tools/h056/test0-check.ts`). GPU 12 min.

| per source (documents) | REDFM (22) | SREDFM (67) | all (89) |
|---|---|---|---|
| labelled facts L, mean | 3.6 | 4.5 | 4.3 |
| strict count R, mean | 10.0 | 20.1 | 17.6 |
| unconditioned law, no supplied entities: mean / median / mass at capacity | 110.3 / 72 / 0.176 | 112.0 / 75 / 0.174 | 111.6 / 74 / 0.174 |
| unconditioned law, supplied entities | 0.74 / 1 / 0 | 0.58 / 0 / 0 | 0.62 / 0 / 0 |
| today's posterior given the labels, no supplied entities | 189.3 / 217 / 0.415 | 214.1 / 253 / 0.496 | 208.0 / 241 / 0.476 |
| today's posterior given the labels, supplied entities (test 0's control) | 10.27 / 8 / 0 | 9.97 / 8 / 0 | 10.04 / 8 / 0 |
| form A's posterior, supplied entities (test 0's treatment) | 9.86 / 8 / 0 | 9.07 / 7 / 0 | 9.27 / 7 / 0 |

Per-slot stop chance h_c = P(C = c) / P(C ≥ c) of the unconditioned law without supplied entities, slots 0–19, all documents: 0.006, 0.012, 0.012, 0.011, 0.010, 0.009, 0.008, 0.008, 0.009, 0.008, 0.007, 0.006, 0.005, 0.005, 0.006, 0.006, 0.006, 0.006, 0.006, 0.007; pooled censored-geometric hazard 0.0075 (REDFM 0.0074, SREDFM 0.0074). With the supplied entities, the same chance is 0.61, 0.75, 0.79, 0.83, 0.87, 0.89 at slots 0–5.

H053's validation at 8064 (`dre-run-hardening/.agents/CountDiagnosis.md` §1b–1c): four Re-DocRED documents, proposed entities, decoding at γ = 0.1; block-0 draw medians 31–130, pooled hazard 0.007–0.010, every decoded list at 256.

## The gap

- The frame's own law is the drifted law the diagnosis describes: without supplied entities the unconditioned count has hazard 0.006–0.012 per slot (0.0075 pooled, inside the diagnosis' 0.007–0.010), mean 112 and 17% at capacity, and given the labels the posterior lengthens to mean 208 with 48% at capacity, far above the strict 17.6. The H053 diagnosis needs no correction.
- The supplied entities make the difference. S0 mode 1 enters the chain as evidence that every positive slot's subject and object pairs are supplied mention pairs (plan §A1.6). At an all-hidden temperature-1 frame the endpoint marginals are spread over the source tokens, so each positive slot carries a small chance of landing on a supplied pair; conditioning on all slots doing so multiplies one such chance per slot and turns the per-slot stop chance from about 0.01 into 0.6–0.9. The unconditioned law falls from mean 112 to 0.6; the labels then pull it up to about L plus a few slots (mean 10).
- The other candidates are excluded: the snapshot and temperature are the registered ones (8064, γ = 1; temperature does not enter an all-hidden count law apart from the supplied evidence); the count is positive slots with the forced stop at the document's capacity (256, or 512 for long SREDFM documents) as in the chain; the query adds no condition beyond the labels and negatives (without supplied entities the labels lengthen the law, 112 → 208, as they must); the finite-chain check `h056_observed_labels_lengthen_the_count_law_under_a_low_stop_chance` passes with and without supplied mentions (toy: 4.66 → 4.94 and 2.88 → 3.00 free, 1.29 → 3.00 supplied).

## Conclusion

- The code measured what the registration specified: the count law given the source's labels and negatives with the record's entities supplied. It equals enumeration on finite chains, and test 0's binary was the treatment (evaluator f01161a3…, labelling rates 6e33959c… recorded in both reports; parity of the rebuilt treatment library binary 272d1755… against the control 1fe9ae06…: identical on all 9 records).
- It is not a sound test of what H056 claims. The claim is that the factor moves an over-long count law toward the reference. On the registered query the supplied-entity evidence has already removed the over-length: the control sits below the reference (10.0 against 17.6, SREDFM 10.0 against 20.1), so a factor that shortens lists, as designed, can only move the count away from the reference on SREDFM and toward it only where the control was already near it (REDFM 10.3 → 9.9 against 10.0). The registration chose supplied entities so that the list and the reference cover the same entities; as a conditioning, that choice also imposes a per-slot penalty far larger than the drift being tested.
- Read as a measurement, the result says only this: under the supplied-entity conditioning the model undercounts, and the factor shortens the posterior further. It says nothing about the over-length the mechanism targets; the frame without that conditioning overcounts by an order of magnitude (posterior mean 208 against 17.6).
- [INFERENCE] A sound test 0 needs a count in the reference's units without conditioning every slot on the supplied pairs, for example the law of the number of positive slots whose endpoints are supplied mention pairs, with the other slots free (a thinning, not a conditioning). That is a new query and a registration change; it is not run here.

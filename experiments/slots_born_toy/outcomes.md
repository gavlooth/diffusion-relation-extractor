# Slots born during the diffusion: toy outcomes

Questions and outcome rules: `prereg.md`, committed in 1193879 before the script existed. Raw output: `output.txt`. The script ran in 78 s on CPU (Bun). Round 2 (`prereg-round2.md`) replaced it; restore round 1's script with `git show 64e4e30:experiments/slots_born_toy/check.ts`. One report-only table, (e′), was added after the first run; no other number changed between the two runs.

**(a) Exactness and the true count — no fatal flaw.**
- (a1) The plain exact reverse has total mass 1.00000000000000 and final count law equal to the prior (total variation 2.1e-15 at C = 12, 2.2e-15 at C = 24). With F known, the final count is F (0, 3, 28). PASS.
- (a2) Documents drawn from the prior, with a law that knows only the prior (no document features):
  - the note's gate and early stop lose 9.147 facts against 9.139 for the plain reverse at C = 12, and 9.181 against 9.139 at C = 24. The rules themselves cost 0.008 and 0.04 facts per document;
  - the 9.1 facts lost out of 27.8 come from the law's ignorance of the document (a wide prior), not from the rules.

**(b) Content-only partly labelled documents — no fatal flaw.**
- The fitted law equals the E-only law: largest difference 3.5e-18. PASS.
- Harm avoided: with the false target "no labelled facts remain" on P documents, E documents end with 5.75 of 27.8 facts covered and P documents with 5.41 of 20.2. With content-only training, E documents end with 18.65.

**(c) Transfer — sized.**
- (i) E's law used on P documents: 15.51 of 20.2 covered, 4.69 lost, 7.57 spare births.
- (iii) P's own law, from its audit lists: 13.42 covered, 6.78 lost, 4.47 spare births.
- So E's law over-creates on P: about 70% more spare births and more coverage.
- (iii) The standard error of P's mean count from 115 audited documents is 1.17 (6% of 20.2).
- (ii) A visible but untrained source part: undetermined.

**(d) Duplicates — neither "no effect" nor fatal.**
- The content-reading law L2 covers more than the count-only law L1 at every d > 0: F = 20, d = 0.3, C = 12: 0.944 against 0.881; d = 0.1: 0.989 against 0.970.
- Under L2, births per fact rise with C (F = 20, d = 0.3: 1.304, 1.347, 1.371), but coverage rises too (0.944, 0.965, 0.978). Not a loop by the rule.
- What remains: at d = 0.3, 2–6% of facts are lost to duplicates born at the last call.

**(e) Calls against the number of facts — no fatal flaw.**
- Coverage is 1.000 for every F (0 to 202), and no document uses more than C calls.
- Births per call at F = 202: mean 16.8, 99th percentile 27 (C = 12).
- One birth per call would cover 0.43 at F = 28 and 0.06 at F = 202.
- Few-fact documents still wait for the schedule:
  - C = 12: F = 1 uses 7.4 calls, F = 2 uses 9.3, F = 5 uses 11.1; slot-calls 1.9, 7.7 and 28.1;
  - C = 24: F = 1 uses 13.5 calls;
  - F = 0 ends after 1 call.

**(f) Closing mechanisms (E's prior, C = 12) — (i′) kept by the preregistered rule (fewest facts lost per call spent).**

| mechanism | facts lost | calls | slot-calls | spare births |
|---|---|---|---|---|
| (i) formula, births drawn | 9.147 | 12.00 | 147.4 | 5.97 |
| (i′) formula, rounded mean | **8.331** | 12.00 | 142.5 | 3.48 |
| (ii) diffused count (identical to (i) when exact) | 9.147 | 12.00 | 147.4 | 5.97 |
| (iii) stop classifier, P(m = 0) > 1/2 | 9.163 | 11.99 | 147.3 | 5.96 |

- (ii) gains nothing over (i) and adds a variable.
- (iii) loses slightly more and adds a model part.

Caveat, from (e′), added after the first run (report only): with F known, (i′) spends all C calls on documents with facts (F = 1: 12 calls, slot-calls 1.0), against 7.4 calls and 1.9 slot-calls for (i). It delays births until the share times the mean reaches one half, so the facts are born at the last calls.

**What the toy cannot say:**
- What a network learns: the law here is an exact posterior.
- How much a document-reading law shrinks (a2)'s 9.1 lost facts.
- Content errors other than duplicates at a fixed rate.

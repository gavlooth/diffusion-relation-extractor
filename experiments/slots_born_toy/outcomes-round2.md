# Slots born during the diffusion: toy outcomes, rounds 2 and 3

**Records.**
- Questions: `prereg-round2.md` (a741819) and `prereg-round3.md` (68da7eb), each committed before its code.
- Raw output: `output-round2.txt` and `output-round3.txt`.
- Runtime on CPU (Bun): 70 s and 1 s.
- The script is removed in the commit after this one. Restore it with `git show <script commit>:experiments/slots_born_toy/check.ts`; the hash is given in the commit that removes it. The commands are in its last lines.
- Section (r) of round 2 was added after round 2's first run and is report only; the first 109 lines of output did not change.
- Measures are per document, from 10,000 documents (paired across rules) unless stated, with standard errors (SE) in the output.

## Round 2: the rules adopted from the review, item by item

**Item 2 (newborn reveal by the τ-draw): holds.**
- Hidden share at level 0.5 is ln 2 = 0.693147 on every grid (error ≤ 3e-16).
- The old rule gives 0.653 (uniform clock, C = 12), 0.683 (C = 48) and 0.500 (halving).

**Exactness under the new clocks: PASS.**
- Halving grid, exact sums: mass 1 − 5e-13, total variation 2.6e-13.
- Doubling clock K2, whose level depends on the state, by Monte Carlo: total variation 0.0160 against at most 0.0188 for direct draws; mean 27.76 (SE 0.08) against 27.80.

**Item 7 (a count law that can be sharp): holds.**
- With F known, the exact law loses 0 facts.
- Poisson(F), the tightest negative binomial with the right mean, loses 2.18 facts per E document with K½ and 1.68 with K2 (paired SE 0.03).

**Item 1 (one opening cut F\*/2; err toward opening at the last call): partly wrong.**
- **Low pressure (h): the cut helps.** These are documents with P(at least one fact) = 0.39. Round 1's gate loses 0.485 facts, with an empty list every time. The cut loses 0.398 with K½ and 0.099 with K2.
- **The cut at the last call is nearly irrelevant.** Against drawing at that call (O2 − O1, paired SE in brackets):
  - K2: +0.158 (0.020) with the reading law, +0.082 (0.020) prior-only. The cut helps a little.
  - K1: −0.027 (0.009) and −0.049 (0.009). The cut is slightly worse.
  - K½: the cut never fires. That clock has no last opening call, because the document stops when the cut opens nothing. The preregistered line "WRONG (drawing loses no more)" comes from this empty comparison.
- **What item 1 missed: facts are lost at the calls before the last.** Drawing births from the law between calls samples the document's count from the law.
  - E documents, reading law: drawn births lose 5.7–6.0 of 27.6 facts.
  - Rounding the expected share instead (O3, b = round(βμ)) loses 1.00 with K½, 1.77 with K1, 0.002 with K2.
  - Prior-only law: 6.3–8.2 against 8.9–9.2.
  - So the review's weak point 1 ("a short count draw cannot be corrected") holds at every call, not only the last. Preregistered verdict: **O3 kept** (it loses fewer facts than O1 under both laws, by more than 2 SE).
- **Temperature 0.1 on the birth count (report only): it must not be used.** Drawing births from the thinned law at the decoding temperature loses 9.7–25.1 facts. The most likely count of a wide thinned law is near zero, so the document starves.

**Item 3 (removal as a revealed EMPTY that keeps its slot): holds, at a cost.**
- Spare slots now stay in every later call.
- With K1 on E documents (reading law): 179.5 slot-calls against 169.0 with round 1's dropping.

**Item 5 (adaptive clock; C only a ceiling): wrong as tested in round 2; right in round 3.** Under round 2's preregistered rule, neither adaptive clock qualified, so K1 stayed:
- K½ loses 0.315 (0.084) more facts than K1, because it has no last opening.
- K2 loses no more than K1 (−0.135, SE 0.085) and costs a third of the slot-calls (63 against 180). But 20% of its facts are born at the call that ends the document, against K1's 4%. With duplicates it ends at 0.85–0.90 coverage against ≥ 0.998 for K½, because nothing follows its last call.

**Items 4 and 6 and target-free slots: not tested.** The toy has no content and no training. As stated before running, target-free hidden slots on partly labelled documents are left out: the toy cannot show whether creation transfers without them.

**Duplicates (d), with round 1's rules.**
- Reading contents (L2) is never below counting slots (L1), and is above it in places.
- The loop rule is met only by the letter. Under K2 at F = 20, d = 0.3, births per fact go 1.246 → 1.247 while coverage stays at 0.896. The 0.001 comes from the few documents that reach the ceiling at C = 12; K2 almost never reaches it. Under K½, births per fact are flat once C ≥ 24, and coverage rises to 1.000.

**Transfer (c), O1.** E's law on P documents loses fewer facts than P's own prior-only law (4.6–5.7 against 6.8–8.5) and makes 1.6–1.8 times the spare slots. With size 1.9, P's own law loses 1.4 more facts than with size 3.

## Round 3: the doubling clock that keeps refining after its last opening (K2h)

**K2h, with O3.**
- While μ > n + 1, open n + 1 slots and move the level to t·(1 − (n + 1)/μ).
- At the last opening, open by the cut and halve the level.
- Then halve while content still changes.
- Stop when nothing is due and U < 1/2.

**Preregistered verdict: K2h replaces K1. All six checks pass.**

| E documents, O3, C = 12 | facts lost | spare | calls | slot-calls | born at the ending call |
|---|---|---|---|---|---|
| K1, reading law | 1.772 | 1.22 | 11.94 | 176.1 | 0.056 |
| K2, reading law | 0.002 | 0.00 | 5.04 | 62.2 | 0.303 |
| **K2h, reading law** | **0.000** | 8.23 | 8.70 | 209.3 | 0.000 |
| K1, prior-only law | 8.198 | 3.42 | 12.00 | 152.5 | 0.056 |
| K2, prior-only law | 6.338 | 5.61 | 5.04 | 53.4 | 0.356 |
| **K2h, prior-only law** | **2.239** | 12.43 | 9.39 | 216.9 | 0.000 |

- **Duplicates** (d = 0.3, C = 12, L2), coverage:
  - F = 5: K2h 1.000, K1 0.972, K2 0.853;
  - F = 20: K2h 1.000, K1 0.953, K2 0.891.
- **Few facts, F known.** Calls are K2h / K1 / OLD:

  | F | K2h | K1 | OLD |
  |---|---|---|---|
  | 0 | 1 | 1 | 1 |
  | 1 | 2 | 12 | 7.4 |
  | 3 | 3 | 12 | 10.4 |
  | 5 | 4 | 12 | 11.1 |
  | 28 | 6 | 12 | 12 |
  | 202 | 9 | 12 | 12 |

  Slot-calls at F = 28: 82 against 176. No facts lost.
- **The ceiling** is reached on 0.7% of documents with the reading law, and on none otherwise.
- **Low pressure:** 0.099 facts lost against round 1's 0.485, in 2 calls.
- **Transfer:** E's law on P documents loses 0.55 facts (size 3) and 1.16 (size 1.9), against 3.19 and 4.24 for P's own prior-only law. It makes 2.5–2.7 times the spare slots (15.3 against 5.6) and costs 1.6 times the slot-calls.

**The cost of K2h.** After its last opening, the cut can open again while newborns keep finding facts. Slots that find none stay as EMPTY: 8.2 per E document with the reading law and 12.4 prior-only. Its slot-calls exceed K1's by 19–42% when the law is unsure, and are 47% below K1's when F is known. The slots open until newborns come back EMPTY, which is the owner's "open by pressure, close when empty", and the spare EMPTY slots are what that costs.

## What the toy cannot say

- What content refinement buys. U = 0 except for duplicates, so K2h's last batch gets exactly two joint draws here.
- Whether a network's law has its mean near the truth. The "reading" law is centred on the truth by assumption; the prior-only law is the other extreme.
- How matching (item 4) and training on the model's own openings (item 6) behave.
- Real time per slot-call.

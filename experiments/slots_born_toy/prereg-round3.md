# Slots born during the diffusion: toy round 3. Written before running.

2026-11-24, after round 2 (`prereg-round2.md`, `output-round2.txt`) and before any round 3 code. Same toy, same documents, same seeds.

## Why a round 3

Round 2's preregistered verdicts: openings O3 (round the expected share between calls, the cut at the last opening); clock K1 (uniform), because neither adaptive clock qualified:
- K½ loses 0.32 more facts than K1 (paired SE 0.08). It never has a last opening call, so the cut never opens anything.
- K2 loses no more than K1, but 20% of its facts are born at the call that ends the document (one joint draw). With duplicates it loses 10–15% coverage, because nothing follows its last call.

The report-only rows (r) show K2 with O3 losing 0.002 facts (reading law) at 5.0 calls and 62 slot-calls, against K1 with O3 at 1.77 facts, 11.9 calls and 176 slot-calls.

Round 3 tests one clock that keeps K2's openings but does not end the document at its last opening.

## Rule under test: K2h

- Opening is due, and μ > n + 1: β = (n + 1)/μ, open round(βμ) = n + 1 slots, t′ = t·(1 − β). Same as K2 with O3.
- Opening is due, and μ ≤ n + 1 (the last opening): open c\* slots by the cut and set t′ = t/2. Unlike K2, this call does not end the document, and its newborns get their content in later calls.
- Opening is not due, and U ≥ 1/2: t′ = t/2, nothing opened.
- Opening is not due, and U < 1/2: stop (level to 0, final joint draw).
- Call C (the ceiling): final call, open c\*.

## Questions and outcomes

**(q1) Against K1 with O3**, on E documents with the reading law and the prior-only law. K2h replaces K1 only if all three of these hold:
- its facts lost are at most K1's plus 2 paired SE under both laws;
- its share of facts born at the call that ends the document is at most K1's;
- in (d)'s duplicate setting (L2, d = 0.3, F ∈ {5, 20}, C = 12), its coverage is at least K1's minus 2 SE.

Otherwise K1 stays.

**Reported beside it** (all with O3):
- K2;
- F known for F ∈ {0, 1, 2, 3, 5, 28, 100, 202} (calls, slot-calls);
- the low-pressure documents of round 2's (h);
- transfer as in round 2's (c);
- duplicates with laws L1 and L2.

## What it leaves out

As round 2. In the toy U = 0 without duplicates, so K2h's last batch gets exactly two joint draws: its birth call, and the call that stops. A real document keeps halving while its content still changes.

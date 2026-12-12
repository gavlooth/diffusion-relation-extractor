# H063: the count-node run, first reading (8076)

Entry `experiments/ledger/H063-count-node-training.json`, decided under commit `8b2cc80`. Run directory
`dgx-christos:/home/christos/dre-scratch/experiments/count-node-run-1` (a checked copy of faithful-run-2's snapshot 8064
with the count network at its starting law), driver `scripts/h063_run.sh` at `d8ab653`, prod_train
`c649dc5967cc0c6cecdeafe82b40ea65b90f9d922f378a5d14f8475c10591745`. The verdicts are decide.mjs's, as written to
`H063-count-node-training.json` beside this file; nothing here re-argues them.

## Verdicts

The run stopped after its first piece (8064 → 8076, 12 updates), as the entry's continuation rule requires on a failed
guardrail.

**Test 0 (cheap reading, 24 fixed documents): KILLED on guardrails[2].** The previous reading is the 8064 reading, so the
decision against the previous reading and the cumulative one against 8064 are the same numbers.

| measure (24 documents, mean log10) | 8064 | 8076 | change [95% interval] | result |
|---|---|---|---|---|
| signature: P(labelled facts \| count = strict), redfm + sredfm | −15.305 | −13.430 | +1.874 [+0.897, +3.072] | passes |
| guardrail: the same, redfm (6) | −17.551 | −13.426 | +4.126 [+1.022, +7.294] | not failed |
| guardrail: the same, sredfm (18) | −14.556 | −13.432 | +1.124 [+0.578, +1.680] | not failed |
| guardrail: P(labelled facts), chain alone | −4.863 | −5.222 | −0.359 [−0.573, −0.154] | **failed** |
| diagnostic: log10 q(R)/p(R) | −10.442 | −8.208 | +2.233 [+1.234, +3.425] | – |

The at-strict measure rose on 19 of 24 documents (median change +1.36); the chain-only measure fell on 18 of 24 (median
−0.23).

**Test 1 (four-document table against faithful-run-2's 8064 decode): KILLED on guardrails[0] and [1].**

| guardrail (last call) | faithful-run-2 8064 | count node 8076 | change [95% interval] | result |
|---|---|---|---|---|
| true positives, pooled | 12 | 1 | −11 [−18, −4] | **failed** |
| true positives, exhaustive pair (redocred) | 10 | 1 | −9 [−10, −8] | **failed** |
| mean decoded label shortfall, pooled | 0 | 7.25 | +7.25 [0, +21.75] | not failed |
| mean decoded label shortfall, exhaustive pair | 0 | 14.50 | +14.5 [0, +29] | not failed |

The tables, first call → last call:

```
faithful-run-2 8064 (old decode: 256 slots)
doc  kind  L    calls  s      | tp      fp      missed  | recall        F1            | decoded length | label shortfall | −logP/fact
16   exh  46   320    1671   | 2→5     8→52    44→41   | 0.043→0.109   0.071→0.097   | 60→256         | 0→0             | 19.38→23.79
4    part 2    320    2071   | 1→1     0→0     1→1     | 0.500→0.500   0.667→0.667   | 210→256        | 0→0             | 1.84→1.55
17   exh  12   320    1695   | 4→5     21→48   8→7     | 0.333→0.417   0.216→0.154   | 163→256        | 0→0             | 10.82→11.34
18   part 6    320    1562   | 1→1     0→0     5→5     | 0.167→0.167   0.286→0.286   | 9→256          | 0→0             | 9.16→10.11
pooled           tp 8→12  recall 0.121→0.182  F1 0.155→0.135  decoded length 442→1024  mean label shortfall 0.00→0.00
exhaustive pair  tp 6→10  recall 0.103→0.172  F1 0.129→0.119  decoded length 223→512  mean label shortfall 0.00→0.00
costs (D10): 1280 calls, 7000 s

count-node-run-1 8076
doc  kind  L    calls  s      | tp      fp      missed  | recall        F1            | decoded length | label shortfall | −logP/fact
16   exh  46   32     1165   | 1→0     3→10    45→46   | 0.022→0.000   0.040→0.000   | 25→24          | 34→29           | 17.56→19.85
4    part 2    6      102    | 0→0     0→0     2→2     | 0.000→0.000   0.000→0.000   | 16→3           | 0→0             | 4.17→4.19
17   exh  12   28     905    | 0→1     4→4     12→11   | 0.000→0.083   0.000→0.118   | 38→21          | 0→0             | 10.04→10.04
18   part 6    41     1509   | 0→0     0→0     6→6     | 0.000→0.000   0.000→0.000   | 7→32           | 2→0             | 10.38→10.44
pooled           tp 1→1  recall 0.015→0.015  F1 0.027→0.025  decoded length 86→80  mean label shortfall 9.00→7.25
exhaustive pair  tp 1→1  recall 0.017→0.017  F1 0.030→0.027  decoded length 63→45  mean label shortfall 17.00→14.50
costs (D10): 107 calls, 3682 s; peak memory: missing (the native54 measurement does not record it)
```

## Status lines of the run

```
2026-11-23T14:17:10Z driver started (pid 2169107): latest 8064, piece ends 8076 8100 8124 8148 8160, entry 8b2cc8093ab486539bbd6a545596c068ab83099b, prod_train c649dc5967cc0c6cecdeafe82b40ea65b90f9d922f378a5d14f8475c10591745
2026-11-23T14:17:10Z piece 8064-8076 queued: trainer watchdog 7656 s, driver watchdog 8294 s of lock hold
2026-11-23T14:17:15Z piece 8064-8076: lock granted after 0 s
2026-11-23T15:30:30Z piece 8064-8076 done: reached 8076, exit 0, lock held 4400 s (wait 0 s); per-update log run/metrics.jsonl
2026-11-23T15:30:30Z reading 8076 queued
2026-11-23T15:30:35Z reading 8076: lock granted after 0 s
2026-11-23T15:43:16Z reading 8076 done in 766 s (lock wait 0 s)
2026-11-23T15:43:16Z reading 8076: log10 P(labels | strict) against the previous reading +1.874 [0.897, 3.072] (signature passes); against 8064 1.874 [0.897, 3.072] (signature passes, not positive 0 in a row); guardrails failed: completion:log10_label_probability redfm+sredfm / completion:log10_label_probability redfm+sredfm; direction up; decision: guardrail failed against the previous reading: completion:log10_label_probability redfm+sredfm; guardrail failed against 8064: completion:log10_label_probability redfm+sredfm
2026-11-23T15:43:16Z table 8076 started: documents 16,4,17,18
2026-11-23T16:45:47Z table 8076 done (first call → last call): pooled tp 1→1 recall 0.015→0.015 F1 0.027→0.025 decoded length 86→80 mean label shortfall 9.00→7.25 | exhaustive pair tp 1→1 recall 0.017→0.017 F1 0.030→0.027 decoded length 63→45 mean label shortfall 17.00→14.50 | test 1 against faithful-run-2 8064: KILLED: guardrails[0] tp: adverse effect exceeds tolerance and 95% CI excludes zero; guardrails[1] tp: adverse effect exceeds tolerance and 95% CI excludes zero | tables/table-8076.txt
2026-11-23T16:45:47Z driver ended at step 8076: guardrail failed against the previous reading: completion:log10_label_probability redfm+sredfm; guardrail failed against 8064: completion:log10_label_probability redfm+sredfm; STOP set
```

## Per update (run/metrics.jsonl, `denoising.denoising_pass.count_node`)

"Teachers" are the known-count documents of the update (κ steps only with one); "count loss" is their mean −log κ(L);
"posterior mean" is the mean of E_P′[C | labelled facts] on the partly labelled documents.

| step | loss | seconds | teachers | count loss | partly labelled documents | posterior mean | posterior mean / labelled |
|---|---|---|---|---|---|---|---|
| 8065 | 2.125 | 222 | 6 | 4.81 | 11 | 92.8 | 32.5 |
| 8066 | 2.869 | 288 | 14 | 4.30 | 3 | 267.3 | 33.1 |
| 8067 | 2.291 | 259 | 22 | 3.81 | 6 | 114.0 | 21.6 |
| 8068 | 2.259 | 208 | 28 | 4.18 | 0 | – | – |
| 8069 | 1.032 | 708 | 0 | – | 69 | 44.1 | 22.0 |
| 8070 | 2.255 | 179 | 10 | 4.07 | 18 | 101.1 | 22.3 |
| 8071 | 1.575 | 316 | 14 | 3.38 | 34 | 50.4 | 19.9 |
| 8072 | 2.575 | 132 | 18 | 4.00 | 3 | 90.4 | 16.2 |
| 8073 | 0.972 | 1058 | 1 | 2.31 | 128 | 22.7 | 15.5 |
| 8074 | 1.949 | 154 | 3 | 3.83 | 20 | 103.6 | 28.1 |
| 8075 | 2.068 | 151 | 21 | 3.96 | 5 | 82.7 | 19.1 |
| 8076 | 1.495 | 531 | 8 | 2.99 | 65 | 41.2 | 19.4 |

Teachers were present in 11 of 12 updates; the count loss shows no trend. The count network itself hardly moved: the
held-out teachers' count loss in the readings is 4.147 at 8064 and 4.150 at 8076 (16 documents; trained teachers 4.155
and 4.154), and κ's mean on the 24 documents is 17.6 and 17.5.

## Cost

- Training: 4,400 s of runner.lock for the 12 updates (sum of the per-update times 4,206 s), against 2,411 s of lock for
  the same updates in faithful-run-4 (its per-update times sum to 2,230 s): about 1.8 times.
- Cheap reading: 766 s. Full table: 3,682 s (107 calls; faithful-run-2's 256-slot decode of the same four took 7,000 s
  for 1,280 calls).

## What it shows

- On the 24 audited documents, the probability of the labelled facts at the strict count rose by 1.9 orders of
  magnitude in 12 updates, beyond its paired noise, in both sources.
- The probability of the labelled facts under the chain's own count law fell by 0.36 orders of magnitude, beyond its
  paired noise. By the entry's rule this stopped the run; the verdict stands.
- On the four validation documents the count-node decode is short (24, 3, 21, 32 facts for 46, 2, 12, 6 labelled) and
  finds 1 true positive at the last call where faithful-run-2's 256-slot decode found 12. By the entry's rule test 1 is
  KILLED; the verdict stands.

## What it does not show

- Whether the chain-only fall is damage. That measure weighs each count by the chain's own count law, which sits on long
  lists (mean 114 at 8064 against strict counts of mean 12.5; 99.8% of the chain-only probability comes from counts above
  twice the strict count). Measured after the verdict, by count (log10 P(labelled facts | C = c), mean change over the
  24 documents, 8064 → 8076): +2.40 at half the strict count, +1.87 at it, +0.70 at twice it, +0.07 at four times it,
  −0.35 at eight times it, −0.35 at c = 100. That is what moving the facts toward the front of the list would look
  like; plain damage plus a few lucky documents could also look like this. One reading cannot tell them apart.
- Whether the count node lowers extraction quality: test 1 compares two decoders at once (the count node's short
  decode against the old 256-slot decode of a model without it), so it has no like-for-like baseline. The decode of
  8064 with the count network at its starting law is the missing comparison.
- Anything about the count network learning: in 12 updates it barely moved (above).

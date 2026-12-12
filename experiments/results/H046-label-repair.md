# H046 label repair: first labeller version (round 0)

Registration: `experiments/ledger/H046-label-repair.json` (critic revision c6959ecb). Decisions: `H046-label-repair.json` (decide.mjs). Work files: `/home/heefoo/dre-scratch/H046-label-repair` (runs, adjudication, scores). No GPU, no training, no production change.

## Decisions (decide.mjs, paired document bootstrap, 80 Re-DocRED / 46 multilingual documents, no failures)

| Test | Metric | Old reviewer (gpt-5.6-luna low) | New labeller (gpt-6.1-terra high) | Difference, 95% CI | Verdict |
|---|---|---:|---:|---:|---|
| 0 | FALSE on hidden gold, conservative | 39.6% | 22.3% | −17.4 pts [−21.8, −13.0] | SURVIVES |
| 0 | TRUE on hidden gold, conservative (guardrail) | 56.1% | 74.3% | +18.2 pts [+13.5, +22.7] | |
| 1 | adjudicated incorrect TRUE on paired items (guardrail) | 41 | 64 | +23 [−1, +48] | SURVIVES (point worse) |
| 2 | REDFM FALSE / TRUE on hidden source positive | 20% / 70% | 30% / 70% | +10 [0, +30] / 0 | SURVIVES |
| 2 | SREDFM FALSE / TRUE on hidden source positive | 16.7% / 80.6% | 22.2% / 72.2% | +5.6 [−5.6, +16.7] / −8.3 [−22.2, …] | SURVIVES |

Test 2 points go the wrong way inside noise (46 facts).

## New labeller against all Re-DocRED hidden gold (1155 facts, 80 documents)

| Quantity | Value [95% CI] |
|---|---|
| (a) precision of TRUE against gold | 32.1% [28.5, 36.1] |
| (a) recall, all hidden gold / judged hidden gold | 67.7% / 78.6% |
| (b) non-gold TRUE per document | 20.7 [17.3, 24.5] |
| (c) FALSE on judged hidden gold | 17.5% (inverse-visible 14.2%, other 18.5%) |
| (c) gold share of all FALSE labels | 0.095% [0.077, 0.112] |
| (d) UNSURE share of labels / of judged gold | 0.13% / 3.9% (half of UNSURE from pass disagreement) |
| labels per document (FALSE) | 2329 (2296) |
| hidden gold on decided pairs | 86.1% |

Blinded adjudication (gpt-6.2-sol high, 1025 facts): FALSE labels 183,651, estimated wrong 553 (unresolved bound 1,371; stratum CI sum 25–1,670), break-even harm/gain ratio 330 (133 with unresolved counted wrong). TRUE labels 2,435, estimated wrong 343 [169, 545], break-even ratio 6.0. Adjudicated wrong share: TRUE on non-gold 16% [9, 24]; TRUE on gold 10%; FALSE on gold 22% (the adjudicator judged 106 of 150 such gold facts not expressed in the text); FALSE on non-gold 0.5% (same sentence) and 0% (other sentences).

## Error analysis of FALSE on gold (dev orders 0–49, 117 cases)

Adjudicator: 84 not expressed, 25 expressed, 8 unsure. Causes: facts that need background knowledge the source annotations use (city → country, office holder → citizenship, nationals → language, England → UK), about 55%; source-specific relation usage (applies to jurisdiction for office holders, instance of for award categories, record label, official language with demonyms), about 20%; reading misses with evidence present, about 20%. Wrong TRUE on non-gold is dominated by "contains administrative territorial entity" produced through the inverse-relation prompt line and by geography from background knowledge.

## Cost (measured)

Re-DocRED: 4.6 calls, 92.8k input tokens (31.3k cached), 3.8k output, 87 s summed call time per document. Multilingual REDFM/SREDFM: 3.3 calls, 76k input, 1.8k output, 46 s per document. Old reviewer: 1453 items, 122 calls, 704 s. Adjudication: 201 calls, 1,050 s wall. Dollar prices are not exposed by the CLI.

## Status

The owner asked (2026-11-18) to iterate on the labeller instead of further one-shot entries. The 280-document pilot was paused after 15 documents; no checked-negative file was written. Round log: `H046-label-repair-rounds.md`.

# H046 labeller rounds

| Round | Change | Documents | FALSE on judged gold | TRUE on judged gold | Wrong TRUE (adjudicated, non-gold TRUE) | UNSURE share of labels | Input / output tokens per document |
|---|---|---|---:|---:|---:|---:|---|
| 0 | registered labeller (c6959ecb) | Re-DocRED 80 (before dev/held-out split) | 17.5% | 78.6% | 16% [9, 24] | 0.13% | 92.8k / 3.8k |

## Evaluation sets (fixed before round 1)

- Re-DocRED: the 80 frozen documents of round 0, half of each document's gold hidden. Development = orders 0–49 (730 hidden facts; the round-0 error analysis used these), held-out = orders 50–79 (425 hidden facts). Names in `rounds/redocred-dev.json`, `rounds/redocred-heldout.json`.
- Multilingual: `prepare-ml-eval.mjs` (seed `H046-label-repair-ml-eval-v1`), 214 REDFM/SREDFM training documents from the local shards (REDFM 14 per language × 5, SREDFM 8 per language × 18), excluding the 46 earlier multilingual and the 280 pilot documents. Half of each document's source positives hidden by hash parity (at least one), 432 hidden facts; candidate pairs use the round-0 policy (known-fact pairs + 40 likely pairs), hidden facts are never inserted. Development = first 60% per language in hash order: 130 documents, 260 facts (REDFM 40/74, SREDFM 90/186); held-out 84 documents, 172 facts (REDFM 30/50, SREDFM 54/122).
- Work directory: `/home/heefoo/dre-scratch/H046-label-repair/rounds` (sets.json, round configs r*.json, per-document labels, scores).

## Rounds on development documents

FALSE / TRUE / UNSURE on true = share of judged hidden known-true facts (Re-DocRED gold, REDFM/SREDFM source positives) with that label; 95% document bootstrap. Wrong TRUE = adjudicated FALSE share of a hash sample of non-gold TRUE labels (gpt-6.2-sol high, blinded; background TRUE judged against the document plus widely known facts). FALSE per document counts every FALSE label (in brackets the EXCLUDED kind, quote found in the text). Cost per document includes every call of the labeller (and of the confirmation pass when used); the adjudication sample is not included.

| Round | Source | Documents / hidden | FALSE on true | TRUE on true | UNSURE on true | Wrong TRUE | UNSURE share of labels | FALSE per document | Non-gold TRUE per document | Input / output tokens, calls per document |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 (dev) | redocred | 50 / 730 | 18.9% [15.3, 22.7] | 77.6% | 3.5% | 18.8% [10.0, 29.7] (n=80) | 0.1% | 2344 (0.0 excluded) | 22.6 | 93.8k / 4.0k, 4.7 calls |
| 0 (dev) | redfm | 40 / 74 | 39.4% [26.9, 52.2] | 60.6% | 0.0% | 22.5% [10.4, 38.7] (n=40) | 0.1% | 439 (0.0 excluded) | 4.7 | 54.3k / 1.3k, 3.1 calls |
| 0 (dev) | sredfm | 90 / 186 | 17.7% [11.6, 24.3] | 80.1% | 2.2% | 5.0% [0.0, 12.5] (n=40) | 0.0% | 2487 (0.0 excluded) | 12.0 | 82.2k / 2.0k, 3.4 calls |
| 1 (a)+(b) | redocred | 50 / 730 | 11.3% [8.2, 14.6] | 72.9% | 15.8% | 11.3% [6.0, 16.7] (n=80) | 1.6% | 2165 (3.1 excluded) | 20.5 | 92.9k / 5.2k, 4.5 calls |
| 1 (a)+(b) | redfm | 40 / 74 | 16.9% [7.5, 29.5] | 66.2% | 16.9% | 17.5% [5.6, 31.4] (n=40) | 2.4% | 428 (0.3 excluded) | 5.8 | 55.2k / 2.1k, 3.1 calls |
| 1 (a)+(b) | sredfm | 90 / 186 | 14.4% [8.7, 20.8] | 76.1% | 9.4% | 5.0% [0.0, 12.2] (n=40) | 0.5% | 2466 (1.5 excluded) | 13.3 | 84.9k / 2.7k, 3.4 calls |
| 2 (+c)+(d) | redocred | 50 / 730 | 4.8% [3.0, 6.7] | 90.1% | 5.1% | 13.8% [6.8, 21.2] (n=80) | 1.1% | 2394 (2.6 excluded) | 32.7 | 121.6k / 6.1k, 4.9 calls |
| 2 (+c)+(d) | redfm | 40 / 74 | 11.3% [3.9, 21.3] | 84.5% | 4.2% | 20.0% [9.6, 31.6] (n=40) | 1.7% | 436 (0.2 excluded) | 7.3 | 60.1k / 2.2k, 3.1 calls |
| 2 (+c)+(d) | sredfm | 90 / 186 | 6.6% [2.5, 11.6] | 90.7% | 2.7% | 12.5% [2.9, 23.5] (n=40) | 0.4% | 2494 (1.3 excluded) | 13.1 | 103.0k / 2.7k, 3.4 calls |
| 3 = 2 + (e) | redocred | 50 / 730 | 4.6% [2.9, 6.5] | 90.1% | 5.2% | 16.3% [7.9, 26.3] (n=80) | 1.4% | 2387 (2.6 excluded) | 32.7 | 215.8k / 9.9k, 8.8 calls |
| 3 = 2 + (e) | redfm | 40 / 74 | 8.5% [2.2, 17.5] | 84.5% | 7.0% | 30.0% [12.5, 48.8] (n=40) | 2.0% | 434 (0.2 excluded) | 7.3 | 99.4k / 3.5k, 5.2 calls |
| 3 = 2 + (e) | sredfm | 90 / 186 | 6.0% [2.5, 10.1] | 90.7% | 3.3% | 7.5% [0.0, 18.4] (n=40) | 0.6% | 2491 (1.3 excluded) | 13.1 | 172.8k / 4.4k, 5.7 calls |
| 4 = 2 with inverse 'unsure' | redocred | 50 / 730 | 3.9% [2.3, 5.6] | 90.9% | 5.2% | 8.8% [2.8, 16.9] (n=80) | 1.7% | 2382 (3.5 excluded) | 36.1 | 121.5k / 6.7k, 4.9 calls |
| 4 = 2 with inverse 'unsure' | redfm | 40 / 74 | 9.9% [3.5, 19.4] | 78.9% | 11.3% | 20.0% [6.3, 35.5] (n=40) | 2.6% | 434 (0.2 excluded) | 8.2 | 60.7k / 2.4k, 3.2 calls |
| 4 = 2 with inverse 'unsure' | sredfm | 90 / 186 | 4.4% [1.1, 8.4] | 90.7% | 4.9% | 17.5% [3.8, 30.0] (n=40) | 0.7% | 2492 (1.4 excluded) | 14.6 | 104.1k / 3.0k, 3.4 calls |
| 1 + (e) (side check) | redocred | 50 / 730 | 8.4% [5.9, 11.2] | 72.9% | 18.7% | 10.0% [3.8, 18.5] (n=80) | 1.9% | 2159 (3.1 excluded) | 20.5 | 163.6k / 8.7k, 8.0 calls |
| 1 + (e) (side check) | redfm | 40 / 74 | 12.7% [4.1, 24.3] | 66.2% | 21.1% | 10.0% [0.0, 21.4] (n=40) | 2.8% | 426 (0.3 excluded) | 5.8 | 91.5k / 3.4k, 5.2 calls |
| 1 + (e) (side check) | sredfm | 90 / 186 | 12.8% [7.1, 18.8] | 76.1% | 11.1% | 12.5% [3.0, 22.0] (n=40) | 0.6% | 2464 (1.5 excluded) | 13.3 | 141.4k / 4.5k, 5.7 calls |

Round 0 (dev) on Re-DocRED reuses the registered round-0 labels; on the multilingual set it is the round-0 prompt run on the new documents. Round 1 = (a) plausible but unstated → UNSURE, FALSE kinds (unlisted, or EXCLUDED with a quote verified in the text) + (b) inverse line restricted (an inverse needs its own support). Share of hidden facts on decided pairs: Re-DocRED 85.6% → 79.9%, multilingual 96.9% → 96.5%.

Round 2 = round 1 + (c) per-source relation usage examples (`build-guide.mjs`: 3 source positives per relation for Re-DocRED, 2 per relation and language for REDFM/SREDFM, from training records outside every evaluation and pilot set) and a source convention paragraph, + (d) background-knowledge facts TRUE with basis "background" when the source convention annotates them, else UNSURE, never FALSE. TRUE on true from background: Re-DocRED 24.2%, REDFM 25.4%, SREDFM 6.0%. Non-gold background TRUE per document: Re-DocRED 10.0, REDFM 2.0, SREDFM 1.8. Wrong TRUE by kind: Re-DocRED text 20.0% (10/50), background 3.3% (1/30); REDFM text 7/30, background 1/10; SREDFM text 5/34, background 0/6. Hidden facts on decided pairs: Re-DocRED 91.8%, REDFM 95.9%, SREDFM 97.8%. Multilingual FALSE on true by language (dev, false/judged): REDFM it 4/13, fr 3/22, en 1/10; SREDFM nl 4/16, one each in de, en, it, ko, pl, ru, vi, zh.

Round 3 = round 2 labels re-checked by (e) `confirm.mjs`: one independent call per 20 pairs (same labeller model, does not see the first labels) lists every relation the document expresses or makes plausible; a FALSE label is kept only if that call does not list it. FALSE labels turned UNSURE per document: Re-DocRED 7.7, REDFM 1.6, SREDFM 3.4. TRUE labels are unchanged by (e), so the wrong-TRUE differences between rounds 2 and 3 (and 1 vs 1 + (e)) are adjudication sampling noise on identical labels (a fresh 40–80 item sample per round): REDFM 20.0% vs 30.0%, Re-DocRED 13.8% vs 16.3%. Result: FALSE on true moves by 0.2 (Re-DocRED), 2.8 (REDFM, 2 facts) and 0.6 (SREDFM) points, inside dev noise, for +75% input tokens; no improvement. (f) per-language prompts: round-2 FALSE-on-true errors do not cluster by language (the SREDFM nl cases come from one document whose silver positives name "Noord-Frankrijk" as a country), so (f) was not run.

Round 4 = round 2 with the inverse line extended: an inverse that the document does not support in its own right is UNSURE, not FALSE (round 2 left 10 of its 34 Re-DocRED FALSE-on-true cases on "contains administrative territorial entity"). FALSE on true moves 4.8 → 3.9% (Re-DocRED; paired over the same 50 documents, 6 fewer gold facts FALSE), 11.3 → 9.9% (REDFM, 1 fact), 6.6 → 4.4% (SREDFM, 4 facts); all inside the confidence intervals, same cost. Wrong TRUE by kind: Re-DocRED text 11.3%, background 3.7%; REDFM text 25.0%, background 8.3%; SREDFM text 15.2%, background 28.6% (2/7).

Stop: rounds 3 and 4 both bring no improvement beyond dev noise. Configuration taken to the held-out check and the pilot: round 4 (`rounds/r4.json`: exclusion, inverse 'unsure', guide, background; no confirmation pass), the best or equal point on every source at round-2 cost. Round-0 held-out reference (Re-DocRED orders 50–79, registered labels): FALSE on true 15.1% [10.6, 19.7], TRUE on true 80.3%, UNSURE share 0.13%, 2215 FALSE per document.

## Held-out check (one run, round-4 configuration)

| Round | Source | Documents / hidden | FALSE on true | TRUE on true | UNSURE on true | Wrong TRUE | UNSURE share of labels | FALSE per document | Non-gold TRUE per document | Input / output tokens, calls per document |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 held-out (reference) | redocred | 30 / 425 | 15.1% [10.6, 19.7] | 80.3% | 4.6% | – | 0.1% | 2215 (0.0 excluded) | 17.4 | 91.3k / 3.6k, 4.5 calls |
| 4 held-out | redocred | 30 / 425 | 3.8% [2.0, 6.3] | 89.7% | 6.4% | 10.0% [4.1, 16.9] (n=80) | 1.7% | 2230 (4.0 excluded) | 27.4 | 117.2k / 6.1k, 4.7 calls |
| 4 held-out | redfm | 30 / 50 | 6.1% [0.0, 12.7] | 85.7% | 8.2% | 5.0% [0.0, 9.8] (n=40) | 2.0% | 411 (0.3 excluded) | 6.1 | 56.6k / 2.0k, 3.0 calls |
| 4 held-out | sredfm | 54 / 122 | 7.4% [2.5, 13.5] | 89.3% | 3.3% | 5.0% [0.0, 11.8] (n=40) | 0.6% | 2577 (1.1 excluded) | 15.0 | 101.2k / 2.9k, 3.3 calls |

REDFM and SREDFM together: FALSE on true 7.0% [3.1, 11.5] (dev 5.9% [2.8, 9.3]), TRUE on true 88.3%. Hidden facts on decided pairs: Re-DocRED 91.8%, REDFM 98.0%, SREDFM 100%. Wrong TRUE by kind: Re-DocRED text 7/52, background 1/28; REDFM text 1/26, background 1/14; SREDFM text 2/37, background 0/3. Summed call time per document: Re-DocRED 132 s, REDFM 51 s, SREDFM 68 s; cached input per document 39k, 23k, 5k.

## Pilot labels and coverage

Round 4 labelled all 280 selected training documents (100 REDFM, 180 SREDFM), with no failed documents or labeller re-asks. The prompt was unchanged when concurrency rose from 6 to 16. Every label, evidence quote, disagreement and call attempt is retained. Files are in `rounds/pilot-r4-checked/`: `labels.json`, `checked-training-negatives.json`, `checked-training-positives.json`, and `coverage.json`. The exported files were copied by the previous worker to `dgx-christos:/home/christos/dre-scratch/experiments/H046-label-repair/pilot-labels-round4`; that worker recorded matching SHA256 hashes. They have not entered training.

| Source | Documents | Unknown candidate facts | Share receiving TRUE / FALSE / UNSURE | Ordered pairs decided | TRUE (background included) | FALSE (EXCLUDED included) | UNSURE | Exported TRUE / FALSE mention tuples |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| REDFM | 100 | 107,181 | 46.1% | 42.4% | 850 (192 background) | 47,536 (74 EXCLUDED) | 1,134 | 1,228 / 60,347 |
| SREDFM | 180 | 1,371,623 | 38.4% | 30.2% | 3,073 (481 background) | 522,105 (275 EXCLUDED) | 3,181 | 4,273 / 677,462 |
| All | 280 | 1,478,804 | 39.0% | 33.4% | 3,923 (673 background) | 569,641 (349 EXCLUDED) | 4,315 | 5,501 / 737,809 |

Unknown candidate facts mean source-plausible relations on ordered entity-group pairs, minus source positives; they are not production model slots or draws. Coverage counts UNSURE as receiving a label, not as training supervision. TRUE is 0.68% and UNSURE 0.75% of all labels. Mention expansion drops 9,378 tuples with ambiguous/shared spans, identical endpoints, duplicate mention pairs, or existing source positives. Per-language counts remain in `coverage.json` (REDFM coverage 41.3–52.7%; SREDFM 10.7–81.2%).

Ordinary FALSE still includes an unlisted relation deemed implausible by the labeller; it does **not** require contradictory text. Only `false_excluded` has a quote checked against the source. Thus the large negative file must not be described as containing only explicit contradictions. A matching quote verifies its location, not the correctness of the inference.

## Measured labelling cost and forecasts

These costs include all labeller calls, not the independent audits. Cached input is part of input, not additional to it. The complete pilot used 974 calls, 25,752,123 input tokens (3,922,944 cached), 847,542 output tokens, and 19,767.7 summed call-seconds. The 858.6 seconds in `summary-sample.json` cover only the resumed final invocation, not the complete pilot's elapsed time.

| Source | Calls/document | Input / cached / output tokens per document | Summed call-seconds/document | Input / output tokens per 1,000 documents | Summed call-hours per 1,000 documents |
|---|---:|---:|---:|---:|---:|
| REDFM | 3.44 | 65,239 / 25,961 / 2,546 | 62.5 | 65.24M / 2.55M | 17.4 |
| SREDFM | 3.50 | 106,824 / 7,371 / 3,294 | 75.1 | 106.82M / 3.29M | 20.9 |
| Pilot mix | 3.48 | 91,972 / 14,011 / 3,027 | 70.6 | 91.97M / 3.03M | 19.6 |

[INFERENCE] At the pilot REDFM mean, all 10,305 REDFM training documents require about 35,449 calls, 672.29M input tokens (267.53M cached if the cache share transfers), 26.24M output tokens, and 178.8 summed call-hours. Dividing by 16 gives 11.2 hours of ideal fully occupied parallel work, **not** a measured wall-time forecast; queueing, rate limits and document mix can make it longer. The API does not expose dollar prices.

[INFERENCE] For the documents training is about to read, Main supplied approximately 70 documents/update (7–200), 500–700 updates/day and 35–50k documents/day across all sources; the exact upcoming REDFM/SREDFM fraction is not known. If all 70 required new labels at the pilot mix, cost would be 244 calls, 6.44M input / 0.212M output tokens and 82.4 summed call-minutes per update (5.1 ideal minutes at concurrency 16, versus the reported 2.0–2.8 minutes/training update). If only a fraction needs these labels, multiply by that fraction; previously labelled documents can reuse their files. Labelling all 35–50k daily documents at this mix would use 3.22–4.60B input / 105.9–151.3M output tokens and 42.9–61.3 ideal parallel hours at concurrency 16. These are scaling scenarios, not measured source shares or proof that online labelling can keep up.

## Final pilot adjudication

The existing independent audit finished without restarting labelling or changing its sample: 450 exported mention tuples, seed `H046-label-repair-audit-v1`, adjudicator `gpt-6.2-sol` high, blinded to the labeller's answer. All facts were judged with the document plus widely known background facts, so a negative is wrong even if a true fact is unstated. Sampling probabilities and populations are in `rounds/pilot-r4-audit-items.jsonl.design.json`; answers, quotes and reasons are in `pilot-r4-audit/verdicts.jsonl`, and document-bootstrap estimates in `pilot-r4-audit-score.json`.

There are 23 missing answers after the existing identical re-asks and one UNSURE answer; none was dropped or counted correct. The run recorded 203 attempts, including 33 timeouts (`codex exited 124`), 2,952,627 reported input tokens (1,266,688 cached), 52,939 output tokens and 3,336.6 elapsed seconds. Timed-out attempts reported no token usage, so totals may omit their consumed tokens. All attempts remain on disk.

| Exported label stratum | Population | Sample | Wrong | Unresolved | Wrong share [95% document-bootstrap CI] | Wrong-share range if unresolved are all correct / all wrong |
|---|---:|---:|---:|---:|---:|---:|
| FALSE, same sentence | 503,148 | 200 | 1 | 14 | 0.5% [0.0, 1.8] | 0.5–7.5% |
| FALSE, other sentences | 234,661 | 100 | 2 | 6 | 2.0% [0.0, 5.1] | 2.0–8.0% |
| TRUE | 5,501 | 150 | 12 | 4 | 8.0% [3.6, 12.8] | 8.0–10.7% |

The CI column measures sampled, confirmed wrong answers only; it is not a CI on the unresolved range or a guarantee about the adjudicator's own accuracy. No repeated-model variance is measured. Source counts: REDFM negatives 0 wrong / 26 (0 unresolved), TRUE 1/29 (0 unresolved); SREDFM negatives 3/274 (20 unresolved), TRUE 11/121 (4 unresolved). The zero-error REDFM sample is too small to establish a zero error rate; its empirical bootstrap interval of zero must not be read that way. By kind: ordinary FALSE 3/299 wrong (20 unresolved), EXCLUDED 0/1, text TRUE 9/129 (4 unresolved), background TRUE 3/21. The EXCLUDED and background samples do not establish that those kinds are safer.

The three confirmed wrong negatives are not merely annotation disagreements about absence: membership in the House of Castro stated through branch leadership (SREDFM/en, `24546001`), Mardin under Turkey's jurisdiction (el, `295439`), and the Mulde crossing Eilenburg (it, `1445230`). Their evidence and the original labeller's evidence remain intact.

Scaling each sample by its recorded stratum population gives the following **estimates**, not individually verified counts. Ratios assume one correct label gives one unit of help; they show the relative harm per wrong label that would cancel that help, not measured training utility.

| Kind | Estimated correct | Estimated wrong | Estimated unresolved | Correct/wrong if unresolved all correct / all wrong |
|---|---:|---:|---:|---:|
| FALSE | 681,300 | 7,209 | 49,300 | 101.3 / 12.1 |
| TRUE | 4,914 | 440 | 147 | 11.5 / 8.4 |

FALSE's population-weighted wrong share is 0.98%, or 7.66% with all unresolved wrong. Its two stratum CI endpoints sum to 0–21,040 estimated wrong tuples; this is not a jointly calibrated 95% interval. TRUE's estimated wrong-count CI is 198–701, before unresolved outcomes. Neither the much larger negative count nor high apparent negative accuracy proves that negatives help training: candidate coverage is not coverage of model mistakes, and the harm/help ratio has not been measured.

## Recommendation and completion

Round 4 substantially improves held-out FALSE-on-true rates, but the requested iterations do not establish that either bulk export is fit for unfiltered hard training supervision. Recommend **keeping both TRUE and FALSE exports out of production as hard labels**: held-out true facts are still called FALSE 6.1% [0.0, 12.7] on REDFM and 7.4% [2.5, 13.5] on SREDFM; the direct pilot audit finds wrong labels of both signs, with unresolved negative answers materially widening the risk. There is no evidence to admit `false_excluded` alone (one audited tuple), background TRUE alone, or a language-specific subset. UNSURE stays unknown. This recommendation makes no assumed harm multiplier and does not convert a report-only result into training approval.

Completed: fixed development/held-out splits, multilingual expansion, rounds through the two-round stopping rule, the one held-out check, all 280 pilot documents, provenance-preserving exports, final independent audit, coverage and cost forecasts. No additional held-out run, labelling rerun, training, loader change, production change or GPU pause was performed during takeover. D1–D10 are unchanged. Full machine-readable final results and SHA256 identities: `H046-label-repair-final.json`. No builds or tests were run during takeover; this work only completed the existing audit and reports.


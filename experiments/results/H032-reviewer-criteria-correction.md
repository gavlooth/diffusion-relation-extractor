# H032: reviewer criteria correction

**KILLED: no detected gain. Do not acquire labels or train.** The prompt-only clarification did not establish lower rejection of source-labelled positives. Its point estimate moved the wrong way, but the small-sample interval also includes improvement: this is not proof of general harm. The parent accepts the computed result as an engineering decision; no tuning, retry, larger pass or three-hour training comparison follows. The user approved option2 and measuring reviewer error, not these specific H032 scope or scoring decisions.

## Frozen comparison and result

[Registration](../ledger/H032-reviewer-criteria-correction.json), independently [approved criticism](H032-reviewer-criteria-correction-review.json), final pre-call commit `78e7801a`. H031 was already occupied. Exact60 controls: two source-positive documents per each24 available source/language cells (48), plus12 released KLUE negative controls. Hash-selection from saved H030 assessment records excluded all20 published cases without reading their votes. Six known cases were corrected-only development checks, never part of the inference sample.

Original and corrected prompts used the same `gpt-5.6-luna`, low effort, standard service, display/schema, identical five control batches and historical format-only recovery rule. The only added criteria distinguish referent from grammatical form and require whole-document evidence; they explicitly do not infer legal citizenship from a demonym alone. No truth labels, QIDs, entity types or previous verdicts were displayed.

| Control outcome | Original | Corrected |
|---|---:|---:|
| Positive supported | 37/48 | 36/48 |
| Positive unsupported | 9/48 | 11/48 |
| Positive uncertain | 2/48 | 1/48 |
| Negative supported | 2/12 | 2/12 |
| Negative unsupported | 10/12 | 10/12 |
| Missing | 0/60 | 0/60 |

The [runner/decide result](H032-reviewer-criteria-correction.json) uses2000 paired canonical-document bootstrap resamples, seed20261106:

- **Primary rejection difference:** +4.167 percentage points,95%CI[−3.922,+12.500], not the predicted decrease; signature fails (`min_effect=0`).
- Supported-positive acceptance: −2.083 points,[−11.111,+6.977]; no clear guardrail failure, not noninferiority.
- Negative false acceptance: unchanged2/12; paired count difference0,[0,0]. This is identical judgments on these12 cases, not population safety or REDFM/SREDFM negative calibration.

Before calls, the parent required adverse missingness scoring as an engineering decision rather than an extra missing-rate gate: original missing=0, corrected missing=1 for rejection and negative acceptance. No missing-containing pair can manufacture an improving difference. Raw verdicts remain distinct; with zero missing here the conservative bounds equal the observed quantities. There is no absolute accuracy threshold or language exclusion.

Five control verdicts changed: three supported→unsupported, one unsupported→supported, one uncertain→supported. Their retained reasons concern genre attribution, birthplace specificity, citizenship entailment, division ownership and taxonomic referents. These are source-label disagreements, not independently adjudicated accuracy changes.

## Six development checks

The corrected pass supports Hering's explicit Berlin death and the Italian program's US origin. It still rejects the Assam–Meghalaya border while omitting the opening border sentence. The Greek/French/Polish citizenship cases remain unsupported, now because nationality wording alone does not establish legal citizenship—not because adjectives cannot denote countries. That is a changed rationale, not proven corrected truth; source positives stay unchanged.

These six cases motivated the prompt and lack a fresh original-arm pass. They are neither an unbiased accuracy sample nor deployment proof. In particular, resolving two selected examples does not rescue the failed primary or the persistent border-reading defect.

## Cost, uncertainty and decision

**Actual paired reviewer wall42.121s**,126 item reviews,11 calls, zero format re-asks and zero missing verdicts. Combined160,692 input tokens (7,040 cached),10,926 output;235.563 summed call seconds. The same60 controls cost72,408→73,148 input tokens: **740 extra input tokens, about1.0%**, plus260 extra output tokens. Dollar pricing is unavailable; latency is one concurrent realization, not a benchmark. [Execution receipt](H032-reviewer-criteria-correction/execution.json).

Even this small prompt overhead has no demonstrated quality gain to justify adoption. Retain the original reviewer unchanged; keep the rejected revised prompt only as frozen history. The original procedure is still not approved for automatic negative-label ingestion. Any next option2 decision requires a **different justified reviewer/adjudication mechanism**, a new registration and independent criticism—not revival of H032 or spending three hours on training.

The assessment is small, nested and conditional on exclusions; source labels may be wrong, language counts are two positives each, negatives are KLUE-only, and document bootstrap omits batch dependence, systematic reviewer error and backend variability. No overall accuracy or contamination estimate is established. No GPU, extraction inference, service action, acquisition or training occurred. The assigned no-API verification passed13 tests across three files; no broader checks ran.

## Preserved evidence

- [Exact sample and hashes](H032-reviewer-criteria-correction/sample.json); [original prompt](H032-reviewer-criteria-correction/original-prompt.txt); [rejected corrected prompt](H032-reviewer-criteria-correction/corrected-prompt.txt).
- [Original raw requests, outputs and summary](H032-reviewer-criteria-correction/original-review/summary.json); [corrected raw requests, outputs and summary](H032-reviewer-criteria-correction/corrected-review/summary.json), with each `raw/` sibling retained.
- [Full measurements, paired changes, reasons and cost/provenance](H032-reviewer-criteria-correction/reports/measurements.json); [runner evidence](H032-reviewer-criteria-correction/runner/decision.json).

H029/H030 registrations, wrapper/prompt hashes, votes and computed outcomes are unchanged and reconstructible at their historical pins. H032 uses one shared reviewer implementation with explicit frozen prompt data, not copied reviewer implementations or training compatibility paths.

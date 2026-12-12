# H062 tier 1 (revised registration): result, 2026-11-23

Entry `experiments/ledger/H062-count-node.json`, registration commit `4d15ddc`. The review notes were corrected in `2596df2`; no test changed. Tool: `experiments/tools/h062/count-law.ts`, run locally on CPU (Bun, 36 s). Reports are in `experiments/results/H062/`, the verdict in `experiments/results/H062-count-node.json` (decide.mjs).

The scores of the first registration were produced before the critic review. They are exploratory only, kept in `H062-exploratory-first-registration.json`.

## Verdict (decide.mjs, test 0): SURVIVES
See "Verdict figures" below.

## Order of events and the truncation sensitivity

- **Order.** The verdict was computed at 05:51:17Z, under entry commit `2596df2` (committed 05:51:11Z).
  - That commit's confounders state the fit: teachers by the untruncated NB, calibration and scoring renormalised on 0..capacity.
  - The same commit's review notes list this as a departure of substance from the critic's text.
  - Its tier-1 command does not say "truncated". It was not amended after the verdict.
- **Sensitivity.** This is report only. Tool: `experiments/tools/h062/truncated-sensitivity.ts`, outputs in `H062/truncated-sensitivity/`.
  - Teachers were refitted with the NB truncated on 0..capacity (256, or 512 for a count above 256), as the critic asked.
  - The split, calibration and scoring are the same. The ridge is held at the registered choice, 10.
  - Largest teacher tail mass above 256: 0.00363 (registered fit) and 0.00365 (truncated fit).
  - The paired differences agree to the third decimal:
    - all: −1.346 [−2.884, −0.060];
    - REDFM: −0.778 [−1.553, −0.123];
    - SREDFM: −1.532 [−3.547, +0.105];
    - posterior given the labels: −11.150 [−15.211, −7.159].
  - Same signs, and the same intervals excluding or including zero. The decision is SURVIVES under both fits.
  - These intervals come from decide.mjs's `decide` function in memory. Nothing was appended to the result file.

## Verdict figures

All four numbers below use the 89 audited documents. RPS is against the strict reference, mean per document; lower is better.

| | source-only NB | source + language + bytes NB | difference [95%] |
|---|---|---|---|
| prior RPS, all | 8.47 | 7.12 | −1.35 [−2.88, −0.06] (signature, passes) |
| prior RPS, REDFM (22) | 5.03 | 4.25 | −0.78 [−1.55, −0.12] (guardrail, not failed) |
| prior RPS, SREDFM (67) | 9.59 | 8.06 | −1.53 [−3.55, +0.10] (guardrail, not failed) |
| posterior RPS given the labels, all | 53.4 | 42.3 | −11.2 [−15.2, −7.2] (guardrail, not failed) |

How the laws were fitted:
- The laws are fitted on 4,351 teachers: 450 REDFM and 900 SREDFM exports, plus 3,001 Re-DocRED. No teacher text equals an audited text.
- The language ridge strength chosen by cross-validation is 10, inside the grid.
- Teachers were fitted by the untruncated NB; the largest teacher tail mass above 256 is 0.0036. This is the one departure of substance from the critic's text.

For comparison, the 8064 chain's own free law scores a prior RPS of 48.9 and a posterior RPS given the labels of 159.8. Its free mean is 112.

## The frozen chain and the labelled facts

The ratio here is P(labelled facts | count = c) / P(labelled facts), the H056 free frames' q(c) / p(c). The frames are taken at 8064, without supplied entities, and the event includes the checked negatives.

| | REDFM (22) | SREDFM (67) | all (89) |
|---|---|---|---|
| log10 ratio at the strict count: median [q25, q75] | −7.75 [−22.5, −3.9] | −7.66 [−13.7, −3.7] | −7.75 [−14.4, −3.9] |
| best (min, max) | −1.02, −38.8 | −0.47, −63.6 | −0.47, −63.6 |
| documents with ratio below 1e-3 at the strict count | 17 | 53 | 70 |
| count where the ratio is largest: median [q25, q75] | 249 [228, 256] | 245 [230, 256] | 247 [230, 256] |
| that count over the strict count: median | 32× | 17× | 18× |
| log10 ratio at that count: median | +0.37 | +0.45 | +0.42 |

In plain words: at 8064, a list of the right length almost never contains the labelled facts. On the median document, the labelled facts are 10^7.75 (about 56 million) times less likely at the true count than on average. On 70 of 89 documents the factor is below 1e-3. The model makes them most likely with lists of about 230–256 facts, which is 18 times the true count, at the capacity. On none of the 89 documents is the true count better than average for the labels.

So a count node can set the length, but the frozen chain then cannot produce the labelled facts at that length. Given the labels, the posterior is pulled back toward the capacity even with the cheap count law as prior: posterior RPS is 42 against a prior RPS of 7. The within-count content law of 8064 was trained under the drift. Its facts are spread over long lists: H053's own-slot gold NLL was 23–59 nats per fact, and the drawn slot of a labelled fact moved out to slot 255. A count head cannot repair this. Retraining the content with the count fixed (joint training) is what could.

## What this does and does not show

- **Shown.** Source, language and byte length predict the strict count better than the source mean. This holds as a prior, on REDFM alone, and with the frozen chain's label evidence folded in.
- **Not shown.**
  - Any gain from a network vector (tier 2).
  - Behaviour on sources without teachers.
  - Calibration to the true count rather than the strict proxy.
  - That joint training with the count node repairs the within-count content.
  - Anything about the cut on partial documents.
- **Tier 2 cost**, not started; it needs the GPU.
  - One all-hidden 8064 network pass per teacher document (4,351) and per audited document (230, so both halves have vectors), about 4,600 passes under runner.lock. [INFERENCE: at about 0.5–1 s per pass, 40–80 GPU minutes including load.]
  - The dump needs a small Rust addition: write the pooled document vector, with no decoder change.
  - Then a CPU fit and scoring of a few minutes, here.
  - The registered 150 minutes covers it.

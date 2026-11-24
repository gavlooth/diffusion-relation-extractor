# Follow-up 2 of the H054 timing review: documents with checked negatives shrink too — stopped (2026-11-22)

The owner approved registering this follow-up ("i am fine with both", 2026-11-22). It is stopped before
registration under the diffusion contract (`AGENTS.md`): every way to shrink these documents weakens D4. No ledger
entry is written; it needs the owner's yes to the sentence at the end.

## Why H054 holds them at the cap

On a partially labelled document the attached loss is \(-\log P_\theta(B \mid x_t)\) for the observed event \(B\) of the
approved 2026-11-19 deviations: the labelled facts at their drawn slots, every gap slot avoiding the next labelled
fact, **no slot holding a checked negative**, the tail after the last label unobserved (`rollout_events` sets
`ChainEvidence::absent` on the target, and on the condition when the extra variable is revealed; `absent` applies to
every slot of the chain). The canvas computes positions up to its edge and keeps the rest as one outcome "the list
continues". That is exact for an event that says nothing about the slots past the edge: every hidden leaf and every
normalised row sums to one, whatever the later potentials are (H054 test A, A1 and A2b). Absence of the negatives
does say something about those slots:

\[ P(B) = \sum_z \alpha_{\text{edge}}(z)\,\beta(z), \qquad \beta(z) = P(\text{no slot after the edge holds a negative} \mid \text{alive in } z \text{ at the edge}). \]

\(\beta\) has a closed form on the chain (a backward recursion over the slots after the edge:
`experiments/tools/h054/canvas-negatives-suffix.ts`), but it is a function of those slots' potentials, which are the
head's outputs at slots past the canvas; at \(x_t\) they read the canvas slots' states (D7). Computing them is the head
and the circuit over the cap, the work the cap does today. So no shorter computation keeps the likelihood exactly.

## The two shorter forms and what they change

Finite chain of test A extended to a 4-slot cap, labels on slots 0–1 (canvas), slots 2–3 after the edge, one
checked negative; against enumeration of every list (`H054-negatives-shrink-check.json`, `finite_chain`):

| form | value of \(\log P(B)\) | gradient |
|---|---|---|
| cap (today) | equals enumeration (1.0e−15 relative) | full |
| absence on the canvas only (test A3's event) | +0.054 nats here, \(= -\log(1-P(\text{negative after the edge} \mid \text{placement}))\), 5.3% in this chain | canvas logits differ by 0.0028 (norm; full 1.65); slots after the edge get none (full 0.042) |
| \(\beta\) from the detached all-hidden cap call (already computed for the alignment), held constant | exact only when that call's potentials after the edge equal the attached call's; 0.003, 0.004, 0.012, 0.030 nats for logit shifts of at most 0.05, 0.2, 0.5, 1 | canvas logits exact when \(\beta\) is right; slots after the edge get none |

In the network the two calls differ (the attached pass runs at \(x_t\) with the soft mask and reads revealed fields
across slots), so the second form is approximate too, and in both forms the slots after the edge stop receiving the
gradient that pushes known-false facts out of them.

## Contract

- **D4** (training denoises corrupted states and optimises the clean target's likelihood; S2 Eq. (7), S1 Algorithm 1).
  The approved 2026-11-19 deviations make the target on partial documents the observed event \(B\), with the unlabelled
  slots summed out exactly; the checked negatives are part of \(B\) on every slot. Scoring absence on the canvas only
  removes part of the observed labels from the target; a constant \(\beta\) keeps it in the value approximately but
  trains no slot after the edge on it. Both weaken D4 for these documents. No approved deviation covers this: those
  entries define \(B\), they do not drop part of it.
- **D7** (what the network sees): the canvas slots would read only canvas slots, as they already do for every other
  document under H054 (review, oddity 7). That is H054's own registered D7 touch, measured at its tier 3; it is not an
  approved deviation.

## Information for the owner's answer (not a registered prediction)

With H057's cost model (`experiments/results/H057-canvas-size-packing-tier1.json`), if each document held by
negatives took a canvas drawn from its update's partial documents without negatives
(`H054-negatives-shrink-check.json`, `predicted_saving_information_only`; 95% intervals from the model's bootstrap):

| update | held by negatives | one-call update today (model) | shrink alone | shrink with H057's packing |
|---|---|---|---|---|
| 8018 | 37 of 88 | 371.5 s | 25.0 s, 6.7% [22.6, 28.1] | 20.6 s, 5.6% |
| 8019 | 8 of 52 | 222.5 s | 10.4 s, 4.7% [8.8, 12.3] | 13.1 s, 5.9% |
| 8022 | 97 of 185 | 600.4 s | 9.0 s, 1.5% [7.8, 10.4] | 4.4 s, 0.7% |
| 8041 | 34 of 91 | 416.3 s | 11.7 s, 2.8% [10.2, 13.4] | 9.4 s, 2.3% |

The saving is small because the partial documents without negatives also reach 30–40 blocks by their drawn placement
in nearly every microbatch, so most calls stay long after the shrink.

## The sentence for the owner

"On partly labelled documents that list known-false facts, training would no longer teach the model to keep those
false facts out of the slots after the last labelled fact, only out of the slots up to it; in exchange partial updates
would train about 1.5–7% faster." (D4, S2 Eq. (7) and S1 Algorithm 1; the observed event of the 2026-11-19 approved
deviations.)

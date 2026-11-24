# Slots born during the diffusion: toy of the creation, removal and stop rules. Written before running.

2026-11-24, before `check.ts` exists. CPU, Bun, exact enumeration (dynamic programmes over slot counts; no sampling). Design: `docs/slots_born_design.md` §1 at 3f4bc42. Nothing is tuned after the run.

## The toy

- A document has F true facts. Content is perfect except in (d): a newborn that meets a missing fact holds it.
- Forward: each fact survives at level t with probability 1 − t, nested.
- Creation law q(m | s) for the number m of missing facts. "Trained" means the population optimum of the creation loss over the documents that carry it: the exact posterior P(m | prior, n, t) ∝ prior(F = n + m) · C(n + m, n) (1 − t)^n t^m, computed by enumeration. It is a belief: births follow it, not the true F.
- Reverse, as in the note:
  - Clock t_k = 1 − k/C, with C = 12 unless stated.
  - Creation: none if μ = E_q[m] < 1/2; otherwise b ~ Σ_m q(m) Bin(b; m, β), β = (t − t′)/t. Newborns beyond the true missing count find no fact: they are spare and take EMPTY.
  - Removal: a slot with P(≠ EMPTY) below F*/2 is dropped. In the toy that is every spare slot at the call after its birth (P(≠ EMPTY) = 0), and in (d) every duplicate that has turned EMPTY.
  - Stop: μ < 1/2, and no birth and no removal at this call (with perfect content a kept slot changes only when born or removed).
- Measured per document:
  - calls used;
  - slot-calls (Σ over calls of the slots the call processes, newborns included);
  - facts lost (true facts never born);
  - spare slots born.
- Priors use measured strict-reference means:
  - Re-DocRED-like trusted source E: mean 27.8 (plan §A3, exhaustive documents);
  - partly labelled source P: mean 20.2 (H056 frames, 1,350 strict facts over 67 SREDFM documents);
  - both negative binomial with dispersion 3 (ASSUMED), truncated at 150;
  - label rate on P 0.243 (H056 frames, 381 labelled over 1,569 strict, MEASURED);
  - one length distribution for both sources (ASSUMED).

## Questions and outcomes, written beforehand

**(a) Exactness and the true count.**
- (a1) With the plain exact reverse (no μ gate, no early stop, no removal), the total trajectory mass is 1, and the final slot count has exactly the prior's law (within 1e-9). With F known (point prior), the final count equals F with probability 1.
- (a2) With the note's rules, the same quantities are reported, together with the facts lost to the gate and the early stop, averaged over the prior.
- Fatal flaw: (a1) off by more than 1e-9.

**(b) Content-only partly labelled documents do not move the creation law.**
- Mix: 13 P documents to 1 E document, P carrying no creation loss. The fitted law must equal the E-only law: fatal flaw if any difference is above 1e-12.
- Reported beside it, the harm this avoids: P documents trained with the false target "no labelled facts remain" (their labelled facts taken as the whole list), with a law that cannot tell the sources apart. Reported: the mean final count on E and on P against the truth.

**(c) Transfer to a source the law never trained on.**
- (i) The law cannot tell the sources apart: P ends at E's law. Reported: P's bias in mean final count.
- (ii) The law sees the source, but P's part is untrained: undetermined (whatever the initialisation gives).
- (iii) P's strict audit lists as reference, 115 fit-half documents: P ends at its own law. Reported: the standard error of P's mean from 115 documents.
- This is a size, not a pass/fail.

**(d) Duplicates.**
- Setup: a newborn copies an existing fact with probability d (when one exists), otherwise it fills a missing fact. A duplicate turns EMPTY with probability 0.5 at each later call and is then dropped. F is known exactly (5 and 20); d ∈ {0, 0.1, 0.3}; C ∈ {12, 24, 48}.
- Two laws:
  - (L1) reads the document and the number of kept slots only: m̂ = F − kept slots;
  - (L2) reads slot contents: m̂ = F − distinct facts covered.
- Reported: final coverage / F, births / F, calls.
- Outcomes:
  - Fatal flaw (loop): under L2, births per fact grow from C = 12 to C = 48 while coverage stays flat.
  - No effect (reading contents adds nothing): L2's coverage equals L1's at every d > 0.
  - Also fatal: L2's coverage below L1's at some d.

**(e) Calls against the number of facts.**
- F known, F ∈ {0, 1, 2, 5, 28, 100, 202}, C ∈ {12, 24}.
- Reported: expected calls used, slot-calls, mean and 99th-percentile births per call, coverage at the end, and coverage with one birth per call.
- Fatal flaw: coverage below 1 at the end under the exact law with F known, or any document using more than C calls.

**(f) Three closing mechanisms**, on documents drawn from E's prior (F uncertain), C = 12, compared by facts lost, calls and slot-calls:
- (i) the note's formula, births drawn; (i′) the same with the rounded mean, b = round(βμ) when μ ≥ 1/2;
- (ii) a diffused count of slots to open: a law of the total N, births toward N − n. Expected identical to (i) when exact; then it adds a variable at no gain;
- (iii) a separate stop classifier: the exact P(m = 0 | s), stopping when it exceeds 1/2 (its own best decision under 0/1 loss), with (i)'s creation rule beside it.
- Kept: the mechanism with the fewest facts lost per call spent. If two tie on facts lost, the cheaper one. (ii) and (iii) also cost a model part that (i) does not.

## What the toy leaves out

Content: it is perfect except in (d), where duplicates follow a fixed probability instead of a model. There are no field reveals, so "no kept slot changed" means "no birth and no removal". Priors are negative binomials with measured means and an assumed dispersion. Sources differ only in their mean. The law is the exact posterior, a population optimum: no network, no finite data except the standard error in (c)(iii).

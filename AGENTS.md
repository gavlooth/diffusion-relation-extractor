# Engineering rules

- Keep one current implementation. Replace superseded mechanisms instead of adding parallel paths, compatibility flags, or fallback modes.
- In the same change, remove obsolete callers, helpers, configuration keys, tests, and documentation. Restore historical behavior from commits, not dormant code.
- Before a redesign, name the mechanisms it deletes or consolidates. Prefer rewriting the existing implementation to adding another layer around it.
- Introduce an abstraction only for actual reuse, not hypothetical future flexibility.
- Preserve correctness and essential validation. Debloating is a maintainability rule, not a net-line-count target.

# Experiments

- Every model or training idea follows `experiments/README.md`: commit a pre-registered ledger entry, get an independent `falsification-critic` review, run the cheapest tier first with `experiments/tools/runner.mjs`, and accept only the verdict computed by `experiments/tools/decide.mjs`.
- Do not build a mechanism or start a long training comparison before a cheaper tier survives. Killed ideas stay killed; a new mechanism needs a new entry.

# Diffusion contract

- The relation head is soft-masked diffusion with the Codpula circuit. `docs/references/soft_diffusion.md` holds its sources, the properties D1–D10 and the owner's decisions. Read it before changing the head, its training objective, its extraction loop or their documents, and give it to every implementing, reviewing or critic agent.
- No change may remove or weaken a listed property. If a change would, stop and tell the owner in one plain sentence what the model would stop doing (for example "training would no longer show the model partly hidden gold fields, so later steps cannot learn to use earlier ones") and which property and source it comes from. Only the owner's yes to that sentence allows it; record the date and the owner's words under "Approved deviations" in that file. Approval of a mechanism swap, a speed fix or a cleanup is not approval to lose a property.
- Do not delete a paper reference, a pinned code commit or a "must" requirement from the documents as part of a rewrite or cleanup. Superseded text moves to the history section of the reference note.
- Every validation table shows first-step and last-step numbers side by side (D9). Report absent or harmful refinement benefit immediately, with measured uncertainty and cost. Verify corrupted-state training, revisable soft inputs, cross-slot communication and circuit-only output separately from quality: a flat metric must not be hidden, and a single noisy checkpoint must not redefine the mechanism. Deployment decisions follow the registered experiment protocol.

# Faithful first

Set by the owner on 2026-11-20.

- Build each mechanism as its source paper states it (S1, S2 and the other sources in `docs/references/soft_diffusion.md`). Depart from the paper only where this task makes the paper's form impossible: fields per fact instead of tokens, pointers into the source text, a set of facts of unknown size, EMPTY, partial labels, supplied entities or ontology. Mark each such departure in code and documents as a necessary adaptation and name the task fact that forces it.
- Anything beyond a necessary adaptation is an extra adaptation. An MLP may be added for one. Be generous with it: give it the inputs, depth and width the job plausibly needs, judged by return on investment, and never choose the smallest that could work. Size it by judgement, not by a campaign of sizing tests. It is allowed only while the model stays a true diffusion: a forward corruption of clean fields, a matching reverse process, and an exact normalised circuit joint as the denoiser's output.
- Do not hard-code a number that a learned parameter or a derived quantity can decide. Thresholds, counts, rates and strengths are learned, derived from measured data by a stated rule, or taken from the paper with its citation.
- A mechanism that misbehaves is diagnosed and fixed, not removed. Until the architecture is stable, a flat or lower metric is a pathology to explain, not a reason to revert.

# Design freeze

Set by the owner on 2026-11-21. The relation head's design is frozen as built on branch `run-hardening`; it is not yet shown to work.

- No structural change to the head, its training objective or its extraction loop while run H053 trains. Bug fixes only, and each commit says which fault it fixes.
- Any new mechanism or parked extra (training on the model's own draws, revision across completed blocks, others) follows `experiments/README.md` again: ledger entry and critic review before building.
- The design counts as stable when trained validation tables show, beyond the validation set's measured noise: the own-slot gold likelihood falling, the drawn fact count moving toward the gold count, and the last call no worse than the first. Until then a failure of one of these is a pathology to diagnose, not a reason to revert.
- Placeholders to be set from a trained checkpoint by their stated rule, not by hand: the dependence threshold (0.05), calls per block (8), trajectories per document (4).
- Owed: the exact form of the partial-label alignment draw that cannot drop a labelled fact (such batches are skipped and counted meanwhile). Slot count (256) and span width (28) are measured in `docs/faithful_head_plan.md` and left for the owner.

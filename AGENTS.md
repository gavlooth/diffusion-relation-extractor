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

# Relation head under development

2026-11-24: The owner lifted the H053 design freeze. The relation architecture is not stable. The current head is a baseline, not a design that later work must preserve.

- Structural changes to the head, its objective and extraction are in scope under the diffusion contract and `experiments/README.md`. The H053 bug-fixes-only restriction no longer applies.
- Report gold likelihood, fact counts and first- versus last-call quality as evidence, not an automatic declaration of stability.
- Placeholders to be set from a trained checkpoint by their stated rule, not by hand: the dependence threshold (0.05), calls per block (8), trajectories per document (4).
- Owed: the exact form of the partial-label alignment draw that cannot drop a labelled fact (such batches are skipped and counted meanwhile). Slot count (256) and span width (28) are measured in `docs/faithful_head_plan.md` and left for the owner.

# Working autonomously and experiment size

Amended by the owner on 2026-12-03: "the rule against runtime was meant to avoid breaking healthy training, which is not now ... it shouldn't apply when fixing training".

Set by the owner on 2026-11-26.

- The ask-before-training rule below exists to protect a healthy training run. Training is healthy when its validation quality is at or above its earlier level beyond measured noise. While it is not healthy, work that fixes training is exempt from that rule: the running training may be paused, stopped or restarted on a fixed build, and no go from the owner is needed. Say in the report which run was paused or replaced and how to resume it; keep its snapshots. Experiments stay at most 20 minutes in every case.
- Work autonomously: design, test, decide and proceed without asking. Ask the owner only before weakening a listed property (D1–D10), before starting training that replaces a healthy run, and before deleting untracked files or anything a commit cannot undo. Report results and decisions; do not ask permission for a step a commit can undo.
- No experiment may take more than 20 minutes from start to a readable result, counting build, setup, the run and its scoring. No multi-hour runs. If a question cannot be answered inside 20 minutes, shrink the test (fewer documents, saved outputs, an offline replay) or do not run it. Training is the only exception; it needs the owner's go only when it replaces a healthy run.
- Cheapest evidence first: saved outputs and offline replays before any new run; a look of a few minutes on a few documents before any tooling or review is built around an idea.
- Scoped tests and stable build path (owner, 2026-12-01): run only the unit tests covering crates and modules changed since the last passing commit; do not re-run unchanged slow CPU suites (such as `extract::tests` or `triplet::tests`) that already passed on identical code (cite the passing commit). On `dgx-christos`, build from one fixed source directory path (`~/dre-scratch/experiments/work/src` with the shared `CARGO_TARGET_DIR`) instead of creating a new path per hypothesis so Cargo never invalidates vendored crate hashes and triggers full vendor rebuilds.
- Ledger entries and the independent critic review stay; they are sized to the test: one critic pass that returns exact changes. No further review rounds unless the mechanism changes.
- Correctness before speed. Do not optimise speed while the model's output is wrong. Raise speed only when something is pathologically slow.
- No hand-set numbers. Every threshold, count, rate and strength is derived from a quantity the method already computes, learned (an MLP is allowed and is sized generously), or taken from a source paper with its citation. A placeholder constant is a defect to remove, not a value to tune.
- The model stays a diffusion: a forward corruption of clean fields, a matching reverse process, and an exact normalised circuit joint as the denoiser's output (see "Diffusion contract" and "Faithful first").
- When a cheap test fails an idea, record it in the ledger and the session report so it is not retried.
- Assume the owner is away: these tasks take long. Never wait for him on anything a commit can undo. When a task is finished, go to the next one; when nothing else is open, resume training (owner, 2026-11-27: "if you dont have anything resume training, we should be close"). That is his go for training on the current line; it still does not cover weakening a listed property or deleting what a commit cannot restore. The owner's go is not needed to train a fix while training is not healthy.

# Cost before build

Set by the owner on 2026-12-04, after three heavy head designs were built before their cost was known.

- Before any mechanism is built, measure whether it can run: a timing with random tensors of the real shapes, at the largest sizes the model allows and on the hardest batches seen, forward and with gradient, giving seconds and peak memory beside the current build's seconds per training update and per extraction. This comes before the quality tests of the entry, and the entry lists it as its first test.
- The worst case decides. One batch or one document that fits is not evidence that training fits.
- Every design brief names the code facts it relies on (which tensors are per slot, per document, per role; which are dense; where a normaliser is taken), and the implementer confirms each from the code with file and line before the entry is registered. A design whose stated code fact is wrong goes back to its author before any work.
- An arithmetic cost estimate from a reviewer that says a design is many times the current cost is treated as true until a timing shows otherwise.

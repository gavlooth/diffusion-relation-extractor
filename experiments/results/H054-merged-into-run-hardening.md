# H054 growing canvas: merged into `run-hardening` (2026-11-24)

The block canvas of `learned-canvas` (6afbe06 open canvas end in the chain circuit, 73a4b01 training passes on each
document's canvas, a49cdd2 extraction grows the canvas by one block) is merged into `run-hardening` on the owner's
instruction ("have it merged", 2026-11-24; first "have it on", 2026-11-22; both recorded under Approved deviations in
`../../docs/references/soft_diffusion.md`). Every document gets only the blocks its slots need; extraction grows the
canvas by one block while the list continues. The power-of-two grouping and the cap-width variant were dropped on
2026-11-22 and are not part of the merge.

What is not known or not solved, in plain words:

1. **Exact only when the labels say nothing about slots past the canvas edge.** A document whose labels do say
   something there keeps the full set of slots: documents with checked negatives stay at the cap, because "no slot
   holds a negative" covers every slot (`H054-negatives-shrink-stop.md`).
2. **Its effect on quality has never been measured.** H054's later tiers never ran. The one training run that had the
   canvas, faithful-run-3, also had another change (the labelling factors of H056) and collapsed, so it says nothing
   about the canvas alone.
3. **H054 has no verdict.** The ledger entry stays `registered`; nothing here computes or changes a verdict.

Measured speed: `H054-timing-review.md`.

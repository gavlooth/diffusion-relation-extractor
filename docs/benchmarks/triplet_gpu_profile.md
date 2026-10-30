# Historical B1/B2/B4 triplet-objective profile

> **This is historical evidence, not an executable/current GPU plan.** New packing
> budgets and the six-saved-update acceptance contract are defined only in
> [`triplet_packing_gpu_plan.md`](triplet_packing_gpu_plan.md). Do not execute any
> archived commands or use old output/unit names from this record.

The first recorded immutable-checkpoint profile window is
`local://gpu-window-20261030.md`. It ran objective/backward physical profiles but
never loaded or stepped the optimizer; it therefore measured neither real
optimizer throughput nor a trained save/native resume.

Later warm work is recorded in `local://gpu-window-warm-20261030.md` and
`local://gpu-window-warm2-20261030.md`. The first byte admission failed on an
I64-to-I32 conversion at a raw-coordinate tensor constructor (not a flattened
kernel address or numerical mismatch). That correction subsequently passed the
byte gate in 6.90 s. Its categorical CDF gate then failed after 0.62 s in a
zero-rank/reshape contract path; no later shared-root gate, import, profile or
triplet training ran in that attempt. These CUDA outcomes are historical and do
not qualify a different source revision.

A later real-training run, `local://gpu-window-warm-20261030.md`, produced four
saved updates. Its actual workload, phase and memory evidence is summarized in
the canonical packing plan and `local://triplet-packing-analysis.json`. Its
unsynchronized phase durations are host wall/enqueue time plus encountered
readbacks, not isolated GPU-kernel latency; nested phase times overlap. The
measured process-lifetime allocator high water is not a per-step memory estimate.

Future work must retain immutable step-9646 source provenance, separately import
a fresh run under the candidate training options, use the approved aggregate
padded-token/slot budgets, keep existing allocator reserve/recovery, record actual
B/T/Q shapes and data-dependent C/G/A work where emitted, and prove each required
update is checkpointed. Old document-count split/cap procedures are superseded;
no independent max-documents packing cap is part of the current normal-path
contract.

Prior run directories are read-only evidence. Use only the canonical plan's
fresh `packing-20261030` output path after explicit exclusive-window authorization.
All GPU work must preserve stop exclusivity, checkpoint-pinned guard recovery,
the 30-minute stop-to-active limit, and the plan's six **saved** optimizer-update
acceptance requirement.

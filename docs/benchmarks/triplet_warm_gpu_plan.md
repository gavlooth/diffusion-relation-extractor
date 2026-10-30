# Historical warm-window outcomes — superseded plan

> **Do not execute commands from prior revisions of this file.** The canonical
> future GPU procedure is now
> [`triplet_packing_gpu_plan.md`](triplet_packing_gpu_plan.md), using the
> `max_padded_tokens=4096` / `max_padded_slots=8192` physical budgets and requiring
> six saved real optimizer updates inside a 30-minute stop-to-active lease. This
> document retains only failed-attempt evidence; it is not a launch plan.

## Source-level CPU preparation history

The original byte-kernel failure at source `66c280f8` was an i64-to-I32 tensor
creation conversion for a raw-coordinate tensor constructor, not a flattened
kernel/device address overflow and not a numerical mismatch. The corrected
explicit-I64 creation path was exercised by the later byte gate.

The subsequent index-fix window at source `7b0f2cc9` passed the exact byte gate in
6.90 s, then its categorical CDF gate panicked in the zero-rank/reshape contract
path after 0.62 s (`cubecl-zspace` reshape, `Tensor::reshape`, categorical at
`crates/dre-relations/src/circuit_sample.rs:128:54`). That is a shape/rank-contract
failure, not a numerical comparison result. No shared-root gate, import, physical
profile or training ran in that attempt. Zero triplet optimizer updates were
completed or saved. The completed run history is
`local://gpu-window-warm2-20261030.md`; its service-recovery record observed v10
checkpoint 9748 and installed pin 9747, which are historical, not future pins.

CPU-side candidate requirements were subsequently refined to native rank-three
`[B,Q,0]` / `[B,Q,1]` residual views across metadata, backend and wrapper. The full
byte, CDF and shared-root admission bodies must execute on CPU CubeCL/LLVM Fusion
with the same fixtures; inspect executed Custom IR, guarded sparse/empty CDF paths
and buffer liveness. Keep explicit I64 raw-coordinate construction and the
package-wide kernel-index regression. This is preflight evidence only; it does not
claim CUDA success. No failed GPU test should be rerun during CPU-side preparation.

## Historical warm window and packing facts

The four-update real training measurements and unsynchronized phase record are
retained in `local://gpu-window-warm-20261030.md` and
`local://triplet-packing-analysis.json`. A later stopped service during OOM replay
exited 70 and remained `failed` with MainPID 0 and no GPU compute process. A
successful `systemctl stop` or a `failed` state alone is not proof of exclusivity;
the canonical packing plan requires unit/process/GPU inventory checks before
launch, resetting failed state only after absence is established, then verifying
`inactive` before any GPU work.

All earlier attempt trees are evidence and must not be overwritten:

- `/home/christos/dre-scratch/triplet-runs/profile-20261030/`
- `/home/christos/dre-scratch/triplet-runs/warm-20261030/`
- `/home/christos/dre-scratch/triplet-runs/warm-index-fix-20261030/`
- `/home/christos/dre-scratch/triplet-runs/warm-rank-fix-20261030/`
- `/home/christos/dre-scratch/triplet-runs/train-rate-20261030/`

The next assigned experiment is the fresh
`/home/christos/dre-scratch/triplet-runs/packing-20261030/` root, not any of the
historical paths above. Follow only the canonical packing plan for budget,
exclusivity, checkpoint validation, dynamic guard-pin restart, deadlines and
acceptance. A partial run or six unsaved step rows is not a six-update success.

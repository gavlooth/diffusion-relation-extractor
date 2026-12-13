# Historical plan superseded by [nine refinement calls](references/level_clock_and_stop.md)

# A private memory for stopping

The goal is to learn whether another stretch of refinement improves the final
facts. H191 found that activity often resumed after a quiet call. Its saved
traces do not include the result of finishing at every intermediate call.
H190 found very few labelled decisions to continue. Neither finding establishes
a quality gain from recurrent memory.

## Implementation order

1. Preserve the document GRU, count law and initial empty decision. Remove
   count-specific action ranking and the opening projection in the clock.
   The legal count mode decides births. A populated row with mode zero can
   still revise existing facts. Keep machine limits separate from learned stops.
2. Compute the proposed level before stopping. Give a private GRU detached
   document memory, proposed level and the existing per-row scalars, including
   count variance, hidden and held fractions, births, commitments and revisions.
   Replace the stop MLP with a recurrent update and scalar output. Use the
   document width (512 in the working model) to reuse its input projections.
   The GRU gates learn how to combine these signals with earlier calls.
3. Carry state per trajectory, advance only on continuing rows and replay
   detached inputs for gradients through the private GRU. Keep draws,
   compaction, retries and alternative endings independent.
4. Sample an actually reached populated decision where both actions are legal.
   Compare finishing now with continuing at the count mode, holding sibling
   draws fixed. Fit the signed difference in final pooled F1. A quiet call
   alone supplies no label. Keep gold outside the inputs.
5. Transfer compatible parameters and optimizer state from the paused snapshot.
   Preserve the original snapshot for recovery. Never load a count-ranking
   projection as recurrent state.

## Cost and scope

Adding elapsed-time features to the MLP would be cheaper but only summarizes
chosen events. A shared LSTM would replace trained memory for all three tasks
and add a fourth gate. A private GRU isolates the stopping loss and costs
about 1.57 million recurrent weights before subtracting removed layers, plus
2 KiB of FP32 state per active row. These are arithmetic estimates.
Training replay also retains input histories. Runtime and quality are unknown.

This is an extra decoder adaptation under the [diffusion contract](references/soft_diffusion.md).
The forward corruption, soft reverse inputs, cross-slot updates, circuit-only
output and paired role pointers stay unchanged. No fixed inactivity rule is added.

## Before deployment

This source change is unmeasured. Keep training paused. Before starting an
experiment, register the comparison and obtain independent review. Check
checkpoint transfer, gradient isolation, replay and the hardest batches first.
Compare held-out error in predicting continuation benefit against a feedforward
readout using the same reached states. Report first and last F1 and gold
likelihood together, fact counts, calls, latency and peak memory. Judge training
over matched windows and record the launch decision before resuming.

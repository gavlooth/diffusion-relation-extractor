# Level clock and last-call choice

These are extra decoder adaptations to [S1](https://arxiv.org/html/2510.17206v2)
and [S2](https://arxiv.org/html/2610.25723v1), not paper mechanisms. They read the
shared document/trajectory memory outside the denoiser and the circuit. They
replace the half-level/count-growth clock and the previous-quiet-call stop.
Neither changes the last call's circuit revision, fresh draw or forced completion.

## Inputs and outputs

Each readout separately normalizes document memory. Each of twelve scalar
observations has its own memory-width GELU embedding, summed with that memory:
level, log call, room and slot shares, eligible hidden and held field shares,
missing-count zero mass, mean and variance, and log previous births, keeps and
accepted revisions. The previous observations are raw counters, not a quiet-call
flag. Two memory-width GELU layers precede the scalar output. Width follows the
actual document-memory width; there is no narrower hidden layer or second memory.

The clock predicts a decrement fraction. Its complement multiplies the current
level. Only floating-point projection makes the result representably positive
and strictly smaller than the current level. Levels use FP64, including the
count posterior. Projection reserves a positive representable successor for
every remaining machine call, even when the sigmoid saturates.
The stop logit chooses whether the upcoming call is the existing last call.
The operational call ceiling remains independent and retains its separate exit.

## Fixed labels

Partial inventories supply neither label. The clock uses the recorded ordinary
successor's unresolved unsupplied gold fields under training's deterministic
one-to-one placement. Missing facts contribute all five fields. Correct endpoint
fields must share a legal paired mention alias; two incompatible aliases cannot
jointly resolve a role. Supplied fields are excluded, not predicted fields.

For the forward draw's keyed fact lifetime $\tau_i$, an eligible field is
unresolved with probability $\min(1,t/\tau_i)$, including fact deletion. The
weighted mean over eligible gold fields is piecewise linear. The label inverts
that exact curve, then projects into $(0,t)$. It is not the unresolved share
itself. Mean squared error trains the next/current ratio, preserving D4/D5.

A stop label forks one frozen state and cloned random generators. Branch A
finishes now. Branch B makes one ordinary call and then finishes. The branches
share their first call's keys; only B advances to the extra call. Circuit
completion is unchanged. Stop is right exactly when B contains no distinct
labelled fact absent from A. Alias matching deduplicates identities. Lost right
facts and false additions/removals are recorded separately. Binary cross-entropy
trains the logit. Rows without two calls of machine room are unknown. The forks
run sequentially and share immutable encoded source tensors.

The attached training read consumes the count memory's full recurrent replay.
Targets and continuations have no gradient. Extraction and own-state rollouts
use the same `ReverseProcess` read and completion path (D6). The circuit still
supplies facts, EMPTY and scores (D8); supplied values and source bytes stay fixed.

## CPU measurements on three documents

On dgx, with two CPU threads and a 20 GiB process limit, the two 512-wide heads
with twelve scalar lifts took 0.00263/0.00317 s forward and 0.00719/0.00668 s
forward plus backward at 3/11 document rows. These readouts add no slot/token axis.
On the real 202/326/298-token documents, the first nine paired decisions took
0.206–1.247 s before replacing births, beside 0.221–0.851 s per ordinary call.
The source/relations encoding was cached; peak process RSS was 5.13 GiB.

The startup fit used all 56 recorded calls: documents 0/1 for fitting and document
2 held out. With the count/memory fit fixed, 512 full-batch updates at the saved
optimizer rate (0.0002) took 10.61 s. Clock ratio mean absolute error fell from
0.07932 to 0.000656 on 40 fitting calls and from 0.10391 to 0.009019 on 16 held-out
calls. Largest held-out ratio error was 0.03009: startup is approximate, not exact
trajectory parity. Old stop agreement rose from 5/40 to 40/40 and 3/16 to 16/16.

The first paired-label check exposed the one-call horizon's known limitation:
with the old opening cap, eight of nine early states, including all three empty
starts, said stop. Those labels were not fitted. Repeating the same nine frozen
states with count-law MAP births changed all nine labels to continue; the extra
call added 1–6 labelled facts. Agreement on one-call labels does not measure
delayed recovery over complete trajectories.

The real-label fit used only the first three pre-opening states of each new
count-MAP/startup-clock trajectory. Before those calls, slot counts were
0/33/147, 0/30/144 and 0/33/147. No later inflated state supplied a fitting label.
Two of nine labels said stop (document 1, calls 2/3); all three empty starts said
continue. Three recorded-terminal pairs were collected separately but not fitted.

With documents 0/1 fitting and document 2 held out, 512 updates took 8.76 s.
Clock ratio error fell from 0.39274 to 0.00808 on six fitting decisions and from
0.36430 to 0.06142 on three held-out decisions. Stop agreement was 6/6 and 3/3;
held-out Brier error was 0.00947. These tiny fitted/held-out counts are descriptive,
not evidence of improved whole-trajectory quality.

The post-opening label pairs cost 3.45–45.34 s on CPU. The slower grid fitted to
the old clock exposed over-opening: one 34-fact document grew through
33/147/217/255/256 slots in five calls. Collecting every later paired label was
stopped; those later states were not fitted. The count memory and these readouts
must be refitted together if the count-memory weights change.

Whole-trajectory first/last right/wrong counts, fixed/re-matched gold likelihood,
realized calls, GPU peak memory, and the three hardest training batches remain
unmeasured for this isolated change. These fits establish neither extraction
quality nor the largest training shape's memory requirement.

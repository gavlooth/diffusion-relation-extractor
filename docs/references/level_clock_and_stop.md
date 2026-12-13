# Opening actions and diffusion level

These are extra decoder adaptations to [S1](https://arxiv.org/html/2510.17206v2)
and [S2](https://arxiv.org/html/2610.25723v1), not paper mechanisms. They read the
shared document/trajectory memory outside the denoiser and the circuit. They
replace the half-level/count-growth clock and the previous-quiet-call stop.
Neither changes the last call's circuit revision, fresh draw or forced completion.

## Inputs and outputs

The clock concatenates document memory, the normalised pools and raw scalars that
start the document memory's current read (not the memory's own scalar lifts), the
legal count distribution and its GELU projection. Memory, count law and projection
are brought to unit RMS on their own so that no block's units set the scale of
another (the count law's probabilities sit near 10⁻³, the logarithmic counts near 5). It also retains the following
observations alongside separate two-layer GELU lifts of related groups, 32
channels for a group of one or two values and 48 for more, each at unit RMS.
Level, log call, room and slot shares, eligible hidden and held field shares,
missing-count zero mass, mean and variance, and log previous births, keeps and
accepted revisions. The clock sees how much the expected missing share
and eligible hidden share fell on the previous call, and how much smaller
each reduction was than the one before. Absent differences start at zero.
New openings can increase hidden share, so these changes are evidence for
the decision and never force a stop. The clock uses two memory-width GELU layers and predicts a
decrement fraction. Its complement multiplies the current
level. Only floating-point projection makes the result representably positive
and strictly smaller than the current level. Levels use FP64, including the
count posterior. Projection reserves a positive representable successor for
every remaining machine call, even when the sigmoid saturates.

## Initial slots and later actions

[H188](../initial_slot_count.md) gives the initial opening to the count
network. Each row with zero existing slots uses the first maximum of its
legal count distribution. A positive count opens that many slots. A zero
count finishes naturally. The test uses physical slots because a corrupted
training row at call zero can already contain survivors. A slot predicting
EMPTY also counts as occupied. The circuit still decides every fact.

Once slots exist, each call opens the legal count mode, including on the
terminal call. A zero mode leaves existing slots available for revision.
The ninth call completes the document unless a smaller operational limit
applies. Nine is the midpoint of the requested eight to ten calls. Training
samples a prefix uniformly from zero through eight when all calls are available.

## Forward-equivalent clock

Partial inventories supply no clock label. The clock uses an ordinary successor's
unresolved unsupplied gold fields under training's deterministic
one-to-one placement. Missing facts contribute all five fields. Correct endpoint
fields must share a legal paired mention alias; two incompatible aliases cannot
jointly resolve a role. Supplied fields are excluded, not predicted fields.

For a surviving fact at level \(t\), let \(u=t/\tau\), where \(\tau\) is the
fact's keyed lifetime. The relation is hidden with probability \(u\). Sorting
the two role reveals hides the start with probability \(u^2\) and the end
with probability \(2u-u^2\). Both sides together still contribute \(2u\);
one eligible side uses its own curve. A deleted fact contributes every eligible
field. This measures a paired reveal, not two independent aliases (D11).

The label inverts the resulting piecewise quadratic unresolved share, projects
the level into \((0,t)\), and trains the next/current ratio by mean squared
error. It does not use F1 to assign a diffusion level (D4/D5).

## History — learned stopping before H194

Once slots exist, the legal count mode supplies the proposed opening count.
The [private stop GRU](../stop_gru_plan.md) reads the detached features above
and the clock's hidden vector, proposed next level and its GELU projection.
Its previous state, joined with the clock's read of the current call, queries
valid slot memories; on the first call with slots the previous state has seen only
the empty canvas. The same attention weights read field-law statistics, keep
probabilities (the sigmoid of the keep logits, which reach about ±20) and
decisions, revision probabilities, attempted fields and acceptance. The clock's
read, the next-level lift and the pooled slot memories enter at unit RMS. The keep network separately attends to other
slots of the same trajectory, excluding itself. Positive predicted benefit continues, including
refinement with zero openings. Other scores finish. Only continuing rows
advance private memory. A machine limit still forces completion.

### Paired stop supervision

Sample uniformly among reached populated calls with room for another call
on the selected trajectory. Compare immediate finish and continuation at
the mode from copies of that state with identical sibling draws. Replaying
the selected prefix trains the private GRU by squared error on final pooled
F1 after continuation minus final pooled F1 after immediate finish.

[H192](../../experiments/results/H192-next-stop-label.md) adds an example
when the first populated decision stops and the ordinary continuation would
stop again at the next decision. If another ordinary call is legal, copy the
successor state and draw stream. Compare the same terminal result used above
with continuation from that copy under the policy. Reuse the siblings and
the private recurrent prefix. Average both squared errors, including ties,
so one sampled occurrence keeps its original weight. This training-only
adaptation leaves natural extraction and forced completion unchanged.

## History — joint opening scores and paired action supervision

Once slots exist, [H185](../../experiments/results/H185-joint-opening-actions.md) replaces the
independent stop decision and automatic mode opening with one choice. FINISH
has value zero. CONTINUE(0) refines the existing canvas. CONTINUE(n) opens n
new slots and refines. All counts through the remaining room compete. The
unknown fact inventory keeps its own count likelihood and supplies a detached
distribution p over this range.

The score for n starts at the signed continuation estimate plus p(n) minus
the largest mass. The learned correction reads the entire posterior as a
weighted mean of count embeddings. Embeddings use log(1 + n) and whether n
is zero. Memory and the posterior produce coefficients for the embedding
and for the local mass, cumulative probability and remaining tail. The
embedding dot product is scaled by the square root of the memory width.
These extra projections and the clock's opening projection start at zero,
preserving the old mode score and level on checkpoint migration.

On a populated row a tie at zero finishes (D10). Tied best continuations prefer
the mode, then the smallest count. At the machine limit only the mode and
legal finish compete. A natural finish opens nothing. A ceiling completion
opens the mode. Both retain circuit revision and the final draw. Training
and extraction use the same choice (D6).

The clock uses the selected continuation count. For a natural finish its
ordinary training comparison uses the inventory mode. Each alternative
continuation gets its own clock evaluation before any new slot is drawn.

Select a fully labelled own trajectory and draw among its positive exposure
indices before the machine limit, independently of its realized length.
Skip an empty candidate list. Use an earlier natural finish only when slots
exist. This rule also applies to a trajectory whose ordinary exposure has
already ended. Empty rows learn through the existing count likelihood
where a complete inventory fits. Never move a skipped comparison to a later call.

Remove the chosen action. A keyed draw chooses uniformly among the remaining
legal kinds of action (finish, refine, open). For an opening, each possible
inventory k distributes its mass uniformly among its positive prefixes.
Thus count n receives the sum of p(k)/k over k ≥ n. Compute in log space,
exclude the chosen count and renormalize. Skip if no alternative remains.

Clone the pre-call row and draw stream. Run the alternative and follow the
policy thereafter. Reuse executed policy calls for the chosen action and run
the missing suffix. Score both terminal draws with the same independently
completed siblings, proposed-entity linker, legal projection and evaluator.
Fit the alternative score minus the chosen score to the corresponding signed
difference in document F1 by squared error. Replay detached count inputs to
train shared memory. Choices, count probabilities, suffixes and rewards
carry no gradient. Count likelihood, denoising and paired revisions retain
their own objectives (D4, D6, D8, D11).

The action report uses −1 for finish and the opening count for continuation.
It records both decisions, right/wrong/missed counts, exits, ceiling use,
suffix lengths, reused calls and elapsed suffix and pooling time. H185
retains the H182 sampling lottery below. Two continuations can both need
full suffixes, so the worst case before reuse is (T + 1) × C calls with T
trajectories and a machine limit of C calls. The old timings cannot predict
the current training cost.

## History — joint choice on empty rows

H185 also ranked opening counts on empty rows, excluding finish and
zero-opening refinement when the mode was positive. The action lottery
included call zero. [H187](../../experiments/results/H187-action-attribution.md)
found that the learned scores overrode a larger mode with one slot
on 32 of 60 initial calls. H188 replaces that part of H185.

## History — binary finish decision and mode openings

The stop head predicts by how much another ordinary call is expected to change
the finished answer's F1. A zero or negative prediction finishes the trajectory
when slots exist or the count proposal is zero. At equal expected quality the
shorter available route wins (D10).

The task has an unknown number of facts, so the circuit starts with no slots.
When that state receives a positive count, the proposed slots must reach the
circuit before a natural stop can end the trajectory. The circuit can still
choose EMPTY for every slot (D8). A machine limit reached on that opening
uses the existing call-cap completion. Once slots exist, later count proposals
cannot prevent the learned stop. Training and extraction share this rule (D6).

### Terminal advantage

Only a trusted complete inventory, including an explicitly empty one, can
supply a stop label. First pick an own-trajectory call without inspecting its
future. Each selected document draws one index from the nested retention
candidates plus the initial call, excluding the last machine call. If the
policy takes a natural stop sooner, probe that decision before drawing its
answer. If the selected state has no slots and a positive proposal, finishing
is unavailable. Skip that comparison without moving it to a later call. A
call at the machine limit may complete a continuation but cannot start a probe.
The retention sampler still attaches its own uniformly chosen realized call
for the denoiser; that later choice has probability \(1/L\) on a trajectory
of length \(L\) and does not decide which stop returns are used.

Compare two outcomes from the same pre-opening state and random stream:

- **Finish now.** Run the natural terminal call, which opens no slot, revises
  held values and makes the circuit's final draw.
- **Continue.** Take one ordinary call even if the policy wants to stop.
  Then follow the current policy to its own terminal call. A call-cap
  completion can still open the count head's ordinary number of slots.

Reuse ordinary calls and the parked generator from the already executed own
trajectory. If retention stops searching before the policy's terminal call,
run only the missing suffix. Score only the two completions; independently
complete each sibling trajectory once and hold its draw and scores the same
for both answers.

The production proposed-entity linker, pooled legal projection and evaluator use
the drawn facts and their circuit scores, not the held state. The stop target is the
continued answer's document F1 minus the finish-now answer's document F1.
Mean squared error learns its conditional expectation, not the fraction of
trials that win or the best observed future. There is no per-call price and
no reward for births, retries or commits by themselves.

The stop readout replays the probe's detached count inputs to train shared
document memory. The clock still trains through the attached count prepass.
Neither reward nor suffix has a gradient. The denoising likelihood, count
NLL, circuit law and accepted role-pair decisions are unchanged (D4, D6, D8,
D11). Negating the old readout's raw output preserves an existing checkpoint's
action preference at startup except that exact ties now finish.

Each sample records the finish and continue counts (so document and summed
counts F1 can be reported separately), the terminal exit, elapsed suffix
and pooled-readout time, ordinary calls reused, births and accepted retries.
For suffixes with no births it also counts revisits to held states; accepted
retries on a repeated state alone do not improve the target.

### Probe cost and sampling

H182 uses a 6.37-second average allowance per logical update. The 37
calibration updates, 12745–12781, averaged 101/37 complete own occurrences.
The slower of two focused wall timings from GPU training was 14.678727
seconds, from the finish-and-suffix interval plus the synchronized sibling and
pooled answer readout. The stop replay and backward have no isolated timing.
The finish-and-suffix timer runs without GPU synchronization and can include
shared rollout work.

For `n` complete occurrences, the logical update draws a keyed lottery with
probability `min(1, n*r)` and chooses one complete occurrence uniformly if it
passes. Only an own occurrence can produce a label. The rate `r` is
`6.37 / ((101/37) * 14.678727341990452)`, or 15.90% per eligible occurrence
before saturation. Physical packing and retry splitting give the same base
lottery and call choice. In the calibration window the rate projects 8.58
attempts and 3.41 focused seconds/update, compared with the earlier rate's
0.78 attempts and the two labels observed under that rate. The same candidate
projects 7.03 focused seconds/update on the four frozen newer updates.

Charging the entire shared own-trajectory and readout phases would project
24.28 seconds/update on the calibration window. Charging full observed
updates would project 38.41 seconds/update. The samples came from the earlier
build. Current marginal cost and the worst shape remain unmeasured. One probe
can execute up to \(1+T C\) calls before reuse, with \(T\) extraction
trajectories and call cap \(C\). See the [H182 result](../../experiments/results/H182-stop-probe-gpu-budget.md).

## History — stopping before the first opening

The previous rule allowed any nonpositive advantage to end the trajectory,
even before a positive count had reached the circuit. At step 12965 it
suppressed all 60 first openings on the 15 full validation documents.
See the [H184 comparison](../../experiments/results/H184-open-before-natural-stop.md).

## History — CPU timing projection

On dgx CPU from a scratch copy of live step 12735, a trusted 100-token document
had 151 canonical source boundaries, seven gold facts, and a 256-slot limit.
With two threads and cached relation definitions, the forced finish-now took
0.43 s. The continuation took 121.99 s through call nine (including its 19.37 s
terminal completion), growing to 251 slots. Three sibling outcomes took
another 181.83 s, and the two
legal projections took 13.05 s: 317.30 s total excluding source encoding,
with 4.01 GiB process peak RSS. The same own suffix took 62.21 s in a separate
run; these wall numbers include machine contention. The probe's paired
counts were \((0,0,7)\) and \((2,31,5)\); its advantage was \(+0.10\).
This is a cost sample, not a held-out quality comparison or a worst-case bound.

The implemented path, re-encoding definitions from the same live weights,
took 0.10 s to finish now and 43.82 s for both own arms through call eight.
Including the three siblings and legal projection, the probe took 214.57 s
wall and 361.39 CPU seconds, with 8.47 GiB peak process RSS including encoding.
Counts were \((0,0,7)\) versus \((2,32,5)\); its advantage was \(+0.0976\).
The rate below uses the slower measured wall time.

The cost comes from the two denoiser passes per call, over the document's
tokens and growing slot chain. Every ordinary reverse call computes the
standard circuit fact scores; only terminal answers enter the stop label.
The linker and solver then see the union of valid spans and draws from all
trajectories (`dre/extract/run.py`, `source_projector`, `readout_projector`).
The new clock label pays for one ordinary call, not the former pair of
terminal calls. No extra source encoding is needed.

In the 20 live updates at 12720–12739, the former joint label phase averaged
6.37 s/update, with 5.05 trusted and 2.60 trusted own documents per update.
Using that allowance and the slower CPU result gave
\(r=6.37/(2.60\cdot317.30)\), about 0.77%. This projected about 0.020 probes
and 6.37 CPU-wall seconds per typical update before reuse credit (4.31 wall
seconds with the faster live-weight measurement).

## History — one-call labels

The original stop target forked one frozen state and cloned random generators.
Branch A finished immediately; branch B made one ordinary call and then
finished. They shared first-call keys. It labelled stop when B had no distinct
new gold identity and trained a binary logit. Alias matching deduplicated
identities; lost right facts and false changes were recorded, not optimized.
It needed room for two calls and shared the immutable encoded source tensors.
The pending alternative `c2e1dcfcf3` instead compared one-step raw tuple F1 but
still could not credit delayed gains or filter invalid answers as extraction does.
The clock formerly used a piecewise linear mean of \(\min(1,t/\tau_i)\) even
when a supplied role side left a single endpoint eligible.

In the saved `real-small-1` third-call fork, the continued arm had the same
two right identities and three fewer distinct wrong tuples before validity
checking. The archive held tuple differences, not circuit scores or full
pooled answers. Replaying those differences alongside the two common right
facts with unit scores and separate mentions removes 8 invalid spans from
finish now and 3 from continue. The production projector and evaluator then
give \((2,17,27)\) versus \((2,19,27)\), an advantage of \(-0.00333\).
That isolates the sign reversal from span legality; it is not a reconstruction
of the historical pooled scored answer.

### Earlier CPU measurements on three documents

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

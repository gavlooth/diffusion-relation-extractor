# H054 growing canvas: review of the six-update timing (2026-11-22)

Subject: timing 2 (remote `experiments/learned-canvas`: `replay2.sh`, `slot2.sh`, `replay2-{pinned,canvas}/run`),
H053 updates 8017–8022 replayed from snapshot 8016: pinned 1,362.4 s, canvas 1,855.7 s. This note asks whether that
is a measurement of the growing canvas, and measures it again. H054's verdict is not computed or changed here.

## Answer

The earlier result mixes three things; it is not a measurement of the growing canvas as designed:

1. **Experiment fault (one-time cost, at least 203 s of the 493 s gap, most of it in 8017–8018).** The pinned arm used
   H053's own binary and so found every kernel in H053's copied cache; the canvas binary is a new build, and the kernel
   cache is keyed by the binary's build id, so it found none: it compiled 1,942 kernels (203 s of recorded compile
   time, plus 309 autotune keys whose time is not recorded), 1,132 of them in its first microbatch. The pinned arm
   compiled none.
2. **Implementation pathology (most of the gap once warm).** The uncommitted power-of-two grouping (one canvas call per
   class of 1, 2, 3–4, 5–8, … blocks) runs 4–7 canvas calls per microbatch one after the other. A call's cost follows
   its longest chain plus a fixed part, and on partial updates nearly every microbatch holds a document at the 40-block
   cap, so the cap-class call alone costs about what the pinned call costs and every smaller call is added on top.
   Warm, with all other work on the machine paused, update 8041 took **550.9 s grouped against 371.5 s pinned: 1.48×
   the pinned time** (per microbatch 1.18–1.71×), with 0.5 s of compile in the grouped run. The committed training
   code (73a4b01, every canvas of a microbatch in one call) took **408.4 s: 1.10×** (per microbatch 0.96–1.24×) under
   the same conditions, so 142 of the 179 extra seconds were the grouping.
3. **Design cost on partial documents with known negatives.** These keep the full cap by H054's rule (absence must
   cover every slot). On 8022, 97 of the 103 documents at 40 blocks are there by this rule and only 6 by their drawn
   placement; on 8041, 34 of 39. While a microbatch holds one such document its circuit runs 40 blocks whatever the
   other documents need, so on partial-only updates a canvas cannot shorten the chain much in any packing.

The remaining 37 s of the one-call code are 16 s of cap work that is the same in both builds (12 s of it the alignment
draw, slower in microbatches 1 and 4 in both branch builds at equal readback counts; not explained) and 21 s in the
canvas passes, which run 40 blocks in every microbatch of 8041 as the pinned code does, on narrower but not cheaper
calls. The one earlier timing
of the one-call code on exhaustive-heavy updates (step C, 8065–8066, both arms cold in a fresh cache, 20 of 34
documents exhaustive, one document at the cap) took 420 s against pinned 759 s.

## 1. Were the arms equal in everything but the canvas?

| | pinned | canvas |
|---|---|---|
| binary | H053's `prod_train` (eb2bfbef, build of run-hardening) | new build (8d3a57) of the branch plus the uncommitted grouping |
| features, environment | `scripts/prod_train.ts`: `--features cuda` build, same GPU environment, fast cores 5–9,15–19, same options | same |
| kernel cache | H053's cache copied in; all its kernels were H053's build: **warm**, 0 kernels compiled | the same copy; keyed by build id, so nothing matched: **cold**, 1,942 compiled |
| order | first (01:57–02:23Z) | after the grouping test (02:23–02:26Z), 02:26–02:59Z |
| GPU | alone (encoder pretraining yielded the lock; no compute process at start) | alone |
| host load (1-min average at start, end) | 2.1, 2.4 | 2.4, 2.5 |
| microbatches | 19, the same packing | 19, the same packing (the planner is unchanged) |

Only the binary and its cache state differ besides the canvas. The cache record (`records/v1/compilation`, one key per
kernel and build id) shows the canvas run's compilations per microbatch: 8017/0 1,132 kernels 101 s, 8017/1 236 / 14 s,
8018/0 189 / 21 s, then falling to 0–11 s per microbatch by 8022 (8022 total 16 s). Per update, canvas minus pinned
against recorded compile seconds:

| update | docs | slots pinned → canvas | pinned s | canvas s | difference | compile s in canvas | canvas calls |
|---|---|---|---|---|---|---|---|
| 8017 | 36 (all exhaustive) | 9,216 → 1,162 | 130.3 | 206.4 | +76.1 | 115.1 | 7 |
| 8018 | 88 | 22,528 → 13,115 | 331.5 | 454.6 | +123.1 | 53.9 | 24 |
| 8019 | 52 | 13,312 → 5,815 | 203.7 | 302.0 | +98.3 | 8.8 | 16 |
| 8020 | 19 (14 exhaustive) | 4,864 → 1,082 | 119.2 | 129.7 | +10.5 | 8.6 | 8 |
| 8021 | 16 (9 exhaustive) | 4,096 → 745 | 66.8 | 69.9 | +3.1 | 0.9 | 5 |
| 8022 | 185 | 47,360 → 31,336 | 510.9 | 693.1 | +182.2 | 15.7 | 30 |

Autotune runs (309 keys) add an unrecorded amount on top of the compile seconds. The canvas arm met 67 distinct call
shapes (11 cap shapes, 56 canvas widths), every one new in that run; the pinned arm met 11.

## 2. Code review of the growing canvas (diff 097427f..a49cdd2 plus the uncommitted grouping)

- **Sequential canvas calls (pathology, uncommitted code).** `rollout` builds one `CanvasCall` per power-of-two class
  and runs the soft-mask first pass, the attached pass and their backward once per call. Per-call first-pass times
  show the cost (timing 4, warm, clean): on 8041 mb0 1.3, 1.5, 4.1, 5.9 s for widths 156, 129, 301, 1,536 against
  6.0 s for the pinned call of width 1,792; a 1-block call costs about 0.2 s, a cap-class call about the pinned call.
- **Host reads per call.** Each call reads back its NLL, byte NLL, revealed mask, soft-mask strength and gates (six
  readbacks): 562–581 readbacks per microbatch against 541; a few seconds per update, minor.
- **Call widths are row sums.** A call is as wide as its widest row's summed canvases, so widths are arbitrary
  integers (7, 13, 97, 309, 999, …): about 4.5 new shapes per microbatch with no sign of saturation (8041 met 22 canvas
  widths, none seen in 8017–8022). Their one-time cost after the first build is small (below).
- **All rows in every call.** A call keeps every row of the microbatch even when its members sit in one row
  (`16x7` for one document): padding, small at these widths.
- Not found: per-document calls, per-document tensor rebuilding (slot plan, context, domains and reference are built
  once per call; `canvas_slots` 2 s over six updates), padding to the largest document of the microbatch in the
  committed code beyond the widest row, microbatches split smaller (the planner and packing are unchanged), lost reuse
  of circuit flows (flows of the calls are summed by `add_flows` from one backward).

## 3. The oddities

1. *Encoder 2.26 → 7.83 s and detached_hidden_step 0.72 → 7.89 s on 8017.* Cache keyed by build id: the canvas binary
   compiled every kernel on first use, the encoder's and the cap call's included (1,132 kernels in 8017/0). From 8018
   on, both phases match the pinned arm within noise.
2. *Backward 20 → 66 s with an eighth of the slots.* Same cause on 8017 (8017/0 backward 50.2 s against 11.0 s while
   its kernels compiled); on 8022 the backward is equal (6.4–6.8 s against 6.4–6.6 s) except where new widths
   appeared. Warm on 8041 the grouped backward is 51.4 s against 33.0 s pinned (1.56×): the backward of 4–7 calls.
3. *Different binaries, cache.* Confirmed and quantified above; the cache copy cannot warm a different build.
4. *Grouping test 92.6 s first against 28.3 s second.* That test's binary (library-tests, new build) compiled 946
   kernels (71.4 s) on its first run: one-time cost of a new build, not of a shape. "No gain when warm" is expected:
   the measured microbatch held one document, so both groupings made the same single call.
5. *The test's panic.* The check (`grouped calls > 1, one-call calls = 1`) is right; the setup measured `plan[0]`,
   which held one long document alone. Fixed in the working tree to measure the microbatch with the most documents
   and to say what the check needs; left uncommitted with the grouping code it tests.
6. *103 of 185 partial documents open all 40 blocks on 8022.* 97 of them are partial documents with known negatives,
   held at the cap by H054's rule; 6 are there by their drawn placement. The never-stopping model is not the main cause.
7. *Losses 5.6235 against 5.6445 on 8017.* Expected. The linker loss and the labelled log-probability (both on the cap)
   are identical to all digits, so batch, alignment and draws are the same; the NLL differs because the attached pass
   runs on the canvas: the head's attention across slots sees only the canvas's slots, and the factors past an open
   edge are dropped. After 8017 the weights differ. On 8041 the difference is 0.97421 against 0.97416.

## 4. Measurement: update 8041 warm (timings 3, 4 and 5)

H053's snapshot 8016 no longer exists (faithful-run-2 keeps 7992, 8040, 8064), so the six updates cannot be replayed
again. Update 8041 from snapshot 8040 (91 partial documents, 5 microbatches, cap share 0.43) was used; runs are
deterministic (the pinned control reproduces H053's loss 0.9741605 exactly). H053's own log of 8041 (same binary,
warm): 374.9 s.

**Timings 4 and 5 (count): all other work paused, proof recorded.** Each from the source directory in one runner.lock
hold, kernel cache warm for each build (timing 3 had run pinned and grouped on 8041; timing 5 ran the one-call build
once on 8041 before the timed run). Every 10 s `monitor.log` recorded load, GPU compute processes, encoder-pretrain's
status and CPU, and the top CPU users (remote `replay4.sh`, `replay5.sh`, `replay4-*/monitor.log`, `replay5-*/monitor.log`):

| run | start–end (UTC) | 1-min load | GPU compute processes | encoder pretraining | other CPU users > 20% | compilers at start |
|---|---|---|---|---|---|---|
| pinned | 05:34:19–05:42:06 | 1.25–2.98 | the trainer only (46 samples) | "piece 13 waiting for runner.lock", no process | none (only the monitor's own `ps`) | 0 |
| grouped | 05:42:36–05:53:15 | 1.26–3.00 | the trainer only (63 samples) | "piece 13 waiting for runner.lock", no process | none (only the monitor's own `ps`) | 0 |
| one-call | 06:41:35–06:49:54 | 1.11–3.13 | the trainer only (49 samples) | "piece 14 waiting for runner.lock", no process | none (only the monitor's own `ps`) | 0 |

Per microbatch (wall seconds; canvas calls as rows × width):

| microbatch | cap call | pinned | grouped | grouped canvas calls | grouped / pinned | one-call | one-call call | one-call / pinned |
|---|---|---|---|---|---|---|---|---|
| 0 | 4×1792 | 105.4 | 156.1 | 4×156, 4×129, 4×301, 4×1536 | 1.48 | 113.4 | 4×1575 | 1.08 |
| 1 | 4×1536 | 81.0 | 113.3 | 4×26, 4×201, 4×155, 4×186, 4×724 | 1.40 | 98.1 | 4×994 | 1.21 |
| 2 | 4×1280 | 72.8 | 116.9 | 4×143, 4×77, 4×314, 4×768 | 1.61 | 70.1 | 4×1082 | 0.96 |
| 3 | 1×1280 | 50.1 | 59.2 | 1×52, 1×225, 1×512 | 1.18 | 49.8 | 1×789 | 0.99 |
| 4 | 4×1024 | 60.6 | 103.7 | 4×7, 4×13, 4×20, 4×84, 4×90, 4×148, 4×512 | 1.71 | 75.3 | 4×609 | 1.24 |
| update | | **371.5** (H053: 374.9) | **550.9** | 23 calls | **1.48** | **408.4** | 5 calls | **1.10** |

Per phase (seconds summed over the five microbatches):

| phase | pinned | grouped | one-call | work |
|---|---|---|---|---|
| encoder + relation encoder + source prior | 22.2 | 23.8 | 23.1 | identical |
| detached all-hidden step (cap) | 0.9 | 1.2 | 1.1 | identical |
| alignment draw (cap) | 48.6 | 67.8 | 60.9 | identical |
| circuit reach (cap) | 34.8 | 40.8 | 37.4 | identical |
| soft-mask first pass | 20.5 | 42.7 | 22.4 | canvas |
| attached pass (denoising_pass minus backward) | 208.8 | 319.4 | 223.5 | canvas |
| backward | 33.0 | 51.4 | 36.8 | canvas |
| canvas slots (plans) | 0 | 0.5 | 0.4 | canvas |

Slots in the canvas passes: pinned 23,296, grouped and one-call 14,279 (0.61×); 39 of 91 documents at the cap (34
held there by known negatives), so every one-call call runs 40 blocks (1,280 chain positions per document, as pinned).
Losses: pinned 0.9741605 (H053's to all digits), grouped 0.97421307, one-call 0.97421343 (grouping changes the loss
by 4e-7 relative, float rounding, as the grouping test asserts); linker loss and labelled log-probability identical in
all three. Compile in the timed runs: 0.5 s. The one-call warm-up run (a new build, every kernel compiled) took
526.8 s: 118 s of one-time cost for that build on this update.

The grouped run is 179 s slower: 152 s in the canvas passes (first pass +22, attached pass +111, backward +18) and
27 s in cap work that is the same in both binaries (alignment +19 s, mostly in microbatches 1, 2 and 4, at equal
readback counts and equal peak memory, 79.5 against 79.7 GB; not explained).

**Timing 3 (does not count: host not quiet).** Grouped first run 751.2 s with Main's CPU job (bun, 9 cores, load ≈ 11)
running; grouped second run 751.5 s with a remote cargo build during its last minutes (load up to 15); pinned 425.3 s
as load decayed from 6.3 to 2.7. Under load the grouped binary lost 200 s and the pinned one 54 s: many short calls
are more sensitive to a busy host. Kernels compiled on 8041 in the first grouped run: 27 (2.4 s) for 22 new widths.

**Step C (earlier, both arms cold):** the committed one-call code against pinned on 8065–8066 (fresh cache directory,
so both builds compiled everything): 213 + 207 = 420 s against 458 + 301 = 759 s; 20 of 34 documents exhaustive,
canvases 13.9 blocks on average, one document at the cap.

## 5. Conclusion

**What the earlier result was.** Part experiment fault, part an implementation pathology. Compiling a new build cost
the canvas arm at least 203 s, almost all in 8017–8018. The power-of-two grouping slows the canvas passes by about
1.5× even with every kernel compiled and the host quiet. Neither cost belongs to the growing canvas as a design.
The committed one-call code removes the grouping's cost: 408.4 s against 371.5 s pinned on 8041 (1.10×). Of its 37 s,
16 s are cap work identical in all builds (unexplained, see above) and 21 s are canvas passes that cannot be shorter
than the pinned ones on 8041, because every microbatch holds a document at the cap. So on this partial update the
growing canvas as designed costs about the same as the fixed canvas and saves nothing; its gain needs updates without
cap documents (exhaustive documents, partial ones without known negatives).

**Warm time ratio.** On 8041, against pinned: one-call 1.10× (per microbatch 0.96–1.24×), grouped 1.48× (per
microbatch 1.18–1.71×); the near-warm 8022 of timing 2 (grouped, 16 s of compile) gave 1.36×. Snapshot 8016 is gone, so the six updates of timing 2 have no
warm repeat; the spread above is over microbatches of one partial update, not over updates. Exhaustive updates
(8017, 8020, 8021) have no cap documents and short canvases, and are where the canvas can gain most; none was
measured warm.

**Shapes and their one-time cost.** A canvas call is as wide as its widest row's summed canvases, so widths are
nearly arbitrary: the grouped code meets about 4.5 new widths per microbatch (56 in 19 microbatches of timing 2, 22
more in the 5 of 8041, none repeated). The space is about 5 row counts × 2,000 widths, about 10⁴ shapes, so a long run
keeps meeting new ones. Their cost is small: after a build's kernels exist, 22 new widths compiled 27 kernels (2.4 s)
and added 10 matmul tunings. Estimate for a long run: about 10⁴ new shapes at about 0.1 s each, about 1,000 s
in total, plus the per-build cost (1,942 kernels, 203 s of compile plus unrecorded autotuning, once per new
binary). The one-call code meets about one new width per microbatch. Rounding widths up to a few classes would remove
even this, but at this cost it is not worth doing.

**How much the result depends on the never-stopping model.** Less than it seemed. Training canvases are set by the
drawn placement of the labelled facts, not by the model's own lists, except that the alignment draws from the model's
posterior: with a model that expects long lists, a partial document's few labelled facts land far apart, so its
canvas is 9.4 blocks on average (8022, documents not at the cap) where its labels need about 1.2 (tier 0, train mean).
The documents at the cap are mostly there by the known-negatives rule (97 of 103 on 8022, 34 of 39 on 8041), which
does not depend on the model. Estimate for 8041 if every document not held by negatives used only the blocks its
labelled facts need: 15.7 blocks per document against 24.5 (36% fewer chain positions), but little change in time with
one call per microbatch, because every microbatch of 8041 holds documents at the cap (its widest canvas call covers
whole caps), 34 of the 39 by known negatives [INFERENCE: that each microbatch keeps one of those 34]. Only if those
documents also used label-sized canvases (a design change: test A shows such a canvas scores absence on the canvas
only) would the sequential length fall to a few blocks, which is the ×4 update-time headroom of test B.

**What a fair re-test must hold equal.**
- The same updates from the same snapshot, for both arms, back to back in one runner.lock hold, the order alternated
  (pinned, canvas, canvas, pinned) to show drift.
- A warm kernel cache for each arm's own build: the cache is keyed by build id, so copying another build's cache does
  not warm it. Run each new build once on the same updates (or on a few earlier ones) before timing, or report its
  compile records separately.
- A quiet host, with proof per run: only the trainer among GPU compute processes, encoder pretraining waiting on
  runner.lock, no compiler and no other process above 20% CPU (the grouped code lost 200 s to host load, the pinned 54 s).
- The same packing and microbatches (the planner is unchanged today), the same options and fast cores, and losses
  checked (linker loss and labelled log-probability identical; the pinned arm equal to H053's log).
- A mix of updates that represents training: exhaustive updates (no cap documents) and partial ones with and without
  known negatives, reported per update, per microbatch and per phase, with the canvas share at the cap and its cause.
- The canvas arm on the committed one-call code (or whatever packing is chosen), not on the uncommitted grouping.

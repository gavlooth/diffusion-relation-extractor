# H184 — let the circuit see the count proposal before a natural stop

The [registered comparison](../ledger/H184-open-before-natural-stop.json) survived.
The checkpoint, definitions, validation order, draw keys, count model and
scorer were unchanged. The change to the set of available stopping actions
restored 63 correct facts at the failed checkpoint. The final F1 gain was
21.39 percentage points (paired document bootstrap 95% interval 14.14 to
28.84). The TP gain was 63 (42 to 84). This measures the defect on one
checkpoint and gives no estimate of the long-run training trend.

| Step 12965, 15 documents | First F1 | Last F1 | First fixed gold log P | Last fixed gold log P | Wall s | GPU peak GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0% | 0% | unavailable | unavailable | 23.61 | 2.61 |
| Open before natural stop | 11.11% | 21.39% | −7.27 | −8.48 | 75.42 | 7.06 |

The old policy ended all 60 trajectories without a slot. No gold event
was scored, so there is no paired likelihood change across policies.
The new policy yielded 29 correct, 40 wrong and 424 missed on the first
call and 63 correct, 73 wrong and 390 missed on the last. Refinement
added 10.28 F1 points (95% interval 5.88 to 15.12) while reducing fixed
gold log probability by 1.21 (−1.53 to −0.93, 402 paired targets).
The rematched change was −0.26 (−0.55 to 0.01). Intervals resample
documents, never the four trajectories as independent observations.

## Checks and cost

Before the comparison, the real training replays reached 256 slots on
each of the token, span, fact and slowest batches and 250 on the native
stop comparison. They included backward, 11 stop suffix row calls on
the native comparison, no missing documents and no memory retries.
The original peak was 54.95 GB. In the 160 updates through 12964,
five first-call comparisons had three positive and two tied returns.
The only forced one tied. Those observations cannot predict held-out F1.

Replaying the original implementation with first-call tracing gave
exactly the same raw stop predictions and count decisions as the changed
implementation. All 60 advantages were negative (−0.428 to −0.156).
All 1,800 proposed slots (12 to 35 per trajectory) reached the first
circuit draw after the change. All 60 trajectories stopped naturally,
39 after two calls, 12 after three, eight after four and one after five.
Both reports contain all 15 documents without errors or timeouts.
The extra 51.82 seconds bought actual extraction and revision. For
context, the last nonempty full validation at 12956 took 77.11 seconds,
with 10.77% first and 24.44% last F1, fixed gold log P −7.71 and −8.92.

## Reproduction

The DGX evidence directory is `~/dre-scratch/port/gpu-merge-JzHuiBGj`.
Run `dre.extract.run` on `saved/latest.pt` and `full.json` with proposed
entities, the original tokenizer and trusted inventory, 256 slots, a
320-call limit and four CPU threads. Use the recorded settings for both
arms. The original source is `af146acc`. The treatment changes the
opening rule and stop comparison eligibility on that source. The evaluator
digest covers the entire Python package. The score uses
`experiments/tools/runner.mjs` and `decide.mjs` on both saved reports.
The verdict is in `verified/H184-open-before-natural-stop/test-0/decision.json`.

| SHA-256 | Original | Open before natural stop |
| --- | --- | --- |
| Evaluator | `5dfec0f9f7a73d23723f28f6de668045a89ab97ed16656a169352b1282980423` | `628d3b60f53dcd12684fa61358fc64e75fb94627287d757c85d52018a9c150cc` |
| Report | `f74e02fa1ee073c90bdca4bf636e1eb41a9599c1f8c591fbb1e0d70731adc4d4` | `8da1453ba0490033e014975e2058c8d340d1955691d54595844765a791e11d77` |

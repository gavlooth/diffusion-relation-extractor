# H186 — Transferring the stopped checkpoint

The [frozen comparison](../ledger/H186-joint-action-transfer.json)
[survived](H186-joint-action-transfer.json). Checkpoint 13007 is the
state after update 13006. Both the original build (`c6aa327d`) and the
replacement (`d7aca0d8`) scored **19.41% final F1**. The earlier 26.05%
reading was from checkpoint 12997 on the original build, ten updates earlier.

On the 15 full validation documents, all 60 trajectories finished naturally.
All 147 calls agreed exactly across builds, including opening counts, levels,
ordered draws and their scores, commit and revision counts, projected answers
and exits. The gold target identities, assignments and denominators also
matched. The ordered discrete trace SHA256 was
`e13b4a008d100a5e9de5a21cd058fb4dcb4f573df7273fbafc2064c2c6f4685e`.
This equality check is separate from the paired document bootstrap.

| Build | First F1 | Last F1 | First right/wrong/missed | Last right/wrong/missed | First fixed / rematched log P | Last fixed / rematched log P | Extraction time | Peak allocated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 10.14% | 19.41% | 26/34/427 | 56/68/397 | −7.621 / −7.621 | −8.587 / −7.843 | 67.26 s | 6.645 GB |
| Replacement | 10.14% | 19.41% | 26/34/427 | 56/68/397 | −7.621 / −7.621 | −8.587 / −7.843 | 63.90 s | 6.649 GB |

Both gained 9.27 F1 points from first to last call (95% interval 6.28 to
13.00). On 436 paired targets, fixed log P fell by 0.966 (−1.406 to
−0.580) and rematched log P by 0.223 (−0.562 to 0.098). Once slot growth
ended, F1 moved from 19.61% to 19.41% (−0.20 points, −2.05 to 1.49).
The final calls added six incorrect facts and no additional correct facts
in aggregate. On this comparison's own targets, fixed log P went from
−7.812 to −7.845 and rematched from −7.812 to −7.819.

## Training cost

Each row replays a single complete update from the same weights, step
and document batch as its archived baseline. Times exclude process startup.
The first three and last cases used checkpoint 12823. The paired comparison
used 12820. The inventory, slot count, exposure calls and ordinary openings
agreed throughout. Neither build dropped a document or retried an allocation.

| Workload | Documents | Original seconds | Replacement seconds | Original peak GB | Replacement peak GB |
|---|---:|---:|---:|---:|---:|
| Most tokens | 2 | 87.10 | 80.64 | 52.993 | 52.996 |
| Most candidate spans | 3 | 83.10 | 84.46 | 52.993 | 52.996 |
| Most labelled facts | 11 | 133.10 | 117.89 | 54.951 | 54.954 |
| Paired comparison | 23 | 192.61 | 197.31 | 45.864 | 45.868 |
| Longest archived update | 185 | 271.49 | 254.67 | 41.468 | 41.471 |

Total update time was 767.4 versus 735.0 seconds. With one run per case on
different occasions the observed 4.2% difference is too uncertain to budget
as a speedup. Timing the projections alone would miss the major cost.
The old comparison spent 8.58 seconds on the two branches and 15.94 seconds
on the shared trajectories and scoring. The replacement sampled a different
document. Opening 49 versus 60 slots led to two capacity exits. The alternate
count gained 1.26 document F1 points. The branches cost 17.72 seconds and
the shared trajectories and scoring cost 50.45 seconds. Faster encoder and
backward work offset part of that increase.

Two additional replays started independently from checkpoint 13007.
The second used the roster and draw keys for update 13041, skipping the
intervening updates. Both builds used the same ordinary calls, document
order and random generator states before and after each update.

| Roster | Documents | Original seconds | Replacement seconds | Original peak GB | Replacement peak GB |
|---|---:|---:|---:|---:|---:|
| 13007 | 36 | 107.34 | 83.61 | 58.364 | 58.368 |
| 13041 | 35 | 61.33 | 53.45 | 48.499 | 48.504 |

With the same inputs to the selector before and after the optimizer
update, squared error on the sampled action difference fell from 1.514
to 0.645 for finishing versus opening one slot. For opening 39 versus
27 it fell from 0.0000701 to 0.00000301. Both count projections received
gradients. This measures a response to each training example. Encoder
time alone varied by 12 seconds on the first batch, so the two timings
cannot establish a steady speedup.

## Interpretation

The replacement reproduces the stopped policy at initialization. Whether
training improves the opening choices remains unknown. The previous full
cohort ranged from 10.53% to 26.05% terminal F1 during updates 12966–12997.
A fair comparison needs multiple checkpoints on the same roster over an
adaptation window, with the original build trained over the same window.

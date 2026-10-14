# DRE fused select broadcast correction

Pinned dependency: `burn-cubecl-fusion` **0.22.0**. Original license files are preserved. The workspace
patches this dependency locally; fusion remains enabled.

## Production failure

A real-data phase-2 pilot resumed at optimizer step 72 failed in microbatch 2 backward with CUDA
error 700 and NVIDIA Xid 31. The reported packed context was B=2, T=512, M=11, E=89. A temporary
server trace with a real CUDA stream synchronization after each launch identified this first failed
specialization:

- Kernel: `burn_cubecl_fusion::optim::elemwise::optimization::elemwise_fuse::ElemwiseFuse`.
- Kernel stable hash: `328172108432243205080934261609643140759`.
- Two F32 input vectors, logical length 6, stride 1, 32-byte backing views.
- Two I32 index vectors, logical lengths 1 and 7, stride 1, respectively 4- and 32-byte backing views.
- Four fused selects: both source vectors selected with each index vector; output lengths 1, 1, 7, 7.
- Rank 1, vector width 1, common reference extent 7.

The model operation is the backward of document-wise additive `select_assign` accumulation:
its adjoint selects document gradients using the term-to-document index vectors. The regression
reproduces this path directly, without invalid input indices or a fake kernel.

## Root cause and fix

`select_indices` calculated the index-vector coordinate modulo the shared reference shape. A
singleton select is allowed to fuse with a seven-element select by broadcasting its output. The
shared reference therefore has extent 7, but the singleton still owns just one index. Coordinates
1 through 6 read outside that index buffer, and the resulting value can become an illegal data
index. The deferred host-read failure did not identify the original launch.

Both scalar-indexing branches now use the **logical length of that select's index tensor** as the
modulus. The index coordinate belongs to that select, not to the common reference. Use
`global_len`, not axis-zero shape: fusion left-pads lower-rank input shapes with singleton axes, so
axis zero would incorrectly report length 1 for a seven-index vector fused into a rank-3 block.
Physical row padding must not contribute indices either.

This changes no model parameters, input validation, dtype, loss, scheduling or fusion eligibility.
It does not disable fusion, clamp user-provided indices, catch/suppress CUDA errors, or special-case
the production batch.

## Regression coverage

`crates/dre-gpu-check/tests/fused_select.rs` contains:

1. The exact four-select `[6] -> [1]/[7]` fusion pattern.
2. Backward through paired document-gradient additive accumulations with repeated valid indices.
3. All three axes of a `[2,512,6]` tensor, paired singleton/long index vectors of lengths 7, 11 and
   89, including CUDA pitched rows. All values are exactly representable, so comparisons are exact.

The guarded Spark regression process passed **3/3**. The same tests under CUDA 13 Compute Sanitizer
memcheck passed **3/3**, with **ERROR SUMMARY: 0 errors**. NVIDIA Xid remained **4 -> 4**. Each used
`MemoryHigh=65G`, `MemoryMax=70G`, `MemorySwapMax=0`, the 70 GB backing cap / 30 GB host reserve,
a 35 GB host-memory watchdog and timeout 600 with kill escalation.

The initial local fix used axis-zero shape; the rank-3 regression exposed its error before replay.
The final logical-length fix passes both rank-1 and rank-3 cases. Temporary CUDA launch/argument
logging, stream synchronization and PTX dumping were removed before the final replay binary build.

Production replay artifacts are under `runs/cuda-fusion-fault/` on the Spark. The legacy source
snapshot is preserved separately because concurrent application review changes moved the resume
format to v4. The replay uses the original v3 model/optimizer/loader/RNG semantics with only this
backend correction; see the recorded replay-control amendment for the termination-policy and
bundled-tokenizer path changes needed to continue beyond the original 100-step trial.

## Real-data replay result

The preserved v3 checkpoint replay completed **299 real-data optimizer updates**, next-step
**72 -> 371**, in three guarded chunks (72->81, 81->166, 166->371). All chunks exited 0;
NVIDIA Xid stayed **4 -> 4**, and the 35 GB watchdog never fired. Minimum available host memory
was **116,314,554,368 bytes**. The final replay executable SHA-256 was
`8aa693ce5dce59e44133927904c1546c1caa74403472f583dc93f7c22d799255`.

The replay retained the original LR horizon of 100, model/optimizer bytes, loader positions and
RNG. Only its termination-policy metadata and copied-tokenizer path were amended to allow more
than 200 updates beyond the original short trial. The original checkpoint/source remained
untouched. Recorded results and the amendment are `replay-results.json` and
`replay-control-amendment.json`; full explanation is in `docs/references/guidance.md`.

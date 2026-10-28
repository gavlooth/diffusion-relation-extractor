# Burn/CubeCL output and indexed-view safety

## Output and indexed-view safety

`empty` is valid only when every logical output element is written by the launch; a zero-length reduction does not make a nonempty result empty. In particular, `[M, 0] @ [0, N]` is an all-zero `[M, N]` matrix, so the CubeCL backend must fill that output before returning.

Fusion vectorization is selected for a whole block, not independently per operation. Gather and Select inputs whose logical vector-axis extent is one must use a zero lane stride when another value widens the block; a physical stride of one does not mean each lane owns a distinct logical element. Concatenation sources with a singleton non-concatenated vector axis follow the same rule.

The regression tests in `src/train/production_diagnosis.rs` cover zero-reduction matmul, singleton Gather/Select operands, expanded zero-stride indices, and singleton concatenation sources. The CUDA cases are deliberately ignored outside the guarded Spark GPU window.

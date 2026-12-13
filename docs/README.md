# Documentation

For the whole model in one file, read [architecture](architecture.md). For the binding contract, start with [soft diffusion](references/soft_diffusion.md): sources, D1–D10, owner decisions and mechanism history. The [PyTorch port plan](pytorch_port_plan.md) lists implemented parts and remaining work.

## Python model references

| Area | Notes |
|---|---|
| Encoder streams and depth | [oHC](references/ohc.md), [GHC grouped reads/writes](references/ghc.md), [30-block warm start](references/encoder_depth.md) |
| Encoder operators | [Grassmann](references/grassmann.md), [KronLSTM/HOLA](references/kron_hola.md), [wavelet](references/wavelet.md), [n-gram memory](references/lngram.md) |
| Denoiser | [Call interface](references/head_core_in_python.md), [field query H174](references/field_query.md) |
| Learned parts 1–2 | [Document memory, count law and openings](references/document_memory.md) |
| Refinement | [Learned level clock and nine-call schedule](references/level_clock_and_stop.md) |
| Learned part 5 | [Held-value choice](references/held_value_choice.md) |
| Mention groups | [Same-entity linker H176](references/linker_inputs.md) |
| Exact circuit | [Circuit in Python](references/circuit_in_python.md); the superseded document-root circuit note is in [history](references/soft_diffusion.md#history-docs-references-joint-circuit-md) |

## Additional source notes

- [Tokenizer](references/tokenizer.md)
- Historical Rust numerical precision and custom-operator notes: [precision](references/soft_diffusion.md#history-docs-references-precision-md), [custom operators](references/soft_diffusion.md#history-docs-references-custom-op-pattern-md).
- Retired encoder attention: [local attention](references/soft_diffusion.md#history-docs-references-local-attention-md), [relay attention](references/soft_diffusion.md#history-docs-references-relay-attention-md). Neither is part of the current encoder.

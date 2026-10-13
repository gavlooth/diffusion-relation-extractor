# diffusion-relation-extractor

Burn 0.22 implementation of the source-anchored multilingual diffusion relation extractor specified in
[`docs/SPEC.md`](docs/SPEC.md), running on this machine's Intel Arc (Meteor Lake) GPU through Vulkan.

- [`PLAN.md`](PLAN.md): implementation plan, platform measurements, open decisions, milestones.
- `cargo run --release --bin gpu_probe`: checks the Vulkan device, supported float types, and a forward +
  backward attention pass on the GPU.
- `cargo run --release --bin param_count`: parameter counts of the spec-dimension model (encoder breakdown and
  relation modules) at `V = 131072` and at the fixture tokenizer's `V = 4099`.
- `cargo run --release --bin train -- --phase 1 --steps N --batch B --max-tokens T --output DIR`: trains on the
  synthetic multilingual task (phase 1: encoder + baseline head; phase 2 with `--init <phase-1 bundle>`: the
  annotation denoiser) and writes a checkpoint bundle (`config.json`, `model.bpk`, tokenizer model + config,
  `manifest.json` with checksums) and `metrics.jsonl`. Documents are packed several per row (rows of
  `--packed-row-tokens`, default 256; documents stay separate through the batch layout); `--no-packing` puts one
  document per row.
- `cargo run --release --bin extract -- --bundle DIR --entities MENTIONS.json [--input FILE] [--report FILE]`:
  raw UTF-8 (file or stdin) plus entity mentions in raw byte offsets → spec §9 JSON; source bytes and token ids
  are checked after every denoising step.
- [`docs/benchmarks/train_smoke.md`](docs/benchmarks/train_smoke.md): recorded train + extract run.

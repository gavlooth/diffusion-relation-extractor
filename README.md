# diffusion-relation-extractor

Burn 0.22 implementation of the source-anchored multilingual diffusion relation extractor specified in
[`docs/SPEC.md`](docs/SPEC.md). Vulkan remains the default for Intel GPUs; optional CUDA targets the DGX Spark.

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
  are checked after every denoising step. Extraction requires a phase-2 bundle; phase-1 baseline bundles are
  rejected. Confidence is emitted only for a fit bound to both the weights and the active posterior policy;
  JSON includes an explicit `calibration_status`.
- [`docs/benchmarks/train_smoke.md`](docs/benchmarks/train_smoke.md): recorded train + extract run.
- `cargo run --release --bin prod_train -- --config runs/prod/options.json`: streaming real-data, two-phase
  training, resuming `runs/prod/latest/` automatically. Spark builds select `--features cuda`; Vulkan remains
  the default. `scripts/prod_tune.py` measures serial real-data trials before sizing the planned schedule;
  `scripts/prod_service.py install|start|status|stop|watch` controls the persistent user service. See
  [`docs/benchmarks/prod_training.md`](docs/benchmarks/prod_training.md) for the data policy, commands and
  measured run settings.
  Spark production started2026-10-15 at11:57UTC as `dre-prod-training.service`; do not start a second GPU process
  while it is active. Check it with `./scripts/remote.sh python3 scripts/prod_service.py status`.

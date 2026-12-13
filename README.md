# Soft-masked diffusion relation extraction

The model, training and extraction are implemented in Python with PyTorch in `dre/`. It predicts source-grounded relation facts through an exact normalized Codpula circuit. The [binding diffusion contract](docs/references/soft_diffusion.md) preserves D1–D10, sources and owner decisions; the [port plan](docs/pytorch_port_plan.md) records implemented parts, known refinement defects and remaining work.

Correctness checks and a running trainer do not establish healthy refinement. Validation must show first-call and last-call quality and fixed-target likelihood together, with uncertainty, growth-free measurements and cost.

## Entry points

```sh
python -m dre.train.run --help
python -m dre.extract.run --help
```

Install the dependencies in `pyproject.toml`; SentencePiece must be 0.2.1. Training takes explicit config, safetensor weights, loader resume state, options, tokenizer and output paths. Extraction accepts a checkpoint or imported reference weights and a frozen cohort; it writes the report and proposed-tuple sidecar used by the Bun scoring tools. See [component references](docs/README.md) for the architecture and adaptations.

Training validates the first completed update after each start or resume on two frozen cohorts from the
[H107 decision set](experiments/results/H107-decision-set/decision-set.json): `quick` uses the original
three documents and `full` adds the next twelve in the same order. Each cohort waits ten times the duration
of its own last run before validating again. A stop request skips or interrupts validation. In
`validation.jsonl`, compare rows with the same `cohort` and `cohort_sha256`; the first and last calls are
shown side by side in `paired_first_last`.

For unattended training, set `--max-update-seconds` to the slowest replay
time plus the difference between the slowest and fastest replays. Use
`RestartForceExitStatus=75` in the systemd service. A slow update or a
successful memory retry saves the next loader position and optimizer state
before the trainer exits with status 75. The replacement process resumes
at the next update. This replaces the external metrics watcher. An explicit
`STOP` file or SIGTERM still stops the trainer. Incomplete document coverage
fails before checkpointing and requires investigation.

## Monitoring refinement

Training and extraction use nine calls including the terminal circuit draw.
Training samples a prefix so the model learns from early and late states.
An empty document with zero predicted openings exits immediately
(`natural_stop`). Once slots exist, zero openings still allow refinement.
Call nine completes the trajectory (`scheduled`). A smaller operational
`max_calls` forces earlier completion (`call_cap`). The learned clock still
sets the diffusion level and the count network still chooses openings.

In `validation.jsonl`, `refinement.calls_per_document` lists each full trajectory's
call count including its terminal readout. `refinement.call_limit` records the
configured maximum. `capacity_reached` counts trajectories that began a call
with all slots occupied, independently of why they stopped. Check the exit counts alongside
first and terminal F1, fixed-target and rematched gold log probabilities, and
their paired intervals in `paired_first_last`.

## Code and retained tooling

- `dre/encoder/`, `dre/head/`, `dre/circuit/`: the current model.
- `dre/data/`, `dre/train/`, `dre/extract/`: prepared records, training and the shared reverse process.
- `dre/testing/` and `tests/dre/`: small mathematical checks and comparisons with recorded reference outputs.
- `experiments/tools/`: Bun registration, runner/decision logic, report readers and trace scoring; [protocol](experiments/README.md). Ledger entries and results are unchanged.
- `scripts/`: retained data-download, tokenizer-corpus, heldout-family, ontology and checked-annotation utilities, independent of the retired build.
- `tests/dre/data/fixtures/`: the retained small tokenizer model and offset regression data.

The Rust-format `load_rust` weight loader remains: warm-start snapshots use its tensor names. Recorded reference outputs and snapshots on the training host remain unchanged. Rust paths in provenance comments name source at the recorded commit, or `78e1624` (the final pre-deletion tree) when unpinned; they are not files required by the Python runtime. The original reference build is pinned at `ec0c8248`.

## History

The Rust sources and their exclusive build, deployment and supervision tools are removed. Superseded specifications, plans, build notes, benchmark narratives and the earlier README are preserved verbatim in the [history section](docs/references/soft_diffusion.md#history-rust-build-retirement), including all paper references, pinned commits and requirements. Numeric benchmark artifacts, `data/`, `models/`, experiment ledger/results and Python source notes are retained. Historical commands and quality measurements do not describe the current model.

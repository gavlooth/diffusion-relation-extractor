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

## Monitoring refinement

Set `max_training_calls` in the training options to cap each training
trajectory, including the terminal readout. It can be changed on resume.
The default is the smaller of 10 and `max_calls`. Quick and full validation use the
same limit as training. Standalone extraction keeps its own call budget. The update summary reports `call_limit` and `forced_completions`
for attached training calls. This limits each trajectory, not wall time.
Set `min_training_calls` to make every own training trajectory take at least that
many calls, its last call included: before then the rollout continues past a stop
with the count law's openings, so refinement trains on later calls' states. It can
be changed on resume and is reported as `call_floor`. Validation and extraction
still stop where the stop readout decides. The owner set 7 and 15 on 2026-12-13.

Each update in `metrics.jsonl` records `seconds`, `peak_memory_bytes`, `oom_retries`
and a `refinement` summary. Training samples prefixes, so `mean_ordinary_calls`
counts work per own-trajectory document, including zero-length prefixes.
`first_stop_rate` uses only rows that actually reached the first populated
decision with time left to continue. Pool `first_stops` and `first_stop_decisions`
across updates before dividing.

The paired comparisons count positive, negative and tied changes in emitted F1.
`first_stops_with_gain` out of `first_stops_compared` measures how often continuing
after an early stop helped on the sampled draws. A missing comparison gives a
null mean. Each microbatch's `action_probe` records the decision, predicted
advantage, actual advantage and both sets of counts. Positive advantage favors
continuation. These are training labels and can vary with the draws.
When the first two eligible decisions both stop, `action_probe.next_stop`
records the additional comparison. Overall comparison counts include it.
`next_stop_comparisons`, `next_stop_gains` and `next_stop_losses` isolate its
contribution. The first-stop counts still describe the original decision only.
`mean_change_in_f1_gain` averages the second gain minus the first on paired
comparisons. `diminishing_returns` counts negative changes, including cases
where both calls helped. At inference, the clock and stop GRU observe changes
in predicted missing facts and hidden fields. Gold F1 never enters their inputs.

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

# diffusion-relation-extractor

Burn 0.22.1 implementation of a source-grounded multilingual diffusion relation
extractor. It reads existing UTF-8 and predicts directed typed relations with exact
source-byte mentions; it never generates or rewrites source text.

- [Specification](docs/SPEC.md): current architecture, input/output and learning contracts.
- [Implementation contract](PLAN.md): native identity, numerical requirements,
  historical recall limits and source recovery locators.
- [Data manifests](docs/data_manifest.md): immutable data/tokenizer inventories and licences.
- [Production record](docs/benchmarks/prod_training.md): training, resume,
  import/rollback, monitoring and resource policy.

Native-v10 recall is **unmeasured**. Component checks, source cleanup and import
checks are not quality, workload-admission or deployment evidence. Commands below
describe interfaces, not authorization to launch or change a live trainer.

## Extraction and grounded outputs

Native A5 has twenty stages, `LWNKFHWNKFKHHWNKFKHF`, at width512 with four oHC
streams. Its five independent bidirectional KronLSTM/HOLA stages scan ordinary
clean source per document. Each direction has four heads/key32/value64; HOLA's
logical span256, retained capacity64 and numerical tile16 are distinct. Packed
documents never share state/cache, and annotations never enter source memory.
WNet J4, compact Lngram, K64/AdamW/no EM and two exact all-source reads per
executed refinement call remain. See the [mixer reference](docs/references/kron_hola.md).

Encode and run the mention head once. Learned per-document continue/form-bank
and per-query continue/commit actions use ten available calls. Component and alias
utilities select at most32 predicted components and992 ordered non-self pairs;
aliases remain metadata, not a Cartesian expansion. Supplied entities retain their
IDs and use learned alias choice with pair calls from call zero. Commitments are
absorbing; forced completion is reported separately, not learned readiness.

```sh
cargo run --release --features cuda --bin extract -- --bundle DIR --schema ID --input FILE
```

Vulkan is the default backend; optional `--features cuda` selects CUDA. Extraction
also accepts `--entities MENTIONS.json`, `--report FILE` and `--energy on|off`.
Without supplied mentions it uses `proposed_entities`; otherwise `provided_entities`.
Only a bundle with one declared default schema can omit `--schema`. Schema domains
apply before normalization, targets, sampling and projection; native label
namespaces are never stripped or silently equated.

Output facts retain exact selected raw `subject_span`/`object_span`, referenced
entity IDs, `predicate_id`, `fact_probability`, `raw_score`, `calibration_status`
and available evidence. Each selected span belongs to its entity's `mentions`.
Surfaces are raw-source slices. `fact_probability` is the uncalibrated Fact
sigmoid, not calibrated confidence; `raw_score` reads the exact selected label's
last-executed conditional, excluding its own R commitment.

Fact is learned validity. Duplicate handling uses relation-compatible learned
group admission and representative utility. Mandatory frozen ontology rules stay
active with energy off or on; projection may reject a committed predicate but
never replace it. Impossible evidence has zero mass, not a fabricated posterior.
Unknown annotations stay masked and no gold IDs enter inference. See
[grounding](docs/references/span_pointer.md), [circuit](docs/references/joint_circuit.md),
[guidance](docs/references/guidance.md) and [calibration](docs/references/calibration.md).

## Learning and checkpoint identity

Training uses one gold-bank or predicted-bank episode per document with a
deterministic1:1 policy. Joint conditional full/partial-event NLL uses supplied-only
likelihood evidence and equal available-call weighting `/10D`. Action features and
advantages are detached; policy loss sums the complete eligible trajectory with
`refinement_action_loss_weight / D`. Only baseline MSE averages eligible non-cap
decisions per document. Unknown-owner/cap-only records supply no action supervision.
The source-known candidate-quality surrogate is pre-Fact/projection, not emitted
F1; its dimension-weighted compute proxy and coefficient0.01 are not wall time.

Native bundles retain exactly719 parameter records, names/shapes/dtypes/IDs and
serialized containers, including all five floating-consumed key/evidence biases,
12 phase-1-only baseline tensors and10 frozen pair tensors. Native identities and
the sole explicit immutable v9→v10 import are defined in
[PLAN](PLAN.md#native-identity-import-and-strip-boundary). Ordinary resume does not
convert architecture. The import launches nothing and is not function-preserving.

```sh
cargo run --release --bin prod_train -- --config runs/prod/options.json
prod_train --import-v9 IMMUTABLE_V9_BUNDLE NEW_OUTPUT_DIRECTORY
cargo run --release --features cpu --bin param_count -- --bundle NATIVE_V10_BUNDLE --json
```

Accounting can instead use `--config NATIVE_CONFIG.json`; exactly one input is
required. Bundle accounting compares saved metadata to CPU-constructed metadata
and retains stored IDs as decimal JSON strings. It neither loads weight payloads
nor verifies bundle checksums and is not import/reload or participation proof.

## CPU checks and diagnostic tools

Root and `dre-relations` integration cases use their respective `integration`
binary with module-qualified filters. Ordinary CPU numerical references use
ndarray; CUDA twins are opt-in, ignored, and require `DRE_TEST_GPU=1` plus an
operator-owned GPU window. The [numerical contract](PLAN.md#focused-verification-contract)
requires independent f64 forward/VJP oracles and meaningful consumer/safety checks,
not preservation of unused experimental drivers. Suggested selectors are not test
results. Source recovery and the historical TP28/FP14/FN259 baseline remain in
[PLAN](PLAN.md#recall-evidence-and-validation-discipline); those are not native-v10
quality measurements.

Current read-only attribution uses production profile events and their existing
summary/parser tools; enabling synchronized profiling changes execution and is
not ordinary throughput measurement. Saved-data/nonfinite replay retains its
explicit guarded workflow in the production record rather than an alternate
training driver. Native diagnostics must replay cached learned Fact decisions,
actual executed calls, exact selected spans and mandatory hard projection.
Meaningful CPU selectors include
`native_extractor_replays_cached_fact_decisions_and_actual_rounds_cpu`,
`threshold_score_requires_real_fact_probability_and_keeps_fn_partition_cpu` and
`native_fact_grounding_requires_selected_mentions_in_referenced_groups`.
The explicit GPU probability capture/replay cases remain opt-in, not CPU proof.

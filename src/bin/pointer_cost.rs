//! EXP-004 four-head full-document FP32 cost measurement. Synthetic inputs are cost-only.
//! Run one token length per process so CUDA allocation peaks belong to one shape.

use std::{env, fs, path::PathBuf, time::Instant};
use burn::{module::{Module, ModuleVisitor, Param}, optim::GradientsParams, prelude::*, tensor::TensorData};
use dre_core::{DocumentLayout, gpu_device};
use dre_relations::{AnnotationDenoiserConfig, PointerEndpoint, PointerHead, PointerLogits, PointerState,
    PointerTargets, SlotPlan, SourcePointerContext, SourcePointerDocument, SourceQueryConfig};
use dre_relations::pointer::POINTER_FIELDS;
use serde::Serialize;
use serde_json::{Value, json};

type CubeTensor = burn::backend::wgpu::CubeTensor;
type CubeBackend = burn::backend::wgpu::CubeBackend;
type FusedBackend = burn::backend::fusion::Fusion<CubeBackend>;

struct Options {
    tokens: usize,
    hidden: usize,
    density_numerator: usize,
    density_denominator: usize,
    query_tile: usize,
    warmup: usize,
    rounds: usize,
    output: PathBuf,
    source_model: Option<PathBuf>,
}
impl Options {
    fn parse() -> Result<Option<Self>, String> {
        let mut tokens = None;
        let mut numerator = None;
        let mut denominator = None;
        let mut output = None;
        let mut source_model = None;
        let (mut hidden, mut query_tile, mut warmup, mut rounds) = (512, 64, 3, 10);
        let mut args = env::args().skip(1);
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                println!("pointer_cost --tokens T --density-numerator N --density-denominator D --output PATH [--source-model SOURCE.bpk] [--hidden 512] [--query-tile 64] [--warmup 3] [--rounds 10]\nRequires --features cuda. Run T=512,2048,4096 in separate processes; production density is N=10,D=29.");
                return Ok(None);
            }
            let value = args.next().ok_or_else(|| format!("missing value for {flag}"))?;
            if flag == "--output" { output = Some(PathBuf::from(value)); continue; }
            if flag == "--source-model" { source_model = Some(PathBuf::from(value)); continue; }
            let number = value.parse::<usize>().map_err(|error| format!("{flag}: {error}"))?;
            match flag.as_str() {
                "--tokens" => tokens = Some(number),
                "--density-numerator" => numerator = Some(number),
                "--density-denominator" => denominator = Some(number),
                "--hidden" => hidden = number,
                "--query-tile" => query_tile = number,
                "--warmup" => warmup = number,
                "--rounds" => rounds = number,
                _ => return Err(format!("unknown argument {flag}")),
            }
        }
        let options = Self {
            tokens: tokens.ok_or("--tokens is required")?, hidden,
            density_numerator: numerator.ok_or("--density-numerator is required")?,
            density_denominator: denominator.ok_or("--density-denominator is required")?,
            query_tile, warmup, rounds, output: output.ok_or("--output is required")?, source_model,
        };
        if options.tokens < 8 || options.hidden == 0 || options.query_tile == 0 || options.warmup == 0 || options.rounds == 0 {
            return Err("tokens must be at least8; hidden, query tile, warmup and rounds must be positive".into());
        }
        Ok(Some(options))
    }
}

#[derive(Default)]
struct Buffers(Vec<CubeTensor>);
impl Buffers {
    fn push<const D: usize>(&mut self, tensor: Tensor<D>) {
        let tensor = tensor.inner().try_into_primitive::<FusedBackend>()
            .expect("pointer_cost requires the fused Cube backend");
        self.0.push(tensor.client.clone().resolve_tensor_float::<CubeBackend>(tensor));
    }
    fn synchronize(&self) -> Result<(), String> {
        if let Some(first) = self.0.first() {
            burn::cubecl::future::block_on(first.client.sync_buffers(self.0.iter().map(|tensor| &tensor.handle)))
                .map_err(|error| error.to_string())?;
        }
        Ok(())
    }
}
struct ModelBuffers<'a> {
    gradients: Option<&'a GradientsParams>,
    buffers: &'a mut Buffers,
}
impl ModuleVisitor for ModelBuffers<'_> {
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
        match self.gradients {
            Some(gradients) => {
                if let Some(gradient) = gradients.get::<D>(parameter.id) { self.buffers.push(gradient); }
            }
            None => self.buffers.push(parameter.val()),
        }
    }
}

struct SyntheticSource {
    text: String,
    offsets: Vec<(usize, usize)>,
}
impl SyntheticSource {
    fn new(tokens: usize) -> Self {
        let pieces = ["Alpha", " ", "éclair", " ", "東京", " ", "𐀀eta", ". "];
        let bytes = (tokens / pieces.len()) * pieces.iter().map(|piece| piece.len()).sum::<usize>()
            + pieces[..tokens % pieces.len()].iter().map(|piece| piece.len()).sum::<usize>();
        let mut text = String::with_capacity(bytes);
        let mut offsets = Vec::with_capacity(tokens);
        for position in 0..tokens {
            let start = text.len();
            text.push_str(pieces[position % pieces.len()]);
            offsets.push((start, text.len()));
        }
        Self {text, offsets}
    }
    fn alternatives(&self, queries: usize) -> Vec<[Vec<PointerEndpoint>; POINTER_FIELDS]> {
        let blocks = self.offsets.len() / 8;
        (0..queries).map(|query| {
            let first = (query % blocks) * 8;
            // Both targets select inside multi-byte token covers, never an invalid UTF-8 position.
            [vec![PointerEndpoint {token: first + 2, byte_offset: 2}],
             vec![PointerEndpoint {token: first + 2, byte_offset: 7}],
             vec![PointerEndpoint {token: first + 6, byte_offset: 4}],
             vec![PointerEndpoint {token: first + 6, byte_offset: 7}]]
        }).collect()
    }
}

fn features(positions: usize, hidden: usize, phase: usize, device: &Device) -> Tensor<3> {
    let values = (0..positions * hidden).map(|index| {
        let angle = ((index + phase) % 4093) as f64 * 0.017;
        (angle.sin() * 0.4 + (angle * 0.73).cos() * 0.2) as f32
    }).collect();
    Tensor::from_data(TensorData::new(values, [1, positions, hidden]), device).require_grad()
}

#[derive(Serialize)]
struct LegacyParameters {
    source_model: String,
    source_hidden: usize,
    entity_pointer_total: usize,
    entity_pointer_removed: usize,
    retained_none: usize,
    span_proposer_total: usize,
    span_start_end: usize,
    span_other: usize,
    tensors: Vec<Value>,
}

fn source_parameters(path: &PathBuf) -> Result<LegacyParameters, String> {
    // BurnPack keeps tensor payloads file-backed; only names, shapes and IDs are inspected.
    let stored = burn::store::burn_pack::Reader::from_file_exact(path).map_err(|error| error.to_string())?
        .into_tensors().map_err(|error| error.to_string())?;
    let (mut pointer, mut retained_none, mut spans, mut boundaries) = (0usize, 0usize, 0usize, 0usize);
    let mut tensors = Vec::new();
    for tensor in stored {
        if tensor.param_id.is_none() { continue; }
        let span = tensor.name.starts_with("span_proposer.");
        let old_pointer = tensor.name.strip_prefix("denoiser.pointer_head.");
        if !span && old_pointer.is_none() { continue; }
        let count = tensor.shape.num_elements();
        let retained = old_pointer == Some("none");
        if let Some(name) = old_pointer {
            if !(name == "none" || name == "subject_mask" || name == "object_mask"
                || name.starts_with("subject_query.") || name.starts_with("object_query.")) {
                return Err(format!("source pointer tensor is not from the legacy entity head: {}", tensor.name));
            }
            pointer += count;
            if retained { retained_none += count; }
        }
        if span {
            spans += count;
            if tensor.name.starts_with("span_proposer.start.") || tensor.name.starts_with("span_proposer.end.") {
                boundaries += count;
            }
        }
        tensors.push(json!({"name": tensor.name, "shape": tensor.shape.to_vec(),
            "parameters": count, "param_id": tensor.param_id, "retained_none": retained}));
    }
    if spans == 0 || retained_none == 0 || pointer != 2 * retained_none * retained_none + 3 * retained_none {
        return Err("source model does not contain the expected legacy proposer and entity-pointer shapes".into());
    }
    Ok(LegacyParameters {source_model: path.display().to_string(), source_hidden: retained_none,
        entity_pointer_total: pointer, entity_pointer_removed: pointer - retained_none, retained_none,
        span_proposer_total: spans, span_start_end: boundaries, span_other: spans - boundaries, tensors})
}

fn memory_snapshot() -> Result<Value, String> {
    #[cfg(feature = "cuda")]
    {
        let cuda = burn::cubecl::cuda::cuda_memory_usage();
        let report = burn::cubecl::Device::from(burn::cubecl::cuda::CudaDevice::default()).client()
            .memory_report(burn::cubecl::MemoryScope::Device);
        let usage = report.usage();
        Ok(json!({
            "cuda_backing_current_bytes": cuda.committed_bytes,
            "cuda_backing_peak_bytes": cuda.peak_committed_bytes,
            "cuda_reservation_current_bytes": cuda.reserved_bytes,
            "cuda_reservation_peak_bytes": cuda.peak_reserved_bytes,
            "runtime_live_bytes": usage.bytes_in_use,
            "runtime_pool_reserved_bytes": usage.bytes_reserved,
        }))
    }
    #[cfg(not(feature = "cuda"))]
    { Err("pointer_cost requires --features cuda".into()) }
}

#[derive(Serialize)]
struct Sample {
    context_prepare_seconds: f64,
    forward_seconds: f64,
    loss_forward_seconds: f64,
    backward_seconds: f64,
    training_round_seconds: f64,
    round_with_context_seconds: f64,
    loss: f32,
    parameter_gradient_tensors: usize,
}

struct Workload<'a> {
    head: &'a PointerHead,
    source: &'a SyntheticSource,
    plan: &'a SlotPlan,
    source_features: &'a Tensor<3>,
    query_features: &'a Tensor<3>,
    alternatives: &'a [[Vec<PointerEndpoint>; POINTER_FIELDS]],
    weights: &'a [[f32; POINTER_FIELDS]],
    tile: usize,
}
impl Workload<'_> {
    fn round(&self) -> Result<Sample, String> {
        let device = self.query_features.device();
        let queries = self.plan.slots_per_row();
        let context_started = Instant::now();
        let context = SourcePointerContext::new(self.plan, self.source_features.clone(),
            &[SourcePointerDocument {row: 0, document: 0, first_token: 0, text: &self.source.text, token_offsets: &self.source.offsets}],
            self.head.none.val())?;
        let state = PointerState::masked(&context);
        let targets = PointerTargets::new(&context, self.alternatives, self.weights, &device)?;
        let mut prepared = Buffers::default();
        prepared.push(context.values.clone());
        prepared.push(context.prior.clone());
        prepared.push(context.offset_features.clone());
        prepared.push(state.visibility.clone());
        prepared.push(state.observed.clone());
        prepared.push(targets.weights.clone());
        prepared.synchronize()?;
        drop(prepared);
        let context_prepare_seconds = context_started.elapsed().as_secs_f64();

        let forward_started = Instant::now();
        let chunks = (0..queries).step_by(self.tile).map(|first| {
            let end = (first + self.tile).min(queries);
            self.head.logits(self.query_features.clone().slice([0..1, first..end]), &context, first..end)
        }).collect();
        let logits = PointerLogits::cat(chunks);
        let mut forward_buffers = Buffers::default();
        for field in 0..POINTER_FIELDS {
            forward_buffers.push(logits.token[field].clone());
            forward_buffers.push(logits.byte[field].clone());
        }
        forward_buffers.synchronize()?;
        drop(forward_buffers);
        let forward_seconds = forward_started.elapsed().as_secs_f64();

        let loss_started = Instant::now();
        let loss = self.head.loss_fields(&logits, &state, &context, &targets).into_iter()
            .map(|field| field.mean()).reduce(|left, right| left + right).expect("four pointer losses");
        let loss_value: f32 = loss.clone().inner().into_scalar();
        if !loss_value.is_finite() { return Err(format!("nonfinite pointer loss {loss_value}")); }
        let loss_forward_seconds = loss_started.elapsed().as_secs_f64();

        let backward_started = Instant::now();
        let gradients = loss.backward();
        let source_gradient = self.source_features.grad(&gradients).ok_or("missing source-feature gradient")?;
        let query_gradient = self.query_features.grad(&gradients).ok_or("missing query-feature gradient")?;
        let gradients = GradientsParams::from_grads(gradients, self.head);
        if gradients.len() < POINTER_FIELDS * 2 { return Err("missing pointer-head gradients".into()); }
        let mut backward_buffers = Buffers::default();
        backward_buffers.push(source_gradient);
        backward_buffers.push(query_gradient);
        self.head.visit(&mut ModelBuffers {gradients: Some(&gradients), buffers: &mut backward_buffers});
        backward_buffers.synchronize()?;
        let backward_seconds = backward_started.elapsed().as_secs_f64();
        let training_round_seconds = forward_seconds + loss_forward_seconds + backward_seconds;
        Ok(Sample {context_prepare_seconds, forward_seconds, loss_forward_seconds, backward_seconds,
            training_round_seconds, round_with_context_seconds: context_prepare_seconds + training_round_seconds,
            loss: loss_value, parameter_gradient_tensors: gradients.len()})
    }
}

fn summary(samples: &[Sample], cells: u64, tokens: usize) -> Value {
    let mean = |value: fn(&Sample) -> f64| samples.iter().map(value).sum::<f64>() / samples.len() as f64;
    let forward = mean(|sample| sample.forward_seconds);
    let backward = mean(|sample| sample.backward_seconds);
    let training = mean(|sample| sample.training_round_seconds);
    let mut ordered: Vec<f64> = samples.iter().map(|sample| sample.training_round_seconds).collect();
    ordered.sort_by(f64::total_cmp);
    let median = if ordered.len() % 2 == 0 {(ordered[ordered.len() / 2 - 1] + ordered[ordered.len() / 2]) * 0.5}
        else {ordered[ordered.len() / 2]};
    json!({
        "context_prepare_mean_seconds": mean(|sample| sample.context_prepare_seconds),
        "forward_mean_seconds": forward,
        "loss_forward_mean_seconds": mean(|sample| sample.loss_forward_seconds),
        "backward_mean_seconds": backward,
        "training_round_mean_seconds": training,
        "training_round_median_seconds": median,
        "round_with_context_mean_seconds": mean(|sample| sample.round_with_context_seconds),
        "token_score_cells_per_forward_second": cells as f64 / forward,
        "token_score_cells_per_training_second": cells as f64 / training,
        "source_tokens_per_training_second": tokens as f64 / training,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Some(options) = Options::parse()? else { return Ok(()); };
    if !cfg!(feature = "cuda") { return Err("pointer_cost requires --features cuda; no Vulkan run is performed".into()); }
    let query_rule = SourceQueryConfig {minimum: 64, density_numerator: options.density_numerator,
        density_denominator: options.density_denominator};
    query_rule.validate()?;
    let queries = query_rule.count(options.tokens);
    let cells = (POINTER_FIELDS as u64).checked_mul(queries as u64)
        .and_then(|value| value.checked_mul(options.tokens as u64 + 1)).ok_or("pointer score count overflow")?;
    let layout = DocumentLayout::one_document_per_row(&[options.tokens], options.tokens);
    let plan = SlotPlan::queries(&layout, &[vec![queries]])?;
    let legacy_parameters = options.source_model.as_ref().map(source_parameters).transpose()?;
    let device = gpu_device().autodiff();
    device.seed(24897);
    let head = PointerHead::new(options.hidden, &device);
    // Module counts inspect lazy shapes without allocating the unrelated denoiser parameters.
    let parameter_counts = {
        let denoiser = AnnotationDenoiserConfig::new().with_hidden(options.hidden).init(&device);
        let pointer = head.num_params();
        let query = denoiser.source_query.num_params();
        let position = denoiser.source_query_position.num_params();
        let component_delta = legacy_parameters.as_ref().filter(|source| source.source_hidden == options.hidden)
            .map(|source| (pointer + query + position) as i64
                - source.entity_pointer_total as i64 - source.span_proposer_total as i64);
        json!({
            "pointer_head": pointer,
            "source_query": query,
            "source_query_position": position,
            "source_query_initialization_total": query + position,
            "new_pointer_and_query_total": pointer + query + position,
            "method": "Module::num_params on actual PointerHead and AnnotationDenoiser query fields; lazy shapes only",
            "legacy_entity_pointer_reference_at_benchmark_hidden": {
                "parameters": 2 * options.hidden * options.hidden + 3 * options.hidden,
                "method": "two bias-free H-by-H query matrices and three H embeddings",
            },
            "legacy_source": legacy_parameters,
            "component_parameter_delta": component_delta,
            "delta_scope": "pointer head and dynamic query initialization minus source pointer/proposer totals; not whole-model delta",
        })
    };
    let source = SyntheticSource::new(options.tokens);
    let source_features = features(options.tokens, options.hidden, 3, &device);
    let query_features = features(queries, options.hidden, 701, &device);
    let alternatives = source.alternatives(queries);
    let weights = vec![[1.0; POINTER_FIELDS]; queries];
    let mut initialized = Buffers::default();
    initialized.push(source_features.clone());
    initialized.push(query_features.clone());
    head.visit(&mut ModelBuffers {gradients: None, buffers: &mut initialized});
    initialized.synchronize()?;
    drop(initialized);
    let workload = Workload {head: &head, source: &source, plan: &plan, source_features: &source_features,
        query_features: &query_features, alternatives: &alternatives, weights: &weights, tile: options.query_tile};
    let before_warmup = memory_snapshot()?;
    for _ in 0..options.warmup { workload.round()?; }
    let after_warmup = memory_snapshot()?;
    let mut samples = Vec::with_capacity(options.rounds);
    for _ in 0..options.rounds { samples.push(workload.round()?); }
    let after_measurement = memory_snapshot()?;
    let report = json!({
        "schema": 1, "measurement": "exp004_full_document_pointer_cost", "dtype": "f32", "autodiff_forward": true,
        "source": {"kind": "deterministic_synthetic_piece_covers_cost_only", "tokens": options.tokens,
            "raw_utf8_bytes": source.text.len(), "pieces": ["Alpha", " ", "éclair", " ", "東京", " ", "𐀀eta", ". "],
            "targets": "in-piece clair and eta UTF-8 endpoints; not a quality dataset"},
        "hidden": options.hidden, "batch": 1, "queries": queries,
        "parameter_counts": parameter_counts,
        "query_rule": {"minimum": 64, "density_numerator": options.density_numerator, "density_denominator": options.density_denominator},
        "query_tile": options.query_tile, "token_choices_per_field": options.tokens + 1,
        "token_score_cells_per_round": cells, "token_score_count_formula": "4*M*(T+1)",
        "source_window": null, "key_sampling": false, "source_token_square": false,
        "warmup_rounds": options.warmup, "measured_rounds": options.rounds,
        "timing_scope": "forward includes four token heads, start expectations, four predicted-byte heads and runtime concat; loss separately includes exact gold-token byte CE; backward includes source/query/head gradients; context preparation separate",
        "memory_scope": "entire process including initialization/warmup; CUDA backing includes retained allocator pages, excludes context/driver and CPU memory; live values are snapshots, not peak activations",
        "summary": summary(&samples, cells, options.tokens), "samples": samples,
        "memory": {"before_warmup": before_warmup, "after_warmup": after_warmup, "after_measurement": after_measurement},
    });
    if let Some(parent) = options.output.parent().filter(|parent| !parent.as_os_str().is_empty()) { fs::create_dir_all(parent)?; }
    let encoded = serde_json::to_string_pretty(&report)?;
    fs::write(&options.output, format!("{encoded}\n"))?;
    println!("{encoded}");
    Ok(())
}

#[cfg(test)]
mod exp004_tests {
    use super::*;

    #[test]
    fn exp004_cost_source_has_exact_utf8_covers_and_in_piece_targets() {
        for tokens in [8, 17, 512, 2048, 4096] {
            let source = SyntheticSource::new(tokens);
            assert_eq!(source.offsets.len(), tokens);
            let mut previous = 0;
            for &(start, end) in &source.offsets {
                assert_eq!(start, previous);
                assert!(source.text.get(start..end).is_some());
                previous = end;
            }
            assert_eq!(previous, source.text.len());
            for fields in source.alternatives(137) {
                let raw = |endpoint: PointerEndpoint| {
                    let (start, end) = source.offsets[endpoint.token];
                    assert!(endpoint.byte_offset <= end - start);
                    let offset = start + endpoint.byte_offset;
                    assert!(source.text.is_char_boundary(offset));
                    offset
                };
                assert_eq!(&source.text[raw(fields[0][0])..raw(fields[1][0])], "clair");
                assert_eq!(&source.text[raw(fields[2][0])..raw(fields[3][0])], "eta");
            }
        }
    }

    #[test]
    fn exp004_cost_full_document_score_counts() {
        let config = SourceQueryConfig {minimum: 64, density_numerator: 10, density_denominator: 29};
        assert!(config.validate().is_ok());
        assert_eq!(POINTER_FIELDS, 4);
        for (tokens, queries, cells) in [(512, 177, 363_204), (2048, 707, 5_794_572), (4096, 1413, 23_156_244)] {
            assert_eq!(config.count(tokens), queries);
            assert_eq!(POINTER_FIELDS * queries * (tokens + 1), cells);
        }
    }
}

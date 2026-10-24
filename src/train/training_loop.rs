//! Training loop (spec §8.1–§8.3, PLAN M5/M8/M9).
//!
//! * Phase 1 trains the encoder, pair encoder and baseline head on the `NO_RELATION`-weighted relation loss.
//! * Phase 2 trains the annotation denoiser and its four boundary pointer heads with the production EXP-004
//!   objective ([`phase2_objective`]): each synthetic document is converted once to a production example
//!   ([`Example::production_example`]), the shared planner packs the step's documents into microbatches, and
//!   half of the documents (by a per-step hash) train with their provided entities, the other half with
//!   full-source queries matched to the annotated relations. Encoder and pair-encoder parameters are frozen.
//! * AdamW in one parameter group (spec §8.3), linear warmup + cosine, gradients clipped to a global L2 norm.
//!   With `optimizer.lngram_tables_reference_rule` the Lngram n-gram tables follow the official Lngram code
//!   instead (learning rate × 5, weight decay 0) through a second AdamW over those parameters only.
//! * Each step logs loss, gradient norm, learning rate, wall time between device syncs and the driver-resident
//!   memory snapshot; the held-out synthetic split is evaluated periodically (relation F1 excluding
//!   `NO_RELATION`).

use std::collections::HashSet;
use std::fmt;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::optim::{AdamWConfig, GradientsAccumulator, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use dre_core::gpu_device;
use dre_relations::{PlanError, TokenSpan, decode, relation_loss};
use dre_text::SentencePieceTokenizer;
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde::Serialize;

use crate::config::{
    ConfigError, LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER, LNGRAM_TABLE_WEIGHT_DECAY, OntologyConfig,
    RelationExtractorConfig, TextConfig,
};
use crate::extract::{EntityMentions, EntityMentionsFile, SpanInput};
use crate::eval::metrics_language_slices::RelationMetrics;
use crate::memory::{DriverMemory, driver_memory};
use crate::model::RelationExtractor;
use crate::train::batch::{Batch, BatchSettings};
use crate::train::production_data::ProductionExample;
use crate::train::production_loop::{phase2_objective, phase2_plans};
use crate::train::production_packing::{MicrobatchLimits, PlannedMicrobatch};
use crate::train::checkpoint_bundle::{
    BundleError, BundleManifest, BundleState, TokenizerFiles, load_bundle, save_bundle,
};
use crate::train::multilingual_sampling::{BucketBatcher, DocumentStats};
use crate::train::synthetic::{Example, Language, SyntheticError, generate_corpus};

/// The fixture tokenizer of `dre-text` (V = 4099), used until the production tokenizer exists (PLAN D3).
pub fn fixture_tokenizer_config() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/dre-text/tests/fixtures/fixture_unigram_4099.json")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Phase 1: encoder + pair encoder + baseline head.
    Baseline,
    /// Phase 2: annotation denoiser.
    Denoiser,
}

impl Phase {
    pub fn number(self) -> u8 {
        match self {
            Phase::Baseline => 1,
            Phase::Denoiser => 2,
        }
    }

    pub fn from_number(number: u8) -> Option<Self> {
        match number {
            1 => Some(Phase::Baseline),
            2 => Some(Phase::Denoiser),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrainOptions {
    pub phase: Phase,
    pub steps: usize,
    pub batch: usize,
    /// Longest synthetic document (tokens).
    pub max_tokens: usize,
    /// Override `train.pack_documents` (default from the config: packing on).
    pub pack_documents: Option<bool>,
    /// Override `train.packed_row_tokens`; without it the capacity grows to `2 · max_tokens` (at most the
    /// encoder's `max_tokens`) when the configured one is shorter than a document.
    pub packed_row_tokens: Option<usize>,
    pub output: PathBuf,
    /// Bundle to start from (required for phase 2: the trained phase-1 encoder).
    pub init: Option<PathBuf>,
    /// Tokenizer config used when starting from scratch.
    pub tokenizer: PathBuf,
    pub warmup_steps: usize,
    /// Evaluate the held-out split every this many steps (0: only after the last step).
    pub eval_interval: usize,
    pub train_documents: Option<usize>,
    pub heldout_documents: Option<usize>,
    pub learning_rate: Option<f64>,
    /// Enable `optimizer.lngram_tables_reference_rule` (official Lngram table group) for this run.
    pub lngram_tables_reference_rule: bool,
    /// Print one line per step and evaluation.
    pub verbose: bool,
    /// Write the first this many held-out documents as `heldout/<id>.txt`, `<id>.entities.json` (the `extract`
    /// input) and `<id>.gold.json` into the output directory.
    pub export_heldout: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct StepRecord {
    pub step: usize,
    pub loss: f64,
    pub baseline_loss: Option<f64>,
    pub joint_nll: Option<f64>,
    /// Weighted evidence boundary loss (phase 2 only).
    pub evidence_loss: Option<f64>,
    /// Global gradient L2 norm before clipping.
    pub gradient_norm: f64,
    pub learning_rate: f64,
    /// Wall time of the whole step (batch build, forward, backward, optimizer) ending with a device sync.
    pub seconds: f64,
    /// Padded row length `T` (largest over the step's microbatches), number of rows `B` (rows < documents when
    /// packing) and real annotation slots (candidate pairs in phase 1; provided pairs plus source queries in
    /// phase 2).
    pub batch_tokens: usize,
    pub batch_rows: usize,
    pub slots: usize,
    pub driver_memory: Option<DriverMemory>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalRecord {
    pub step: usize,
    pub phase: u8,
    pub seconds: f64,
    pub metrics: RelationMetrics,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum MetricLine<'a> {
    Step(&'a StepRecord),
    Eval(&'a EvalRecord),
}

#[derive(Debug)]
pub struct TrainReport {
    pub steps: Vec<StepRecord>,
    pub evaluations: Vec<EvalRecord>,
    pub bundle: PathBuf,
    pub manifest: BundleManifest,
    pub config: RelationExtractorConfig,
    /// The trained model (autodiff device), identical to the bundle's weights.
    pub model: RelationExtractor,
    /// Temperature-balanced language probabilities of the training sampler.
    pub language_target: Vec<(Language, f64)>,
    pub train_documents: usize,
    pub heldout_documents: usize,
}

#[derive(Debug)]
pub enum TrainError {
    Bundle(BundleError),
    Config(ConfigError),
    Data(SyntheticError),
    Plan(PlanError),
    Io(PathBuf, String),
    NonFinite { step: usize, loss: f64, gradient_norm: f64 },
    Options(String),
}

impl fmt::Display for TrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bundle(error) => write!(f, "{error}"),
            Self::Config(error) => write!(f, "{error}"),
            Self::Data(error) => write!(f, "{error}"),
            Self::Plan(error) => write!(f, "slot plan: {error}"),
            Self::Io(path, error) => write!(f, "{}: {error}", path.display()),
            Self::NonFinite { step, loss, gradient_norm } => {
                write!(f, "step {step}: loss {loss} / gradient norm {gradient_norm} is not finite")
            }
            Self::Options(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for TrainError {}

impl From<BundleError> for TrainError {
    fn from(error: BundleError) -> Self {
        Self::Bundle(error)
    }
}

impl From<ConfigError> for TrainError {
    fn from(error: ConfigError) -> Self {
        Self::Config(error)
    }
}

impl From<SyntheticError> for TrainError {
    fn from(error: SyntheticError) -> Self {
        Self::Data(error)
    }
}

impl From<PlanError> for TrainError {
    fn from(error: PlanError) -> Self {
        Self::Plan(error)
    }
}

/// `Σ ‖g‖²` over every parameter that received a gradient.
struct SquaredNorm<'a> {
    grads: &'a GradientsParams,
    total: Option<Tensor<1>>,
    scale: Option<f64>,
}

impl ModuleVisitor for SquaredNorm<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(grad) = self.grads.get::<D>(param.id) {
            let grad = if let Some(scale)=self.scale {grad.div_scalar(scale)} else {grad};
            let squared = grad.square().sum();
            self.total = Some(match self.total.take() {
                Some(total) => total + squared,
                None => squared,
            });
        }
    }
}

struct MaximumGradient<'a> { grads: &'a GradientsParams, maximum: Option<Tensor<1>> }
impl ModuleVisitor for MaximumGradient<'_> {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        if let Some(grad)=self.grads.get::<D>(param.id) {
            let value=grad.abs().max();
            self.maximum=Some(match self.maximum.take() {Some(maximum)=>maximum.max_pair(value),None=>value});
        }
    }
}

pub(super) fn global_gradient_norm(model:&impl Module,grads:&GradientsParams)->f64 {
    let mut norm = SquaredNorm { grads, total: None, scale: None };
    model.visit(&mut norm);
    let norm = norm.total.map_or(0.0, |total| f64::from(total.into_scalar::<f32>()).sqrt());
    if !norm.is_infinite() { return norm; }
    // Finite gradients can overflow when squared in FP32. Only this rare path pays for a
    // maximum and rescaled reduction. Actual NaN/Inf gradients remain nonfinite and are rejected.
    let mut maximum=MaximumGradient {grads,maximum:None};
    model.visit(&mut maximum);
    let maximum=maximum.maximum.map_or(0.0,|value|f64::from(value.into_scalar::<f32>()));
    if !maximum.is_finite() || maximum == 0.0 { return norm; }
    let mut scaled=SquaredNorm {grads,total:None,scale:Some(maximum)};
    model.visit(&mut scaled);
    maximum*scaled.total.map_or(0.0,|total|f64::from(total.into_scalar::<f32>()).sqrt())
}

/// Scales every gradient and moves the gradients of `table_ids` into their own set.
struct ScaleAndSplit<'a> {
    grads: &'a mut GradientsParams,
    tables: GradientsParams,
    table_ids: &'a HashSet<ParamId>,
    scale: Option<f64>,
}

impl ModuleVisitor for ScaleAndSplit<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(grad) = self.grads.remove::<D>(param.id) {
            let grad = match self.scale {
                Some(scale) => grad.mul_scalar(scale),
                None => grad,
            };
            if self.table_ids.contains(&param.id) {
                self.tables.register(param.id, grad);
            } else {
                self.grads.register(param.id, grad);
            }
        }
    }
}

/// Global-norm clipping, then `(other gradients, gradients of table_ids, norm before clipping)`.
pub fn clip_and_split(
    model: &RelationExtractor,
    mut grads: GradientsParams,
    table_ids: &HashSet<ParamId>,
    max_norm: f64,
) -> (GradientsParams, GradientsParams, f64) {
    let norm = global_gradient_norm(model, &grads);
    let scale = (norm.is_finite() && norm > max_norm).then(|| max_norm / norm);
    let mut split = ScaleAndSplit { grads: &mut grads, tables: GradientsParams::new(), table_ids, scale };
    model.visit(&mut split);
    let tables = split.tables;
    (grads, tables, norm)
}

/// AdamW with the run's betas/epsilon and the given decoupled weight decay (clipping is done before the step).
fn adamw(config: &crate::config::OptimizerConfig, weight_decay: f64) -> ModuleOptimizer {
    AdamWConfig::new()
        .with_beta_1(config.beta_1 as f32)
        .with_beta_2(config.beta_2 as f32)
        .with_epsilon(config.epsilon as f32)
        .with_weight_decay(weight_decay as f32)
        .init()
}

fn host_f32<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec_as::<f32>().expect("float tensor data")
}

/// Relation metrics of `model` (plain device) on `examples` for the phase's output head.
pub fn evaluate(
    model: &RelationExtractor,
    config: &RelationExtractorConfig,
    examples: &[Example],
    phase: Phase,
    batch: usize,
    settings: &BatchSettings,
    device: &Device,
) -> Result<RelationMetrics, TrainError> {
    let no_relation = config.no_relation_label();
    let labels = config.ontology.labels.len();
    let mut order: Vec<usize> = (0..examples.len()).collect();
    order.sort_by_key(|&index| examples[index].tokens());
    let mut metrics = RelationMetrics::default();
    for chunk in order.chunks(batch.max(1)) {
        let refs: Vec<&Example> = chunk.iter().map(|&index| &examples[index]).collect();
        let batch = Batch::new(&refs, settings, device)?;
        let inputs = &batch.inputs;
        let m = inputs.plan.slots_per_row();
        if m == 0 {
            continue;
        }
        let encoded = model.encode(&inputs.input_ids, &inputs.layout);
        match phase {
            Phase::Baseline => {
                let logits = host_f32(model.baseline_logits(&encoded, &inputs.layout, &inputs.slots, config.train.slot_chunk));
                for (row, slots) in inputs.plan.rows().iter().enumerate() {
                    for k in 0..slots.len() {
                        let flat = row * m + k;
                        let scores = &logits[flat * labels..(flat + 1) * labels];
                        let predicted = argmax(scores);
                        let example = batch.example(&refs, row, slots[k].document);
                        metrics.add(example.language().code(), predicted, batch.targets.label(flat), no_relation);
                    }
                }
            }
            Phase::Denoiser => {
                let pairs=model.pair_features(&encoded,&inputs.slots);
                let cache=model.denoiser.prepare(encoded.h_early.clone(),encoded.h_final.clone(),&inputs.layout);
                let output=crate::guidance::run_guided_episode(model,config,&inputs.plan,&inputs.slots,&pairs,&cache,
                    &crate::guidance::unknown_facts(&inputs.plan), |_|{}).map_err(TrainError::Options)?;
                let predictions = decode(&inputs.plan, &output.state, usize::MAX, 1.0);
                let mut next_in_row = vec![0usize; inputs.plan.batch()];
                for mut prediction in predictions {
                    let flat = prediction.row * m + next_in_row[prediction.row];
                    prediction.label=output.decision.labels[flat];
                    if prediction.label==no_relation{prediction.evidence=None;}
                    next_in_row[prediction.row] += 1;
                    let gold = batch.targets.label(flat);
                    let example = batch.example(&refs, prediction.row, prediction.document);
                    metrics.add(example.language().code(), prediction.label, gold, no_relation);
                    if prediction.label == gold
                        && gold != no_relation
                        && let Some((start, end)) = batch.targets.evidence(flat)
                    {
                        let first = inputs.plan.document_range(prediction.row, prediction.document).0;
                        metrics.evidence_total += 1;
                        if prediction.evidence == Some(TokenSpan::new(start - first, end + 1 - first)) {
                            metrics.evidence_exact += 1;
                        }
                    }
                }
            }
        }
    }
    Ok(metrics)
}

fn argmax(values: &[f32]) -> usize {
    values.iter().enumerate().fold((0, f32::NEG_INFINITY), |best, (index, &v)| if v > best.1 { (index, v) } else { best }).0
}

/// Writes held-out documents with their provided entities (the `extract` input format, ids `e1, e2, …`) and gold
/// relations in raw byte offsets.
fn export_heldout(dir: &Path, examples: &[Example]) -> Result<(), TrainError> {
    if examples.is_empty() {
        return Ok(());
    }
    let io = |path: &Path| {
        let path = path.to_owned();
        move |error: std::io::Error| TrainError::Io(path, error.to_string())
    };
    std::fs::create_dir_all(dir).map_err(io(dir))?;
    let span = |span: &dre_text::ByteSpan| SpanInput { start_byte: span.start(), end_byte: span.end() };
    for example in examples {
        let document = &example.document;
        let base = dir.join(&document.id);
        let text_path = base.with_extension("txt");
        std::fs::write(&text_path, &document.text).map_err(io(&text_path))?;
        let entities = EntityMentionsFile {
            entities: document
                .entities
                .iter()
                .enumerate()
                .map(|(index, entity)| EntityMentions {
                    id: format!("e{}", index + 1),
                    mentions: entity.mentions.iter().map(span).collect(),
                })
                .collect(),
        };
        let entities_path = base.with_extension("entities.json");
        let json = serde_json::to_string_pretty(&entities).expect("entities serialize");
        std::fs::write(&entities_path, json).map_err(io(&entities_path))?;
        let gold: Vec<serde_json::Value> = document
            .relations
            .iter()
            .map(|relation| {
                serde_json::json!({
                    "subject_entity_id": format!("e{}", relation.subject + 1),
                    "predicate_id": relation.label,
                    "object_entity_id": format!("e{}", relation.object + 1),
                    "evidence": [span(&relation.evidence)],
                })
            })
            .collect();
        let gold_path = base.with_extension("gold.json");
        let json = serde_json::to_string_pretty(&serde_json::json!({ "relations": gold })).expect("gold serializes");
        std::fs::write(&gold_path, json).map_err(io(&gold_path))?;
    }
    Ok(())
}

/// Gradients and logged values of one optimizer step.
struct StepOutcome {
    grads: GradientsParams,
    loss: f64,
    primary: f64,
    evidence: Option<f64>,
    tokens: usize,
    rows: usize,
    slots: usize,
}

/// Largest annotation slot count of one packed synthetic row (the production planner's default row budget).
const SYNTHETIC_ROW_SLOTS: usize = 512;
/// Granularity of the padded token axis of source-query batches (the planner rounds rows up to it).
const QUERY_TOKEN_AXIS: usize = 256;

/// Planner limits for synthetic phase-2 documents: rows of `packed_row_tokens`, and enough padded budget for all of
/// `documents` in one microbatch.
fn phase2_limits(config: &RelationExtractorConfig, documents: &[ProductionExample]) -> MicrobatchLimits {
    let row_tokens = config.train.packed_row_tokens.max(documents.iter().map(|d| d.tokenized.len()).max().unwrap_or(1));
    let rows = documents.len().max(1).next_power_of_two();
    MicrobatchLimits {
        row_tokens,
        row_slots: SYNTHETIC_ROW_SLOTS,
        max_padded_tokens: rows * row_tokens.div_ceil(QUERY_TOKEN_AXIS) * QUERY_TOKEN_AXIS,
        max_padded_slots: rows * SYNTHETIC_ROW_SLOTS,
        length_bucket: config.train.sampling.length_bucket,
        max_document_tokens: config.encoder.max_tokens,
    }
}

/// The step's microbatches as `(first document, documents, plan)`: with packing the shared planner packs every
/// document of the step; without packing each document is planned alone (one row each), and their gradients are
/// accumulated. Plan placements index into `documents[first..first + documents]`.
fn phase2_microbatches(
    config: &RelationExtractorConfig,
    documents: &[ProductionExample],
    step: usize,
) -> Result<Vec<(usize, usize, PlannedMicrobatch)>, String> {
    let seed = config.train.sampling_seed;
    let groups: Vec<(usize, usize)> = if config.train.pack_documents {
        vec![(0, documents.len())]
    } else {
        (0..documents.len()).map(|index| (index, 1)).collect()
    };
    let mut microbatches = Vec::new();
    for (first, count) in groups {
        let group = &documents[first..first + count];
        for plan in phase2_plans(group, config, &phase2_limits(config, group), step, seed)? {
            microbatches.push((first, count, plan));
        }
    }
    Ok(microbatches)
}

/// Device seed of one microbatch of one step.
fn microbatch_seed(base: u64, step: usize, micro: usize) -> u64 {
    let mut value = base ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (micro as u64).rotate_left(32);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value ^ (value >> 31)
}

/// One phase-2 step on the shared production objective; gradients are accumulated over the planned microbatches.
fn phase2_step(
    model: &RelationExtractor,
    config: &RelationExtractorConfig,
    documents: &[ProductionExample],
    step: usize,
    pad: u32,
    device: &Device,
) -> Result<StepOutcome, TrainError> {
    let seed = config.train.sampling_seed;
    let microbatches = phase2_microbatches(config, documents, step).map_err(TrainError::Options)?;
    let mut accumulator = GradientsAccumulator::<RelationExtractor>::new();
    let mut totals = [0.0f64; 3];
    let (mut tokens, mut rows, mut slots) = (0, 0, 0);
    for (micro, (first, count, physical)) in microbatches.iter().enumerate() {
        device.seed(microbatch_seed(seed, step, micro));
        // Every term is normalized by the step's document count, so per-document microbatches add up to the
        // same loss as one packed microbatch.
        let group = &documents[*first..first + count];
        // This fixed-step synthetic trainer has no continuation-token clock; its A5 episodes use the initial mix.
        let objective = phase2_objective(model, config, group, physical, step, seed, 0, *first, pad, documents.len(), device)
            .map_err(TrainError::Options)?;
        let values = host_f32(Tensor::cat(
            vec![objective.total.clone().inner(), objective.joint_nll.clone().inner(), objective.evidence.clone().inner()],
            0,
        ));
        for (total, value) in totals.iter_mut().zip(values) {
            *total += f64::from(value);
        }
        tokens = tokens.max(physical.tokens);
        rows += physical.placement.len();
        slots += objective.slots;
        if objective.total.is_tracked() {
            accumulator.accumulate(model, GradientsParams::from_grads(objective.total.backward(), model));
        }
    }
    Ok(StepOutcome {
        grads: accumulator.grads(),
        loss: totals[0],
        primary: totals[1],
        evidence: Some(totals[2]),
        tokens,
        rows,
        slots,
    })
}

/// Model, config and tokenizer to train: from a bundle, or freshly initialized for the tokenizer.
fn starting_point(
    options: &TrainOptions,
    device: &Device,
) -> Result<(RelationExtractorConfig, RelationExtractor, TokenizerFiles, SentencePieceTokenizer), TrainError> {
    match &options.init {
        Some(dir) => {
            let bundle = load_bundle(dir, device)?;
            Ok((bundle.config, bundle.model, bundle.tokenizer_files, bundle.tokenizer))
        }
        None => {
            if options.phase == Phase::Denoiser {
                return Err(TrainError::Options("phase 2 starts from a phase-1 bundle (--init)".to_string()));
            }
            let (files, tokenizer) = TokenizerFiles::read(&options.tokenizer)?;
            let text = TextConfig::new(files.model_file_name(), tokenizer.model_sha256_hex(), tokenizer.vocab_size());
            let config = RelationExtractorConfig::for_tokenizer(text, OntologyConfig::synthetic());
            device.seed(config.train.model_seed);
            let model = config.init(device)?;
            Ok((config, model, files, tokenizer))
        }
    }
}

/// Runs one training phase and writes a checkpoint bundle plus `metrics.jsonl` into `options.output`.
pub fn train(options: &TrainOptions) -> Result<TrainReport, TrainError> {
    if options.steps == 0 || options.batch == 0 {
        return Err(TrainError::Options("steps and batch must be positive".to_string()));
    }
    let device = gpu_device().autodiff();
    let plain = gpu_device();
    let (mut config, mut model, tokenizer_files, tokenizer) = starting_point(options, &device)?;

    config.train.max_document_tokens = options.max_tokens.min(config.encoder.max_tokens);
    config.train.optimizer.warmup_steps = options.warmup_steps;
    if let Some(documents) = options.train_documents {
        config.train.train_documents = documents;
    }
    if let Some(documents) = options.heldout_documents {
        config.train.heldout_documents = documents;
    }
    if let Some(learning_rate) = options.learning_rate {
        config.train.optimizer.learning_rate = learning_rate;
    }
    if options.lngram_tables_reference_rule {
        config.train.optimizer.lngram_tables_reference_rule = true;
    }
    if let Some(pack) = options.pack_documents {
        config.train.pack_documents = pack;
    }
    match options.packed_row_tokens {
        Some(tokens) => config.train.packed_row_tokens = tokens,
        None if config.train.packed_row_tokens < config.train.max_document_tokens => {
            config.train.packed_row_tokens = (2 * config.train.max_document_tokens).min(config.encoder.max_tokens);
        }
        None => {}
    }
    config.validate()?;

    let train_set = generate_corpus(
        "train",
        config.train.data_seed,
        config.train.train_documents,
        config.train.max_document_tokens,
        &tokenizer,
        &config.ontology,
    )?;
    let heldout = generate_corpus(
        "heldout",
        config.train.heldout_seed,
        config.train.heldout_documents,
        config.train.max_document_tokens,
        &tokenizer,
        &config.ontology,
    )?;
    std::fs::create_dir_all(&options.output).map_err(|e| TrainError::Io(options.output.clone(), e.to_string()))?;
    export_heldout(&options.output.join("heldout"), &heldout[..options.export_heldout.min(heldout.len())])?;
    let stats: Vec<DocumentStats> = train_set
        .iter()
        .map(|example| DocumentStats {
            language: example.language(),
            tokens: example.tokens(),
            candidates: example.candidate_count(),
        })
        .collect();
    let mut batcher = BucketBatcher::new(&stats, &config.train.sampling, options.batch);
    let settings = BatchSettings {
        length_bucket: config.train.sampling.length_bucket,
        row_tokens: config.row_tokens(),
        labels: config.ontology.labels.len(),
        no_relation_label: config.no_relation_label(),
        no_relation_weight: config.train.denoiser.no_relation_weight,
        pad_id: tokenizer.special_id("<pad>").ok_or_else(|| TrainError::Options("tokenizer has no <pad> token".into()))?,
        pack_documents: config.train.pack_documents,
    };

    let optimizer_config = config.train.optimizer.clone();
    let mut main_optimizer = adamw(&optimizer_config, optimizer_config.weight_decay);
    let mut table_optimizer = adamw(&optimizer_config, LNGRAM_TABLE_WEIGHT_DECAY);
    // Empty unless the Lngram reference rule is enabled: then every parameter is in the main group.
    let table_ids: HashSet<ParamId> = if optimizer_config.lngram_tables_reference_rule {
        model.lngram_table_ids().into_iter().collect()
    } else {
        HashSet::new()
    };
    let mut rng = StdRng::seed_from_u64(config.train.sampling_seed);
    // Phase 2: production examples (converted once) and the historical frozen encoder / pair-encoder policy.
    let production_train: Vec<ProductionExample> = if options.phase == Phase::Denoiser {
        model.encoder = model.encoder.set_require_grad(false);
        model.pairs = model.pairs.set_require_grad(false);
        train_set.iter().map(|example| example.production_example("train", &config.ontology)).collect()
    } else {
        Vec::new()
    };

    let metrics_path = options.output.join("metrics.jsonl");
    let mut metrics_file =
        File::create(&metrics_path).map_err(|e| TrainError::Io(metrics_path.clone(), e.to_string()))?;
    let mut write_line = |line: MetricLine<'_>| -> Result<(), TrainError> {
        let json = serde_json::to_string(&line).expect("metric records serialize");
        writeln!(metrics_file, "{json}").map_err(|e| TrainError::Io(metrics_path.clone(), e.to_string()))
    };

    let mut steps = Vec::with_capacity(options.steps);
    let mut evaluations = Vec::new();
    let run_evaluation = |model: &RelationExtractor, step: usize| -> Result<EvalRecord, TrainError> {
        let started = Instant::now();
        let metrics = evaluate(&model.valid(), &config, &heldout, options.phase, options.batch, &settings, &plain)?;
        Ok(EvalRecord { step, phase: options.phase.number(), seconds: started.elapsed().as_secs_f64(), metrics })
    };

    for step in 0..options.steps {
        let started = Instant::now();
        let rows = batcher.next_batch(&mut rng);
        let learning_rate = optimizer_config.learning_rate_at(step, options.steps);
        let outcome = match options.phase {
            Phase::Baseline => {
                let examples: Vec<&Example> = rows.iter().map(|&index| &train_set[index]).collect();
                let batch = Batch::new(&examples, &settings, &device)?;
                let inputs = &batch.inputs;
                let encoded = model.encode(&inputs.input_ids, &inputs.layout);
                let logits = model.baseline_logits(&encoded, &inputs.layout, &inputs.slots, config.train.slot_chunk);
                let relation = relation_loss(logits, &batch.targets.tensors(&device), 1.0);
                let value = f64::from(host_f32(relation.clone().inner())[0]);
                StepOutcome {
                    grads: GradientsParams::from_grads(relation.backward(), &model),
                    loss: value,
                    primary: value,
                    evidence: None,
                    tokens: inputs.layout.host.tokens(),
                    rows: inputs.layout.host.batch(),
                    slots: inputs.plan.slot_count(),
                }
            }
            Phase::Denoiser => {
                let documents: Vec<ProductionExample> = rows.iter().map(|&index| production_train[index].clone()).collect();
                phase2_step(&model, &config, &documents, step, settings.pad_id, &device)?
            }
        };

        let (main_grads, table_grads, gradient_norm) =
            clip_and_split(&model, outcome.grads, &table_ids, optimizer_config.gradient_clip_norm);
        let loss_value = outcome.loss;
        if !loss_value.is_finite() || !gradient_norm.is_finite() {
            return Err(TrainError::NonFinite { step, loss: loss_value, gradient_norm });
        }
        model = main_optimizer.step(learning_rate, model, main_grads);
        if !table_grads.is_empty() {
            let table_rate = learning_rate * LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER;
            model = table_optimizer.step(table_rate, model, table_grads);
        }
        plain.sync().expect("device sync");
        let record = StepRecord {
            step,
            loss: loss_value,
            baseline_loss: (options.phase==Phase::Baseline).then_some(outcome.primary),
            joint_nll: (options.phase==Phase::Denoiser).then_some(outcome.primary),
            evidence_loss: outcome.evidence,
            gradient_norm,
            learning_rate,
            seconds: started.elapsed().as_secs_f64(),
            batch_tokens: outcome.tokens,
            batch_rows: outcome.rows,
            slots: outcome.slots,
            driver_memory: driver_memory(),
        };
        if options.verbose {
            println!(
                "step {:>5} loss {:.4} grad_norm {:.3} lr {:.2e} {:.3}s B={} T={} slots={}{}",
                step,
                record.loss,
                record.gradient_norm,
                record.learning_rate,
                record.seconds,
                record.batch_rows,
                record.batch_tokens,
                record.slots,
                record.driver_memory.map_or(String::new(), |m| format!(" resident {:.0} MiB", m.resident_bytes as f64 / 1048576.0)),
            );
        }
        write_line(MetricLine::Step(&record))?;
        steps.push(record);

        let last = step + 1 == options.steps;
        if last || (options.eval_interval > 0 && (step + 1) % options.eval_interval == 0) {
            let evaluation = run_evaluation(&model, step + 1)?;
            if options.verbose {
                println!("eval after step {}: {} ({:.1}s)", step + 1, evaluation.metrics.summary(), evaluation.seconds);
            }
            write_line(MetricLine::Eval(&evaluation))?;
            evaluations.push(evaluation);
        }
    }

    let state = BundleState {
        phase: options.phase.number(),
        optimizer_steps: options.steps,
    };
    let manifest = save_bundle(&options.output, &model, &config, &tokenizer_files, state)?;
    Ok(TrainReport {
        steps,
        evaluations,
        bundle: options.output.clone(),
        manifest,
        language_target: batcher.sampler().target(),
        train_documents: train_set.len(),
        heldout_documents: heldout.len(),
        config,
        model,
    })
}

#[cfg(test)]
mod gradient_norm_tests {
    use super::*;
    #[derive(Module,Debug)]
    struct Fixture { a:Param<Tensor<1>>,b:Param<Tensor<2>> }
    fn fixture(values:[f32;3])->(Fixture,GradientsParams) {
        let device=Device::ndarray();
        let model=Fixture {a:Param::from_tensor(Tensor::zeros([2],&device)),
            b:Param::from_tensor(Tensor::zeros([1,1],&device))};
        let mut grads=GradientsParams::new();
        grads.register(model.a.id,Tensor::<1>::from_floats([values[0],values[1]],&device));
        grads.register(model.b.id,Tensor::<2>::from_floats([[values[2]]],&device));
        (model,grads)
    }
    #[test]
    fn finite_overflow_norm_and_configured_clip_match_f64() {
        for values in [[3.0,4.0,-12.0],[3e20,-4e20,1e19],[f32::MAX/2.0,-f32::MAX/4.0,1.0]] {
            for clip in [1.0,0.25] {
            let (model,mut grads)=fixture(values);
            let reference=values.iter().map(|&v|f64::from(v).powi(2)).sum::<f64>().sqrt();
            let norm=global_gradient_norm(&model,&grads);
            assert!((norm/reference-1.0).abs()<3e-6,"{norm} != {reference}");
            let tables=HashSet::new();
            let mut split=ScaleAndSplit {grads:&mut grads,tables:GradientsParams::new(),table_ids:&tables,scale:Some(clip/norm)};
            model.visit(&mut split);
            let actual=grads.get::<1>(model.a.id).unwrap().into_data().try_to_vec_as::<f32>().unwrap();
            for (&actual,&value) in actual.iter().zip(&values) {
                assert!((f64::from(actual)-clip*f64::from(value)/reference).abs()<3e-6);
            }
        }
            }
    }
    #[test]
    fn actual_nonfinite_gradients_are_not_hidden() {
        for values in [[f32::NAN,0.0,0.0],[f32::INFINITY,0.0,0.0]] {
            let (model,grads)=fixture(values);
            assert!(!global_gradient_norm(&model,&grads).is_finite());
        }
        let (model,grads)=fixture([0.0;3]);
        assert_eq!(global_gradient_norm(&model,&grads),0.0);
    }
}

/// CPU only: synthetic → production conversion and the phase-2 microbatch plan of the synthetic loop.
#[cfg(test)]
mod exp004_synthetic_phase2_tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::train::synthetic::SYNTHETIC_SOURCE;

    fn fixture(pack: bool) -> (RelationExtractorConfig, Vec<Example>, Vec<ProductionExample>) {
        let (files, tokenizer) = TokenizerFiles::read(&fixture_tokenizer_config()).expect("fixture tokenizer");
        let text = TextConfig::new(files.model_file_name(), tokenizer.model_sha256_hex(), tokenizer.vocab_size());
        let mut config = RelationExtractorConfig::for_tokenizer(text, OntologyConfig::synthetic());
        config.train.max_document_tokens = 128;
        config.train.packed_row_tokens = 256;
        config.train.pack_documents = pack;
        config.validate().expect("valid synthetic configuration");
        let examples = generate_corpus("train", 11, 64, 128, &tokenizer, &config.ontology).expect("corpus");
        let converted = examples.iter().map(|example| example.production_example("train", &config.ontology)).collect();
        (config, examples, converted)
    }

    #[test]
    fn exp004_synthetic_conversion_rates_every_ordered_pair_cpu() {
        let (config, examples, converted) = fixture(true);
        let no_relation = config.no_relation_label();
        for (example, production) in examples.iter().zip(&converted) {
            let record = &production.record;
            assert_eq!(record.source, SYNTHETIC_SOURCE, "synthetic data never takes another corpus's semantics");
            assert_eq!((record.id.as_str(), record.split.as_str()), (example.document.id.as_str(), "train"));
            assert_eq!(record.text, example.document.text);
            assert_eq!(production.entities, example.entities, "mention token spans are unchanged");
            assert_eq!(production.tokenized.ids(), example.tokenized.ids());
            for (index, entity) in record.entities.iter().enumerate() {
                assert_eq!(entity.id, index);
                for mention in &entity.mentions {
                    assert_eq!(record.text.get(mention.start..mention.end), Some(mention.text.as_str()));
                }
            }

            let n = example.entities.len();
            let pairs: BTreeSet<_> = production.candidate_pairs.iter().copied().collect();
            assert_eq!(pairs.len(), production.candidate_pairs.len(), "each ordered pair once");
            assert_eq!(pairs.len(), n * (n - 1));
            assert!(pairs.iter().all(|&(s, o)| s != o && s < n && o < n));
            assert_eq!(production.gold.len(), pairs.len(), "every ordered pair is rated exactly once");

            let positives: HashSet<_> = example.relations.iter().map(|r| (r.subject, r.object, r.label, r.evidence)).collect();
            for gold in &production.gold {
                assert_eq!((gold.row, gold.document), (0, 0));
                assert!(pairs.contains(&(gold.subject, gold.object)));
                match gold.evidence {
                    Some(evidence) => assert!(positives.contains(&(gold.subject, gold.object, gold.label, evidence))),
                    None => {
                        assert_eq!(gold.label, no_relation, "unannotated pairs are explicit NO_RELATION targets");
                        assert!(!example.relations.iter().any(|r| (r.subject, r.object) == (gold.subject, gold.object)));
                    }
                }
            }
            assert_eq!(production.gold.iter().filter(|g| g.label != no_relation).count(), example.relations.len());

            // Released relations rate every ordered pair explicitly, in `candidate_pairs` order and in agreement with
            // `gold`: annotated pairs with their ontology label and trigger evidence sliced from the source, every
            // other pair as `NO_RELATION` without evidence. No pair is left for the "unlisted means negative" rule.
            assert_eq!(record.relations.len(), production.candidate_pairs.len());
            let mut annotated = 0;
            for ((relation, &(subject, object)), gold) in
                record.relations.iter().zip(&production.candidate_pairs).zip(&production.gold)
            {
                assert_eq!((relation.subject, relation.object), (subject, object));
                assert_eq!(config.ontology.labels.iter().position(|label| *label == relation.label), Some(gold.label));
                match example.document.relations.iter().find(|r| (r.subject, r.object) == (subject, object)) {
                    Some(synthetic) => {
                        annotated += 1;
                        assert_eq!(relation.label, synthetic.label);
                        assert_eq!(relation.evidence.len(), 1);
                        let evidence = &relation.evidence[0];
                        assert_eq!((evidence.start, evidence.end), (synthetic.evidence.start(), synthetic.evidence.end()));
                        assert_eq!(record.text.get(evidence.start..evidence.end), Some(evidence.text.as_str()));
                    }
                    None => {
                        assert_eq!(relation.label, config.ontology.no_relation, "known negatives are serialized");
                        assert!(relation.evidence.is_empty() && relation.evidence_granularity.is_none());
                        // Derived 1:1 from the generator's gold inventory, never invented.
                        assert_eq!((gold.subject, gold.object, gold.label), (subject, object, no_relation));
                        assert!(gold.evidence.is_none());
                    }
                }
            }
            assert_eq!(annotated, example.document.relations.len());
        }
    }

    #[test]
    fn exp004_synthetic_phase2_plan_places_each_document_once_cpu() {
        for pack in [true, false] {
            let (config, _, converted) = fixture(pack);
            for (step, documents) in converted.chunks(4).enumerate() {
                let microbatches = phase2_microbatches(&config, documents, step).expect("plan");
                let mut placed: Vec<usize> = microbatches
                    .iter()
                    .flat_map(|(first, _, plan)| plan.placement.iter().flatten().map(move |&index| first + index))
                    .collect();
                placed.sort_unstable();
                assert_eq!(placed, (0..documents.len()).collect::<Vec<_>>(), "step {step}: every document exactly once");
                if pack {
                    assert_eq!(microbatches.len(), 1, "step {step}: a packed step is one microbatch");
                } else {
                    assert_eq!(microbatches.len(), documents.len(), "step {step}: one microbatch per document");
                }
                for (first, count, plan) in &microbatches {
                    let group = &documents[*first..first + count];
                    for row in &plan.placement {
                        assert!(row.iter().all(|&index| index < group.len()));
                        let used: usize = row.iter().map(|&index| group[index].tokenized.len()).sum();
                        assert!(used <= plan.tokens, "step {step}: row of {used} tokens in a {}-token axis", plan.tokens);
                        assert!(used <= config.train.packed_row_tokens);
                        if !pack {
                            assert!(row.len() <= 1, "step {step}: --no-packing places one document per row");
                        }
                    }
                }
            }
        }
    }
}

//! Resumable production whole-triplet diffusion training. One optimizer update per logical batch.
use std::fs::{File,OpenOptions};
use std::io::{BufWriter,Write};
use std::path::{Path,PathBuf};
use std::sync::atomic::{AtomicBool,AtomicU64,Ordering};
use std::sync::Arc;
use parking_lot::Mutex;
use dre_core::profile::{self,PhaseContext,PhaseRecord,PhaseSink};
use std::time::{Instant,SystemTime,UNIX_EPOCH};
use burn::module::{Module,ModuleVisitor,Param};
use burn::optim::GradientsParams;
use burn::prelude::*;
use dre_core::{BatchLayout,DocumentLayout,Precision,gpu_device};
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use dre_relations::failure::FailureKind;
use crate::{OntologyConfig,RelationExtractor,RelationExtractorConfig,TextConfig};
use crate::eval::production_validation::SELECTION_SCORE_IDENTITY;
use super::checkpoint_bundle::{MANIFEST_FILE,TOKENIZER_CONFIG_FILE,TokenizerFiles,WEIGHTS_FILE,load_bundle};
use super::production_checkpoint::{OPTIMIZER_FILE,ResumeState,cleanup_incomplete_bundles,save_production_bundle};
use super::production_data::{Loader,LoaderConfig,LoaderState,ProductionExample,fixed_validation};
use super::production_gradient::{clip_neural_gradients,retain_gradients};
use super::production_circuit_optimizer::{merge_validated_flows,prepare_circuit_update,CircuitMomentum};
use super::production_memory::{MINIMUM_RESERVE_BYTES,MemoryGuard,memory_snapshot};
use super::production_packing::{PACKING_POLICY,MicrobatchLimits,PlannedMicrobatch,plan_query_microbatches};
pub use source_training::checked_training_negatives::CheckedTrainingNegativeInput;
use source_training::checked_training_negatives::CheckedTrainingNegatives;
use crate::config::{GATE_LEARNING_RATE,OptimizerConfig,TrainingPhase};
use burn::module::{ParamGroup,ParamId};
use burn::optim::{AdamW,AdamWConfig,ModuleOptimizer,Optimizer};
use std::sync::LazyLock;

static STOP:AtomicBool=AtomicBool::new(false);
pub(crate) const CIRCUIT_EXECUTION_IDENTITY: &str = crate::config::CIRCUIT_POLICY;
pub(crate) const CONTENT_SUPERVISION_POLICY: &str = "h152_exact_gold_alias_union_v1";
unsafe extern "C" {fn signal(number:i32,handler:extern "C" fn(i32))->usize;}
extern "C" fn stop(_:i32){STOP.store(true,Ordering::Relaxed);}
struct InitializeParameters;
impl ModuleVisitor for InitializeParameters {
    fn visit_float<const D:usize>(&mut self,parameter:&Param<Tensor<D>>){let _=parameter.val();}
}

#[derive(Debug,Clone,Serialize,Deserialize)]
#[serde(default,deny_unknown_fields)]
pub struct ProductionOptions {
    pub prepared_root:PathBuf,pub checked_root:PathBuf,pub tokenizer:PathBuf,pub output:PathBuf,
    #[serde(skip_serializing_if="Option::is_none")]
    pub checked_training_negatives:Option<CheckedTrainingNegativeInput>,
    pub trusted_inventory:Option<PathBuf>,
    pub trusted_inventory_sha256:Option<String>,
    pub steps:usize,pub train_indefinitely:bool,pub training_tokens:u64,
    pub batch_documents:usize,pub batch_tokens:usize,pub accumulation:usize,pub workers:usize,
    pub row_tokens:usize,pub row_slots:usize,pub max_padded_tokens:usize,pub max_padded_slots:usize,
    pub slot_chunk:usize,
    /// Mandatory operational document ceiling, separate from physical padded-batch budgets.
    pub max_slots:Option<usize>,
    /// Mandatory operational safety call cap; never a schedule or learned stop.
    pub max_calls:Option<usize>,
    /// Own-trajectory exposure schedule: each occurrence takes its own trajectory with probability
    /// `exposure_own_probability` (the registered mix, 0.5), except during the forward-branch-only
    /// warm-up, the `exposure_warmup_updates` updates from `exposure_warmup_start_step` on, where the
    /// probability is 0. Recorded with the options, so a resume cannot change it silently.
    pub exposure_own_probability:f64,pub exposure_warmup_start_step:usize,pub exposure_warmup_updates:usize,
    pub validation_per_shard:usize,pub checked_diagnostics:bool,pub eval_interval:usize,
    pub checkpoint_minutes:f64,pub checkpoint_steps:Option<usize>,pub seed:u64,pub precision:Precision,
    pub learning_rate:f64,pub warmup_steps:usize,pub memory_headroom_bytes:u64,
    pub freeze_encoder:bool,
    /// Training phase (plan §A3.4). A resume with another phase switches it and starts a fresh
    /// schedule at the resumed step.
    pub phase:TrainingPhase,
    pub profile_phase_sync:bool,
    pub trial:bool,pub throughput_only:bool,pub retry_nonfinite_gradient_once:bool,
}
impl Default for ProductionOptions {
    fn default()->Self {
        Self {prepared_root:PathBuf::from("data/relations/prepared"),checked_root:PathBuf::from("data/relations/checked"),
            tokenizer:PathBuf::from("models/tokenizer/tokenizer.json"),output:PathBuf::from("runs/triplet"),
            checked_training_negatives:None,
            trusted_inventory:None,trusted_inventory_sha256:None,max_slots:None,max_calls:None,
            exposure_own_probability:REGISTERED_OWN_PROBABILITY,exposure_warmup_start_step:0,exposure_warmup_updates:0,
            steps:10000,train_indefinitely:false,training_tokens:100_000_000,batch_documents:16,batch_tokens:0,accumulation:1,
            workers:4,row_tokens:512,row_slots:256,max_padded_tokens:2048,max_padded_slots:1024,
            slot_chunk:64,validation_per_shard:2,checked_diagnostics:false,
            eval_interval:24,checkpoint_minutes:30.0,checkpoint_steps:None,seed:20261029,precision:Precision::Fp32,
            learning_rate:2e-4,warmup_steps:500,memory_headroom_bytes:MINIMUM_RESERVE_BYTES,
            freeze_encoder:true,phase:TrainingPhase::CircuitFirst,profile_phase_sync:false,
            trial:false,throughput_only:false,retry_nonfinite_gradient_once:false}
    }
}
impl ProductionOptions {
    pub fn loader_config(&self)->LoaderConfig {
        LoaderConfig {prepared_root:self.prepared_root.clone(),checked_root:self.checked_root.clone(),
            tokenizer_config:self.tokenizer.clone(),max_tokens:dre_encoder::EncoderConfig::new().max_tokens,
            documents_per_batch:self.batch_documents,tokens_per_batch:self.batch_tokens,workers:self.workers,seed:self.seed,
            training_tokens:self.training_tokens,
            train_indefinitely:self.train_indefinitely,allocation_recovery:Some(self.output.join(super::production_recovery::JOURNAL_FILE)),
            trusted_inventory:self.trusted_inventory.clone(),trusted_inventory_sha256:self.trusted_inventory_sha256.clone()}
    }
    pub fn slot_limit(&self)->Result<usize,String> {
        self.max_slots.ok_or_else(||"max_slots must be set explicitly from the run's operational memory budget".into())
    }
    pub fn call_limit(&self)->Result<usize,String> {
        self.max_calls.filter(|&limit|limit>0).ok_or_else(||"max_calls must be supplied explicitly as a positive operational safety cap".into())
    }
    /// The own-trajectory probability of update `step`: 0 inside the warm-up, else the mix.
    pub fn own_trajectory_probability(&self,step:usize)->f64 {
        let warmup=self.exposure_warmup_start_step..self.exposure_warmup_start_step.saturating_add(self.exposure_warmup_updates);
        if warmup.contains(&step) {0.0} else {self.exposure_own_probability}
    }
    pub fn extraction_limits(&self)->Result<crate::extract::ExtractionLimits,String> {
        Ok(crate::extract::ExtractionLimits {max_slots:self.slot_limit()?,max_calls:self.call_limit()?,deadline:None})
    }
    pub fn packing_limits(&self,config:&RelationExtractorConfig)->MicrobatchLimits {
        MicrobatchLimits {row_tokens:self.row_tokens,row_slots:self.row_slots,max_padded_tokens:self.max_padded_tokens,
            max_padded_slots:self.max_padded_slots,length_bucket:32,max_document_tokens:config.train.max_document_tokens}
    }
    pub(crate) fn validate(&self)->Result<(),String> {
        if self.steps==0||self.batch_documents==0||self.accumulation==0||self.workers==0||self.validation_per_shard==0
            ||self.eval_interval==0||self.slot_chunk==0||self.row_tokens==0||self.row_slots==0||self.max_padded_tokens==0
            ||self.max_padded_slots==0||self.checkpoint_steps==Some(0)
            ||!self.learning_rate.is_finite()||self.learning_rate<=0.0||!self.checkpoint_minutes.is_finite()
            ||self.checkpoint_minutes<=0.0||self.memory_headroom_bytes<MINIMUM_RESERVE_BYTES
            ||self.throughput_only&&!self.trial {
            return Err("invalid triplet production schedule, capacity, or memory policy".into());
        }
        self.slot_limit()?;
        self.call_limit()?;
        if !(0.0..=1.0).contains(&self.exposure_own_probability) {return Err("exposure_own_probability must be in [0,1]".into());}
        match (&self.trusted_inventory,&self.trusted_inventory_sha256) {
            (Some(path),Some(expected)) if super::checkpoint_bundle::checksum(path).map_err(|error|error.to_string())?==*expected => {},
            (None,None) => {},
            _ => return Err("trusted inventory path and pinned sha256 must be supplied together and match its bytes".into()),
        }
        if let Some(input)=&self.checked_training_negatives {input.validate()?;}
        Ok(())
    }
}
pub fn prepare_production_data(options:&ProductionOptions)->Result<Value,String> {
    let started=Instant::now();let labels=Loader::discover(&options.loader_config())?;
    Ok(json!({"kind":"data_inventory","labels":labels.len(),"seconds":started.elapsed().as_secs_f64(),"prepared_root":options.prepared_root}))
}
fn host<const D:usize>(tensor:Tensor<D>)->Vec<f32>{
    profile::host_readback("production.float",||tensor.into_data().try_to_vec_as::<f32>().expect("float tensor"))
}
fn head_diagnostics(model:&RelationExtractor)->([Option<Vec<f32>>;2],Vec<f32>) {
    let biases=[&model.denoiser.graph.gate.bias,&model.denoiser.graph_final.gate.bias]
        .map(|bias|bias.as_ref().map(|b|burn::tensor::activation::sigmoid(b.val().inner())));
    let lengths=biases.each_ref().map(|bias|bias.as_ref().map(|b|b.dims()[0]));
    let values=biases.into_iter().flatten().chain(
        model.mention_head.endpoint_prior_strengths().into_iter().map(|value|value.inner())
    ).collect();
    let mut values=host(Tensor::cat(values,0)).into_iter();
    let biases=lengths.map(|length|length.map(|length|values.by_ref().take(length).collect()));
    (biases,values.collect())
}
pub(crate) fn seed(base:u64,step:usize,micro:usize)->u64 {
    let mut x=base^(step as u64).wrapping_mul(0x9e3779b97f4a7c15)^(micro as u64).wrapping_mul(0xbf58476d1ce4e5b9);
    x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);x^(x>>31)
}

/// Per-optimizer-instance rates for parameter groups outside the network's schedule
/// (soft-mask scalars and κ, gate head), updated before every optimizer step without
/// process-global mutable state.
#[derive(Clone, Default)]
pub(crate) struct GroupRates(Arc<[AtomicU64;2]>);
impl GroupRates {
    fn new()->Self {Self(Arc::new([AtomicU64::new(0),AtomicU64::new(0)]))}
    fn set(&self,optimizer:&OptimizerConfig,step:usize,total_steps:usize)->[f64;2] {
        let rates=[optimizer.constant_rate_at(optimizer.soft_mask_learning_rate,step,total_steps),
            optimizer.constant_rate_at(GATE_LEARNING_RATE,step,total_steps)];
        for (slot,rate) in self.0.iter().zip(rates) {slot.store(rate.to_bits(),Ordering::Relaxed);}
        rates
    }
}
/// The registered own/forward mix of own-trajectory exposure (H070; production_triplet's draw).
pub(crate) const REGISTERED_OWN_PROBABILITY:f64=0.5;
const SOFT_MASK_GROUP:usize=0;const GATE_GROUP:usize=1;
/// AdamW at its group's warm-up-then-constant rate instead of the network's schedule.
#[derive(Clone)]
struct GroupAdamW(AdamW,Arc<[AtomicU64;2]>,usize);
impl Optimizer for GroupAdamW {
    type State<const D:usize>=<AdamW as Optimizer>::State<D>;
    fn step<const D:usize>(&self,_scheduled:f64,tensor:Tensor<D>,grad:Tensor<D>,state:Option<Self::State<D>>)->(Tensor<D>,Option<Self::State<D>>) {
        self.0.step(f64::from_bits(self.1[self.2].load(Ordering::Relaxed)),tensor,grad,state)
    }
    fn to_device<const D:usize>(state:Self::State<D>,device:&Device)->Self::State<D> {AdamW::to_device(state,device)}
}
#[derive(Clone)]
struct LngramTableAdamW(AdamW);
impl Optimizer for LngramTableAdamW {
    type State<const D:usize>=<AdamW as Optimizer>::State<D>;
    fn step<const D:usize>(&self,lr:f64,tensor:Tensor<D>,grad:Tensor<D>,state:Option<Self::State<D>>)->(Tensor<D>,Option<Self::State<D>>) {
        self.0.step(lr*crate::config::LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER,tensor,grad,state)
    }
    fn to_device<const D:usize>(state:Self::State<D>,device:&Device)->Self::State<D> {AdamW::to_device(state,device)}
}
/// The soft-mask path: S1's six Eq.(3) scalars and κ (S1 App. B.1: 1e-2, constant after warm-up).
static SOFT_MASK:LazyLock<ParamGroup>=LazyLock::new(||ParamGroup::from_regex(
    r"^denoiser\.(soft_mask_relation\.[0-2]|soft_mask_endpoint\.[0-2]|soft_evidence)$").expect("soft-mask parameter paths"));
/// The shared gate head and the per-edge gate residual (S2 Table 5 "Router LR 10⁻³").
static GATES:LazyLock<ParamGroup>=LazyLock::new(||ParamGroup::from_regex(
    r"^denoiser\.(gate_head\.|chain_circuit\.transition_gate_delta\.(weight|bias)$)").expect("gate parameter paths"));
/// H162 coupled revision uses the learned-head rate, zero weight decay and no inverse-time clip.
static REVISION:LazyLock<ParamGroup>=LazyLock::new(||ParamGroup::from_regex(r"^denoiser\.revision_(in|hidden|out)\.").expect("revision parameter paths"));
static AUXILIARY_NO_DECAY: LazyLock<ParamGroup> = LazyLock::new(|| {
    ParamGroup::from_regex(r"^(denoiser\.count_|same_entity_linker\.)")
        .expect("count and same-entity parameter paths")
});
static NO_DECAY: LazyLock<ParamGroup> = LazyLock::new(|| {
    ParamGroup::from_regex(r"(\.(gamma|bias)$|_(bias|scale|scales|offsets|gate|sink|prior_strength)$|\.cache\.(gate|sink)$|\.embedding\.table\.weight$|^denoiser\.span_pair_[^.]+$)")
        .expect("normalization, bias, scale, cache, embedding and span prior parameter paths")
        .exclude((*SOFT_MASK).clone()).exclude((*GATES).clone())
        .exclude((*REVISION).clone()).exclude((*AUXILIARY_NO_DECAY).clone())
});
/// Parameter groups (plan §A3.3), installed before moments load so a native resume keeps every
/// clock: the network's AdamW (schedule, weight decay, global clip), the soft-mask scalars, the
/// gate head and H162 revision MLP at their own rates without weight decay outside the clip,
/// the count head, same-entity linker, normalization scales, biases and token embedding table
/// at the network rate without decay, and the encoder's Lngram tables.
/// The chain's initial law and shared transition weights take Eq.(9).
pub(crate) fn production_optimizer_with_rates(config:&OptimizerConfig)->(ModuleOptimizer,GroupRates) {
    let rates=GroupRates::new();
    let adam=AdamWConfig::new().with_beta_1(config.beta_1 as f32).with_beta_2(config.beta_2 as f32)
        .with_epsilon(config.epsilon as f32).with_weight_decay(config.weight_decay as f32);
    let optimizer=adam.init()
        .with_group((*NO_DECAY).clone(),adam.clone().with_weight_decay(0.0).build(),None)
        .with_group((*SOFT_MASK).clone(),GroupAdamW(adam.clone().with_weight_decay(0.0).build(),Arc::clone(&rates.0),SOFT_MASK_GROUP),None)
        .with_group((*GATES).clone(),GroupAdamW(adam.clone().with_weight_decay(0.0).build(),Arc::clone(&rates.0),GATE_GROUP),None)
        .with_group((*REVISION).clone(),GroupAdamW(adam.clone().with_weight_decay(0.0).build(),Arc::clone(&rates.0),GATE_GROUP),None)
        .with_group((*AUXILIARY_NO_DECAY).clone(),adam.clone().with_weight_decay(0.0).build(),None);
    if !config.lngram_tables_reference_rule {return (optimizer,rates);}
    static TABLES:LazyLock<ParamGroup>=LazyLock::new(||ParamGroup::from_regex(
        r"^encoder\.backbone\.stages\.[0-9]+\.operator\.Lngram\.tables\.[0-9]+\.weight$").expect("Lngram parameter paths"));
    (optimizer.with_group((*TABLES).clone(),LngramTableAdamW(adam.with_weight_decay(crate::config::LNGRAM_TABLE_WEIGHT_DECAY as f32).build()),None),rates)
}
pub(crate) fn production_optimizer(config:&OptimizerConfig)->ModuleOptimizer {
    production_optimizer_with_rates(config).0
}
fn parameter_group_description(config:&OptimizerConfig)->Value {
    json!({"network":"AdamW, schedule, weight decay, global clip",
        "soft_mask":"AdamW 1e-2 after warm-up, outside the clip",
        "gate_head":"AdamW 1e-3 after warm-up, outside the clip",
        "revision":"AdamW 1e-3 after warm-up, zero weight decay, outside the clip",
        "auxiliary_no_decay":"count and same-entity AdamW, scheduled rate, zero weight decay, outside the clip",
        "no_decay":"normalization, biases, scales, cache gate and sink, token embeddings, and span prior scalars, scheduled rate and global clip",
        "lngram_tables_reference_rule":config.lngram_tables_reference_rule,"intrinsic":"Eq.(9)"})
}
/// Parameters outside the global `w(t)` clip: the soft-mask scalars, κ, gate head, H162 revision MLP,
/// count head, and same-entity linker (WP-2.5: prevents dense low-t inverse-time spikes from crushing
/// auxiliary gradients into Adam epsilon).
// Simplification T14 (optimizer adaptation): soft-mask scalars, soft evidence κ, router, H162 revision, count, and linker parameters sit outside the neural global clip; the observed ~0.037 clip scale drove auxiliary Adam gradients into ε's regime.
fn unclipped_parameters(model:&RelationExtractor)->Vec<ParamId> {
    struct CollectIds(Vec<ParamId>);
    impl burn::module::ModuleVisitor for CollectIds {
        fn visit_float<const D:usize>(&mut self,parameter:&burn::module::Param<Tensor<D>>) { self.0.push(parameter.id); }
    }
    let gates=&model.denoiser.gate_head;
    let gate_delta=&model.denoiser.chain_circuit.transition_gate_delta;
    let mut ids=model.denoiser.soft_mask_ids();
    for layer in [&gates.transition,&gates.initial,gate_delta,&model.denoiser.revision_in,&model.denoiser.revision_hidden,&model.denoiser.revision_out,
        &model.denoiser.count_doc_pool,&model.denoiser.count_slot_pool,&model.denoiser.count_document,&model.denoiser.count_slot,
        &model.denoiser.count_first,&model.denoiser.count_second,&model.denoiser.count_output,&model.denoiser.count_value_in,&model.denoiser.count_value_out] {
        ids.push(layer.weight.id);ids.extend(layer.bias.as_ref().map(|bias|bias.id));
    }
    ids.push(model.denoiser.count_gates.id);
    let mut linker=CollectIds(Vec::new());
    model.same_entity_linker.visit(&mut linker);
    ids.extend(linker.0);
    ids
}
/// Normalize the accumulated auxiliary sums over the logical update's eligible documents.
fn normalize_revision_gradients(model: &RelationExtractor, grads: &mut GradientsParams, documents: f64) {
    if documents <= 1.0 {
        return;
    }
    let head = &model.denoiser;
    for layer in [&head.revision_in, &head.revision_hidden, &head.revision_out] {
        let weight = layer.weight.id;
        if let Some(grad) = grads.remove::<2>(weight) {
            grads.register(weight, grad.div_scalar(documents));
        }
        if let Some(bias) = &layer.bias && let Some(grad) = grads.remove::<1>(bias.id) {
            grads.register(bias.id, grad.div_scalar(documents));
        }
    }
}

fn revision_projection_gradient_norms(model: &RelationExtractor, grads: &GradientsParams) -> [f64; 2] {
    let output = &model.denoiser.revision_out;
    let weight = grads.get::<2>(output.weight.id);
    let bias = output.bias.as_ref().and_then(|param| grads.get::<1>(param.id));
    if weight.is_none() && bias.is_none() {
        return [0.0; 2];
    }
    // Linear stores output channels on the last weight axis.
    let width = dre_relations::triplet_head::REVISION_ACTIONS.len();
    let sums = [0..width, width..2 * width].map(|channels| {
        let columns = weight.as_ref().map(|weight| weight.clone()
            .slice([0..weight.dims()[0], channels.clone()]).square().sum());
        let bias = bias.as_ref().map(|bias| bias.clone().slice([channels]).square().sum());
        match (columns, bias) {
            (Some(weight), Some(bias)) => weight + bias,
            (Some(sum), None) | (None, Some(sum)) => sum,
            (None, None) => unreachable!("projection has at least one gradient"),
        }
    });
    let values = host(Tensor::cat(Vec::from(sums), 0));
    [f64::from(values[0]).sqrt(), f64::from(values[1]).sqrt()]
}

/// The circuit-first phase (plan §A3.4) trains the leaf projections by AdamW (ω takes Eq.(9));
/// the network and the gate head are frozen with gates at zero (S2's LLaDA rows train no router).
fn circuit_first_parameters(model:&RelationExtractor)->Vec<ParamId> {
    let circuit=&model.denoiser.chain_circuit;
    std::iter::once(&circuit.relation_projection).chain(&circuit.endpoint_projection)
        .chain(std::iter::once(&circuit.endpoint_position_hidden)).chain(&circuit.endpoint_position_out)
        .chain([&model.denoiser.count_doc_pool,&model.denoiser.count_slot_pool,&model.denoiser.count_document,&model.denoiser.count_slot,
            &model.denoiser.count_first,&model.denoiser.count_second,&model.denoiser.count_output,&model.denoiser.count_value_in,&model.denoiser.count_value_out])
        .flat_map(|layer|std::iter::once(layer.weight.id).chain(layer.bias.as_ref().map(|bias|bias.id)))
        .chain(std::iter::once(model.denoiser.count_gates.id)).collect()
}
/// Circuit-first saves zero shared and per-edge gates (plan §A3.4, S2 Table 5).
/// Joint uses the loaded gates and trains them at the router rate.
fn phase_gates(mut model:RelationExtractor,phase:TrainingPhase)->RelationExtractor {
    if phase==TrainingPhase::Joint {return model;}
    let zero=|layer:&mut burn::nn::Linear|{
        layer.weight=layer.weight.clone().map(|value|value.zeros_like());
        if let Some(bias)=layer.bias.take() {layer.bias=Some(bias.map(|value|value.zeros_like()));}
    };
    let gates=&mut model.denoiser.gate_head;
    zero(&mut gates.transition);zero(&mut gates.initial);
    zero(&mut model.denoiser.chain_circuit.transition_gate_delta);
    model
}
fn physical_input_data(examples:&[ProductionExample],physical:&PlannedMicrobatch,pad:u32,pad_document_axis:bool,device:&Device)->(Vec<i32>,BatchLayout,usize) {
    let host=DocumentLayout::packed(physical.placement.iter().map(|row|row.iter()
        .map(|&index|examples[index].tokenized.len()).collect()).collect(),physical.tokens);
    let capacity=host.document_capacity().next_power_of_two();
    let host=if pad_document_axis {host.with_document_padding(capacity)}else{host};
    let mut ids=vec![pad as i32;physical.placement.len()*physical.tokens];let mut used=0;
    for (row,indices) in physical.placement.iter().enumerate(){let mut offset=0;
        for &index in indices {for &id in examples[index].tokenized.ids(){ids[row*physical.tokens+offset]=id as i32;offset+=1;used+=1;}}
    }
    (ids,BatchLayout::new(host,device),used)
}
fn log(file:&mut File,mut value:Value)->Result<(),String> {
    value["unix_time"]=json!(SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e|e.to_string())?.as_secs_f64());
    writeln!(file,"{value}").and_then(|_|file.flush()).map_err(|e|e.to_string())
}

struct PhaseLog {file:BufWriter<File>,error:Option<String>}
type SharedPhaseLog=Arc<Mutex<PhaseLog>>;

fn open_phase_log(path:&Path)->Result<(PhaseSink,SharedPhaseLog),String>{
    if let Some(parent)=path.parent(){std::fs::create_dir_all(parent).map_err(|error|error.to_string())?;}
    let file=OpenOptions::new().create(true).append(true).open(path).map_err(|error|error.to_string())?;
    let state=Arc::new(Mutex::new(PhaseLog{file:BufWriter::new(file),error:None}));let output=Arc::clone(&state);
    let sink:PhaseSink=Arc::new(move |record:&PhaseRecord<'_>|{
        let mut state=output.lock();
        if state.error.is_some(){return;}
        let result=(||->Result<(),String>{
            if matches!(record.phase,"denoising_metrics"|"role_argument_metrics") {
                let values=record.values.expect("denoising metric event values");
                let metrics=if record.phase=="denoising_metrics" {denoising_values_report(values)} else {
                    let [nll,roles,negative_only_without_slots]=values else {
                        return Err("role argument metrics require NLL, role count and empty negative-only document count".into());
                    };
                    json!({"pointer_role_nll":nll,"pointer_role_targets":roles,
                        "negative_only_documents_without_slots":negative_only_without_slots})
                };
                let value=json!({"kind":record.kind,"phase":record.phase,"id":record.id,"session_id":record.session_id,
                    "process_id":record.process_id,"step":record.context.step,"microbatch":record.context.microbatch,
                    "denoising_pass":record.context.denoising_pass,"unix_time":record.unix_time,"synchronized":record.synchronized,
                    "total_readback_calls":record.total_readback_calls,"total_readback_seconds":record.total_readback_seconds,
                    "metrics":metrics});
                serde_json::to_writer(&mut state.file,&value).map_err(|error|error.to_string())?;
            } else {
                serde_json::to_writer(&mut state.file,record).map_err(|error|error.to_string())?;
            }
            state.file.write_all(b"\n").and_then(|_|state.file.flush()).map_err(|error|error.to_string())
        })();
        if let Err(error)=result {
            eprintln!("production phase telemetry failed: {error}");
            state.error=Some(error);
        }
    });
    Ok((sink,state))
}
fn check_phase_log(state:&SharedPhaseLog)->Result<(),String>{
    if let Some(error)=&state.lock().error{return Err(format!("production phase telemetry failed: {error}"));}
    Ok(())
}
fn write_phase_value(state:&SharedPhaseLog,value:impl Serialize)->Result<(),String>{
    #[derive(Serialize)]
    struct Entry<T>{unix_time:f64,#[serde(flatten)]value:T}
    check_phase_log(state)?;
    let value=Entry{unix_time:SystemTime::now().duration_since(UNIX_EPOCH).map_err(|error|error.to_string())?.as_secs_f64(),value};
    let mut state=state.lock();
    serde_json::to_writer(&mut state.file,&value).map_err(|error|error.to_string())?;
    state.file.write_all(b"\n").and_then(|_|state.file.flush()).map_err(|error|error.to_string())
}
// None exits to the final durable save before any validation work.
fn post_update_validation(stopping:bool,throughput_only:bool,last:bool,step:usize,interval:usize)->Option<bool>{
    if stopping {None}else{Some(!throughput_only&&(last||step%interval==0))}
}

/// Circuit-first, then joint (plan §A3.4): the new phase starts its own warm-up and schedule and its
/// own Eq.(9) accumulation. The previous phase's pending flows (gathered toward its own threshold),
/// momentum buffers and step count T are dropped, so the first step of the new phase folds only its
/// own flows and its bias correction starts at T = 0. Returns the record for the start metrics.
pub(crate) fn enter_phase(train:&mut crate::config::TrainConfig,momentum:&mut CircuitMomentum,phase:TrainingPhase,next_step:usize)
    ->Option<Value> {
    if train.phase==phase{return None;}
    let record=json!({"previous":train.phase,"current":phase,"schedule_start":next_step,
        "circuit_momentum":"pending flows, momentum buffers and T of the previous phase dropped","dropped_circuit_steps":momentum.steps()});
    train.phase=phase;train.optimizer.schedule_start=next_step;*momentum=momentum.cleared();
    Some(record)
}

fn schedule_end(optimizer:&OptimizerConfig,stored_end:usize,options:&ProductionOptions)->usize {
    let remaining=stored_end.saturating_sub(optimizer.schedule_start);
    if options.train_indefinitely && remaining<=optimizer.warmup_steps {
        optimizer.schedule_start.saturating_add(options.steps.max(optimizer.warmup_steps.saturating_add(1)))
    }else{stored_end}
}

fn apply_denoiser_precision(config:&mut RelationExtractorConfig,model:&mut RelationExtractor,precision:Precision,device:&Device){
    if config.denoiser.precision==precision {return;}
    config.denoiser.precision=precision;
    // Load the existing parameter IDs and values into modules initialized with the requested precision.
    let record=model.denoiser.clone().into_record();
    model.denoiser=config.denoiser.init_with_relay_width(config.encoder.embedding.d_model,device).load_record(record);
}

/// Environment variable naming a step whose first drawn batch fails on every attempt, so a dry
/// run can see the retry, the skip and training going on; unset in a run.
pub const FAIL_FIRST_BATCH_AT_STEP:&str="DRE_FAIL_FIRST_BATCH_AT_STEP";

/// Batches skipped at one step, of any kinds, after which the next failing batch at that step stops
/// the trainer: the step is frozen whatever the reasons (run review 3, item 4).
pub const SKIPS_PER_STEP:usize=3;

/// Records a batch that failed on every attempt as skipped: training goes on at the same step with
/// the next batch. A skip is for one batch. When another batch at the same step (no update between)
/// was skipped with the same failure kind, and that kind is not about one document of the batch
/// (`FailureKind::names_one_document`; the dry-run hook's injected kind neither), the cause is the
/// model's state: every later batch would fail and be skipped while the step stays put. The same
/// holds once `SKIPS_PER_STEP` batches were skipped at the step, whatever their kinds. Then nothing
/// is recorded and the trainer stops with the reason (exit 79), leaving `latest` as it was.
fn skip_batch(skipped:&mut Vec<Value>,step:usize,hash:&str,reason:&str,documents:usize)->Result<(),String>{
    let kind=FailureKind::of(reason);
    let at_step=skipped.iter().rev().take_while(|skip|skip["step"].as_u64()==Some(step as u64)).collect::<Vec<_>>();
    if at_step.len()>=SKIPS_PER_STEP {
        return Err(format!("{} step {step} did not move through {} skipped batches (kinds {}), and batch {hash} fails too: {reason}",
            super::production_recovery::STATE_FAILURE_PREFIX,at_step.len(),
            at_step.iter().rev().map(|skip|skip["kind"].as_str().unwrap_or("unrecorded")).collect::<Vec<_>>().join(", ")));
    }
    if kind!=FailureKind::Injected&&!kind.names_one_document(){
        let alike=at_step.iter().find(|skip|skip["batch"].as_str()!=Some(hash)&&skip["kind"]==json!(kind));
        if let Some(earlier)=alike {
            return Err(format!("{} batch {hash} fails at step {step} with the kind {} as the skipped batch {} did: {reason}",
                super::production_recovery::STATE_FAILURE_PREFIX,json!(kind),earlier["batch"].as_str().unwrap_or("?")));
        }
    }
    skipped.push(json!({"step":step,"batch":hash,"kind":kind,"reason":reason,"documents":documents}));
    Ok(())
}
#[cfg(test)]
#[test]
fn batches_failing_alike_stop_unless_the_kind_names_one_document_cpu(){
    let other="non-finite chain Eq.(9) update";
    let mut skipped=Vec::new();
    // One bad batch is skipped and training goes on.
    skip_batch(&mut skipped,7,"a",other,68).unwrap();
    // Another batch at the same step with the same kind stops, recording nothing.
    let error=skip_batch(&mut skipped,7,"b","non-finite triplet update loss=NaN",60).unwrap_err();
    assert!(error.starts_with(super::production_recovery::STATE_FAILURE_PREFIX),"{error}");
    assert_eq!(skipped.len(),1);
    // Dropped facts of two different documents (digits only differ) are batch matters, as are an
    // update in between and the same batch again (a restart).
    let dropped=|id:&str|FailureKind::DroppedFact.error(format_args!("alignment draw placed 1 of the 2 labelled facts of partial document {id}"));
    let mut skipped=Vec::new();
    for (step,batch,reason) in [(7,"a",dropped("1071550")),(7,"b",dropped("106950-1")),
        (7,"c",FailureKind::Packing.error("document 3 has no slot in row 1")),(8,"d",dropped("13486213")),(8,"e",other.into()),
        (9,"f",other.into()),(9,"f",other.into())] {
        skip_batch(&mut skipped,step,batch,&reason,10).unwrap();
    }
    assert_eq!(skipped.iter().map(|skip|skip["kind"].as_str().unwrap()).collect::<Vec<_>>(),
        ["dropped_fact","dropped_fact","packing","dropped_fact","other","other","other"]);
}
#[cfg(test)]
#[test]
fn a_fourth_failing_batch_at_one_step_stops_whatever_the_kinds_cpu(){
    let dropped=|id:&str|FailureKind::DroppedFact.error(format_args!("alignment draw placed 1 of the 2 labelled facts of partial document {id}"));
    let mut skipped=Vec::new();
    for (batch,reason) in [("a",dropped("1")),("b",FailureKind::Packing.error("document 3 has no slot in row 1")),("c",dropped("2"))] {
        skip_batch(&mut skipped,7,batch,&reason,10).unwrap();
    }
    let error=skip_batch(&mut skipped,7,"d",&dropped("3"),10).unwrap_err();
    assert!(error.starts_with(super::production_recovery::STATE_FAILURE_PREFIX)
        &&error.contains("step 7 did not move through 3 skipped batches (kinds dropped_fact, packing, dropped_fact)"),"{error}");
    assert_eq!(skipped.len(),3);
    skip_batch(&mut skipped,8,"d",&dropped("3"),10).unwrap();
}
#[cfg(test)]
#[test]
fn stop_at_evaluation_boundary_saves_without_validation(){
    assert_eq!(post_update_validation(true,false,false,24,24),None);
    assert_eq!(post_update_validation(true,false,true,10000,24),None);
    assert_eq!(post_update_validation(false,false,false,24,24),Some(true));
    assert_eq!(post_update_validation(false,false,false,25,24),Some(false));
}

fn same_experiment_options(saved:&Value,options:&ProductionOptions)->Result<bool,String>{
    let mut saved=saved.clone();let mut requested=serde_json::to_value(options).map_err(|error|error.to_string())?;
    // Options recorded before the exposure schedule existed ran the registered mix without a warm-up.
    if let Some(object)=saved.as_object_mut(){
        object.entry("exposure_own_probability").or_insert(json!(REGISTERED_OWN_PROBABILITY));
        object.entry("exposure_warmup_start_step").or_insert(json!(0));
        object.entry("exposure_warmup_updates").or_insert(json!(0));
    }
    // Artifact location, runtime diagnostics and validation cadence do not change model/data/RNG or LR schedule.
    for value in [&mut saved,&mut requested]{
        // The phase may change at a resume (circuit-first, then joint), with a fresh schedule.
        if let Some(object)=value.as_object_mut(){object.remove("profile_phase_sync");object.remove("eval_interval");object.remove("output");object.remove("phase");}
    }
    Ok(saved==requested)
}
fn apply_resume_options(state:&mut ResumeState,options:&ProductionOptions)->Result<(),String>{
    if state.packing_policy != PACKING_POLICY {
        return Err(format!("checkpoint packing identity {} differs from {}; import into a separate output to change the packing stream",
            state.packing_policy, PACKING_POLICY));
    }
    if !same_experiment_options(&state.recorded_options,options)? {
        return Err("native triplet resume options differ from saved experiment; import into a separate output to change policy".into());
    }
    // Re-record runtime changes with native serde; every schedule, loader and selection field stays intact.
    state.recorded_options=serde_json::to_value(options).map_err(|error|error.to_string())?;
    Ok(())
}
fn preserve_relocated_recovery(source:&Path,target:&Path)->Result<(),String>{
    use super::production_recovery::RecoveryJournal;
    let read=|path:&Path|->Result<Option<Vec<u8>>,String>{
        match std::fs::symlink_metadata(path){
            Ok(metadata) if !metadata.is_file()=>return Err(format!("recovery journal must be a regular file: {}",path.display())),
            Ok(_)=>{},
            Err(error) if error.kind()==std::io::ErrorKind::NotFound=>return Ok(None),
            Err(error)=>return Err(format!("{}: {error}",path.display())),
        }
        std::fs::read(path).map(Some).map_err(|error|format!("{}: {error}",path.display()))
    };
    let Some(bytes)=read(source)? else{return Ok(());};
    let journal=serde_json::from_slice(&bytes).map_err(|error|format!("{}: {error}",source.display()))?;
    let mut validated=RecoveryJournal::default();validated.merge(journal)?;
    if let Some(existing)=read(target)?{
        // A replay after an allocation failure relocates again from the unchanged checkpoint; the target
        // then holds the source's entries and this run's own, at least as strict. Anything else conflicts.
        let existing:RecoveryJournal=serde_json::from_slice(&existing).map_err(|error|format!("{}: {error}",target.display()))?;
        let mut merged=existing.clone();merged.merge(validated)?;
        if merged!=existing{return Err("relocated recovery journal conflicts with the existing target; preserve and reconcile explicitly".into());}
    }else{
        let mut file=OpenOptions::new().write(true).create_new(true).open(target)
            .map_err(|error|format!("{}: {error}",target.display()))?;
        file.write_all(&bytes).and_then(|_|file.sync_all()).map_err(|error|format!("{}: {error}",target.display()))?;
        if let Some(parent)=target.parent(){File::open(parent).and_then(|file|file.sync_all()).map_err(|error|error.to_string())?;}
    }
    Ok(())
}
fn relocate_loader_state(saved:&mut LoaderState,requested:&LoaderConfig,previous_output:&Path,new_output:&Path)->Result<(),String>{
    let mut relocated=saved.config.clone();
    relocated.tokenizer_config=requested.tokenizer_config.clone();
    if relocated.allocation_recovery!=requested.allocation_recovery{
        let previous=previous_output.join(super::production_recovery::JOURNAL_FILE);
        let current=new_output.join(super::production_recovery::JOURNAL_FILE);
        if relocated.allocation_recovery.as_deref()!=Some(previous.as_path())
            ||requested.allocation_recovery.as_deref()!=Some(current.as_path()){
            return Err("loader allocation recovery path is not the managed output relocation".into());
        }
        relocated.allocation_recovery=requested.allocation_recovery.clone();
    }
    // Only artifact paths can change. Seeds, source identities, budgets and all other loader settings stay exact.
    if relocated!=*requested{return Err("loader configuration differs from checkpoint beyond managed artifact relocation".into());}
    if saved.config.allocation_recovery!=requested.allocation_recovery{
        preserve_relocated_recovery(saved.config.allocation_recovery.as_deref().expect("validated source journal path"),
            requested.allocation_recovery.as_deref().expect("validated target journal path"))?;
    }
    saved.config=relocated;
    Ok(())
}
fn reset_selection_for_policy(state:&mut ResumeState,previous_policy:Option<&str>,previous_attention_policy:Option<&str>)->Option<Value>{
    if previous_policy==Some(crate::config::CANDIDATE_SELECTION_POLICY)
        &&previous_attention_policy==Some(crate::config::LOCAL_ATTENTION_POLICY)
        &&state.selection_score_identity.as_deref()==Some(SELECTION_SCORE_IDENTITY){return None;}
    let previous_selection_score_identity=state.selection_score_identity.replace(SELECTION_SCORE_IDENTITY.into());
    Some(json!({"previous_policy":previous_policy,"current_policy":crate::config::CANDIDATE_SELECTION_POLICY,
        "previous_attention_policy":previous_attention_policy,"current_attention_policy":crate::config::LOCAL_ATTENTION_POLICY,
        "previous_selection_score_identity":previous_selection_score_identity,"current_selection_score_identity":SELECTION_SCORE_IDENTITY,
        "previous_best_f1":state.best_f1.take(),"previous_latest_f1":state.latest_f1.take(),"selection_reset":true}))
}
fn loader_snapshot(loader:&Loader,path:&Path)->Result<Value,String> {
    let mut snapshot=loader.snapshot();snapshot.config.tokenizer_config=path.to_owned();serde_json::to_value(snapshot).map_err(|e|e.to_string())
}
/// Validation extraction batches reuse the microbatch budget `max_padded_tokens`.
fn validation(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    tokenizer:&Arc<dre_text::SentencePieceTokenizer>,device:&Device,limits:crate::extract::ExtractionLimits,
    max_padded_tokens:usize)->Result<Value,String> {
    crate::eval::production_validation::extraction_validation(model,config,examples,Arc::clone(tokenizer),device,limits,max_padded_tokens)
}
pub fn production_train(options:&ProductionOptions,stop_at_step:Option<usize>)->Result<(),String>{production_train_with_device(options,stop_at_step,gpu_device)}

/// Training resumes only from `OUTPUT/latest` and starts fresh only in an output directory without
/// bundle files: a bundle at the root (converted or copied there instead of into `latest/`) is an
/// error, never ignored in favour of a random model at step 0.
fn check_output_start(output:&Path)->Result<(),String>{
    if output.join("latest").exists(){return Ok(());}
    let found=[MANIFEST_FILE,WEIGHTS_FILE].into_iter().filter(|name|output.join(name).exists()).collect::<Vec<_>>();
    if found.is_empty(){return Ok(());}
    Err(format!("output directory {} holds a bundle ({}) at its root but no latest/: training resumes only from {}/latest; \
        put the bundle there (convert with NEW_DIR = OUTPUT/latest), or use an output directory without bundle files to start fresh",
        output.display(),found.join(", "),output.display()))
}

#[cfg(test)]
mod output_start_tests {
    use super::*;

    /// A bundle at the output root without `latest/` refuses to start; an output directory
    /// without bundle files starts fresh; one with `latest/` resumes.
    #[test]
    fn bundle_at_output_root_without_latest_is_an_error_cpu(){
        let root=std::env::temp_dir().join(format!("dre-output-start-{}",burn::module::ParamId::new().val()));
        std::fs::create_dir_all(&root).unwrap();
        assert_eq!(check_output_start(&root),Ok(()),"an empty output directory starts fresh");
        std::fs::write(root.join("phases.jsonl"),b"").unwrap();
        assert_eq!(check_output_start(&root),Ok(()),"run logs are not bundle files");
        std::fs::write(root.join(MANIFEST_FILE),b"{}").unwrap();
        let error=check_output_start(&root).unwrap_err();
        assert!(error.contains("at its root but no latest/")&&error.contains(MANIFEST_FILE),"{error}");
        std::fs::remove_file(root.join(MANIFEST_FILE)).unwrap();
        std::fs::write(root.join(WEIGHTS_FILE),b"").unwrap();
        assert!(check_output_start(&root).unwrap_err().contains(WEIGHTS_FILE));
        std::fs::create_dir_all(root.join("latest")).unwrap();
        assert_eq!(check_output_start(&root),Ok(()),"with latest/ the trainer resumes from it");
        std::fs::remove_dir_all(&root).unwrap();
    }
}

fn production_train_with_device(options:&ProductionOptions,stop_at_step:Option<usize>,make_device:impl FnOnce()->Device)->Result<(),String> {
    options.validate()?;
    check_output_start(&options.output)?;
    let max_slots=options.slot_limit()?;
    let max_calls=options.call_limit()?;
    let phase_path=options.output.join("phases.jsonl");
    let (phase_sink,phase_log)=open_phase_log(&phase_path)?;
    let _run_session=profile::phase_session(PhaseContext::default(),options.profile_phase_sync,Arc::clone(&phase_sink));
    cleanup_incomplete_bundles(&options.output).map_err(|e|e.to_string())?;
    STOP.store(false,Ordering::Relaxed);
    let memory_guard=MemoryGuard::start(options.memory_headroom_bytes,&STOP)?;
    unsafe{signal(15,stop);signal(2,stop);}
    let plain=make_device();let device=plain.clone().autodiff();
    let latest=options.output.join("latest");
    let mut loader_config=options.loader_config();
    let load_phase=profile::phase("load_bundle",||device.clone());
    let mut selection_policy_transition=None;
    let (mut config,mut model,tokenizer_files,tokenizer,mut state,momentum)=if latest.exists(){
        let bundle=load_bundle(&latest,&device).map_err(|e|e.to_string())?;
        let mut state=bundle.validated_resume.ok_or("native training bundle lacks validated resume state")?;
        let previous_output=state.recorded_options.get("output").and_then(Value::as_str)
            .map(PathBuf::from).ok_or("saved experiment lacks its original output location")?;
        apply_resume_options(&mut state,options)?;
        selection_policy_transition=reset_selection_for_policy(&mut state,
            bundle.manifest.ablation_switches.get("candidate_selection_policy").map(String::as_str),
            bundle.manifest.ablation_switches.get("selection_local_attention_policy").map(String::as_str));
        loader_config.tokenizer_config=latest.join(TOKENIZER_CONFIG_FILE);
        if !state.loader.is_null(){let mut saved:LoaderState=serde_json::from_value(state.loader).map_err(|e|e.to_string())?;
            relocate_loader_state(&mut saved,&loader_config,&previous_output,&options.output)?;
            state.loader=serde_json::to_value(saved).map_err(|e|e.to_string())?;}
        let states=bundle.model.denoiser.chain_circuit.states();
        let momentum=CircuitMomentum::load(&latest,states,&plain)?;
        (bundle.config,bundle.model,bundle.tokenizer_files,bundle.tokenizer,state,momentum)
    }else{
        let (files,tokenizer)=TokenizerFiles::read(&options.tokenizer).map_err(|e|e.to_string())?;
        if !options.trial&&tokenizer.vocab_size()!=131072{return Err("production requires the 131072-piece tokenizer; fixture models are trial-only".into());}
        let ontology=OntologyConfig::from_native_labels(Loader::discover(&loader_config)?)?;
        let text=TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),tokenizer.vocab_size());
        let mut config=RelationExtractorConfig::for_tokenizer(text,ontology);
        config.encoder=config.encoder.with_precision(options.precision);
        config.denoiser.precision=options.precision;
        config.span_prior.precision=options.precision;
        config.denoiser.slot_chunk=options.slot_chunk;config.train.optimizer.learning_rate=options.learning_rate;
        config.train.optimizer.warmup_steps=options.warmup_steps;config.train.freeze_encoder=options.freeze_encoder;
        config.train.max_document_tokens=config.encoder.max_tokens;
        config.train.sampling_seed=options.seed;config.train.phase=options.phase;device.seed(options.seed);
        let model=config.init(&device).map_err(|e|e.to_string())?;model.visit(&mut InitializeParameters);
        let state=ResumeState{version:1,next_step:0,total_steps:options.steps,elapsed_seconds:0.0,consumed_tokens:0,
            rng_seed:options.seed,accumulation:options.accumulation,batch_documents:options.batch_documents,batch_tokens:options.batch_tokens,
            packing:options.packing_limits(&config),packing_policy:PACKING_POLICY.into(),best_f1:None,latest_f1:None,loader:Value::Null,
            selection_score_identity:Some(SELECTION_SCORE_IDENTITY.into()),
            validation_identity:String::new(),validation_per_shard:options.validation_per_shard,
            recorded_options:serde_json::to_value(options).map_err(|e|e.to_string())?,tensor_transfer:None,
            nonfinite_gradient_retries:0,nonfinite_gradient_failures:0,failed_batch:None,skipped_batches:Vec::new()};
        let momentum=CircuitMomentum::zeros(model.denoiser.chain_circuit.states(),&plain);
        (config,model,files,tokenizer,state,momentum)
    };
    drop(load_phase);
    let tokenizer=Arc::new(tokenizer);
    apply_denoiser_precision(&mut config,&mut model,options.precision,&device);
    config.span_prior.precision=options.precision;
    model.mention_head.set_precision(options.precision);
    model.same_entity_linker.set_precision(options.precision);
    let mut momentum=momentum;
    let phase_transition=enter_phase(&mut config.train,&mut momentum,options.phase,state.next_step);
    let schedule_end=schedule_end(&config.train.optimizer,state.total_steps,options);
    config.validate().map_err(|e|e.to_string())?;
    model=phase_gates(model,config.train.phase);
    let mut checked_negatives=options.checked_training_negatives.as_ref()
        .map(|input|CheckedTrainingNegatives::load(input,&config)).transpose()?;
    let checked_negative_count=checked_negatives.as_ref().map_or(0,|input|input.assertions);
    // `freeze_encoder` freezes only the source encoder backbone and its bank projection;
    // head-side relation definition adaptation (`pool`, `norm`, `projection`) stays trainable.
    model.encoder=model.encoder.set_require_grad(!config.train.freeze_encoder);
    model.encoder_bank_projection=model.encoder_bank_projection.set_require_grad(!config.train.freeze_encoder);
    model.relation_definition_pool=model.relation_definition_pool.set_require_grad(true);
    model.relation_definition_norm=model.relation_definition_norm.set_require_grad(true);
    model.relation_definition_projection=model.relation_definition_projection.set_require_grad(true);
    let limits=options.packing_limits(&config);
    let data_phase=profile::phase("data_setup",||device.clone());
    let mut loader=if state.loader.is_null(){Loader::new(loader_config.clone(),&config.ontology)?}else{
        Loader::restore(loader_config.clone(),&config.ontology,serde_json::from_value(state.loader.clone()).map_err(|e|e.to_string())?)?};
    let recovery=super::production_recovery::AllocationRecovery::install(options.output.join(super::production_recovery::JOURNAL_FILE),loader.allocation_recovery().clone());
    // A replay trains every update on one batch file's documents instead of the loader's draw.
    let replay=std::env::var_os(super::production_hardest::REPLAY_BATCH).map(|path|{let path=PathBuf::from(path);
        super::production_hardest::replay_batch(&path,&loader_config,&config.ontology).map(|examples|(path,examples))}).transpose()?;
    let validation_set=fixed_validation(&loader_config,&config.ontology,options.validation_per_shard)?;
    let (mut heldout,checked):(Vec<_>,Vec<_>)=validation_set.examples.into_iter().partition(|example|example.record.split=="validation");
    heldout.sort_by_key(|example|example.tokenized.len()/32);
    if heldout.is_empty(){return Err("no native validation documents".into());}
    let identity=super::production_data::validation_identity(heldout.iter().chain(&checked))?;
    if !state.validation_identity.is_empty()&&state.validation_identity!=identity{return Err("fixed validation subset changed since checkpoint".into());}
    state.validation_identity=identity;
    drop(data_phase);
    let pad=tokenizer.special_id("<pad>").ok_or("tokenizer has no <pad>")?;
    let (mut optimizer,optimizer_rates)=production_optimizer_with_rates(&config.train.optimizer);
    if latest.exists(){let _phase=profile::phase("optimizer.load",||device.clone());
        optimizer=optimizer.load(latest.join(OPTIMIZER_FILE)).map_err(|e|format!("optimizer load: {e:?}"))?;}
    std::fs::create_dir_all(&options.output).map_err(|e|e.to_string())?;
    let mut metrics=OpenOptions::new().create(true).append(true).open(options.output.join("metrics.jsonl")).map_err(|e|e.to_string())?;
    let bundled_tokenizer=latest.join(TOKENIZER_CONFIG_FILE);
    state.loader=loader_snapshot(&loader,&bundled_tokenizer)?;
    if !latest.exists(){save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&momentum,&state).map_err(|e|e.to_string())?;}
    let mut circuit_steps=momentum.steps();
    log(&mut metrics,json!({"kind":"start","options":options,"step":state.next_step,"model":config.model,
        "circuit_execution_identity":CIRCUIT_EXECUTION_IDENTITY,
        "content_supervision_policy":CONTENT_SUPERVISION_POLICY,
        "validation_identity":state.validation_identity,"slot_memory_ceiling":max_slots,
        "loaded_checked_negative_assertions":checked_negative_count,"phase":config.train.phase,"phase_transition":phase_transition,
        "schedule_start":config.train.optimizer.schedule_start,"schedule_end":schedule_end,
        "denoiser_precision":config.denoiser.precision,
        "intrinsic_circuit_optimizer":{"source_policy":crate::config::CIRCUIT_OPTIMIZER_POLICY,
            "momentum":crate::config::CIRCUIT_FLOW_MOMENTUM,"circuit_steps":circuit_steps,"step_rows":crate::config::CIRCUIT_STEP,
            "accumulation_target_variables":crate::config::CIRCUIT_ACCUMULATION,
            "flow_normalization":"per-sequence averages over the updates since the last step: sum of w(t_d) F_d / D, reach sum of rho_d / D; physical microbatches summed"},
        "parameter_groups":parameter_group_description(&config.train.optimizer),
        "candidate_selection_policy":crate::config::CANDIDATE_SELECTION_POLICY,
        "selection_score_identity":state.selection_score_identity,
        "local_attention_radius":dre_attention::LOCAL_ATTENTION_RADIUS,"local_attention_policy":crate::config::LOCAL_ATTENTION_POLICY,
        "selection_policy_transition":selection_policy_transition,
        "max_calls":max_calls,"reverse":crate::config::REVERSE_POLICY,"phase_file":phase_path,
        "phase_sync":options.profile_phase_sync,"replay_batch":replay.as_ref().map(|(path,_)|path),
        "readback_count_unit":"wrapped logical host download calls"}))?;
    // Prepare static relation definitions once per run (and cache raw backbone h_final when frozen).
    let relation_inventory={let _phase=profile::phase("relation_inventory",||device.clone());
        model.prepare_relation_inventory(&tokenizer,&config.ontology.relations,&device)?};
    let plain_relation_inventory = relation_inventory.without_autodiff();
    let frozen_relation_bank=config.train.freeze_encoder.then(||{
        let _phase=profile::phase("relation_backbone_cache",||device.clone());
        model.valid().encode_relation_backbone(&plain_relation_inventory)
    });
    let tracked_frozen_relation_bank = frozen_relation_bank.clone().map(Tensor::from_inner);
    let started=Instant::now();let elapsed_before=state.elapsed_seconds;let mut checkpoint=Instant::now();
    let fail_at_step=std::env::var(FAIL_FIRST_BATCH_AT_STEP).ok().map(|value|value.parse::<usize>()
        .map_err(|error|format!("{FAIL_FIRST_BATCH_AT_STEP}={value}: {error}"))).transpose()?;
    let mut failing_batch=None::<String>;
    'updates: while (options.train_indefinitely||state.next_step<state.total_steps)
        &&stop_at_step.is_none_or(|target|state.next_step<target)&&!STOP.load(Ordering::Relaxed){
        let step_started=Instant::now();let step=state.next_step;
        // The device's peak counters restart here, so the step line's peaks are this update's (all
        // attempts of its batch included).
        super::production_memory::reset_cuda_memory_peaks();
        let _step_session=profile::phase_session(PhaseContext{step:Some(step),..Default::default()},
            options.profile_phase_sync,Arc::clone(&phase_sink));
        let update_phase=profile::phase("update",||device.clone());
        check_phase_log(&phase_log)?;
        let before=loader.snapshot();let mut examples=Vec::new();
        {let _phase=profile::phase("loader",||device.clone());
            match &replay {
                Some((_,batch))=>examples.extend(batch.iter().cloned()),
                None=>for _ in 0..options.accumulation{let batch=loader.next_batch()?;if batch.is_empty(){break;}examples.extend(batch);},
            }}
        if examples.is_empty(){break;}
        if let Some(input)=&mut checked_negatives {
            for example in &mut examples {input.attach(example,&config)?;}
        }
        let hash=super::production_recovery::batch_identity(&examples);
        if fail_at_step==Some(step)&&failing_batch.is_none(){failing_batch=Some(hash.clone());}
        if state.failed_batch.as_ref().is_some_and(|failed|failed!=&hash){return Err("pending numeric retry drew a different logical batch".into());}
        let planning_phase=profile::phase("planning",||device.clone());
        let planned=triplet_plans(&examples,&limits,max_slots)?;
        let plans=super::production_recovery::constrain_plans(planned,&examples,&limits,
            recovery.journal().batches.get(&hash),
            |_|max_slots,plan_query_microbatches)?;
        drop(planning_phase);
        let mut retried=state.failed_batch.is_some();
        let circuit_step=config.train.optimizer.circuit_step_at(config.train.phase,step,schedule_end);
        let accumulation=crate::config::CIRCUIT_ACCUMULATION[config.train.phase as usize];
        // The injected failure skips the microbatches, so its two attempts cost no objective.
        let injected=failing_batch.as_ref()==Some(&hash)&&fail_at_step==Some(step);
        let (grads,circuit_update,next_momentum,circuit_report,norm,group_norms,revision_gradients,loss,denoising_values,tokens,slots)=loop{
            let mut accumulated=GradientsParams::new();let mut circuit_flows=None;
            let mut loss=0.0;let mut tokens=0;let mut slots=0;
            let mut denoising_values=[0.0f64;JOINT_METRIC_WIDTH];
            let mut objective_failure=injected.then(||FailureKind::Injected.error(format_args!(
                "injected failure of the first batch at step {step} ({FAIL_FIRST_BATCH_AT_STEP})")));
            // Share one plain forward across microbatches and record its graph only at recomputation.
            let mut relations=(!injected).then(||{let _phase=profile::phase("relation_encoder",||device.clone());
                let values = source_training::relation_embeddings(
                    &model.valid(), &plain_relation_inventory, frozen_relation_bank.as_ref(),
                );
                UpdateRelations::new(values, false)});
            for (micro,physical) in plans.iter().enumerate().take(if injected {0} else {plans.len()}){
                let relations=relations.as_mut().expect("an attempt that runs microbatches encodes the definitions");
                let _micro_context=profile::phase_scope(Some(micro),None);
                let micro_phase=profile::phase("microbatch",||device.clone());
                recovery.enter(&hash,step,physical,&examples);device.seed(seed(state.rng_seed,step,micro));
                match triplet_objective(&model,&config,&examples,physical,max_slots,max_calls,options.own_trajectory_probability(step),step,state.rng_seed,0,pad,relations.leaf(),&device,false){
                    Ok(mut objective)=>{
                        write_phase_value(&phase_log,json!({"kind":"microbatch_objective_complete","step":step,"microbatch":micro,
                            "attempt":usize::from(retried)+1,"timing":objective.timing,"denoising_wall_seconds":objective.denoising_wall_seconds,
                            "tokens":objective.tokens,"slots":objective.slots,"byte_classes":objective.byte_classes,
                            "logical_documents":physical.placement.iter().map(Vec::len).sum::<usize>(),
                            "shape":{"batch":physical.placement.len(),"tokens":physical.tokens,"queries":physical.slots_per_row}}))?;
                        loss+=f64::from(host(objective.total.inner())[0]);tokens+=objective.tokens;slots+=objective.slots;
                        accumulate_denoising_metrics(&mut denoising_values,&objective.denoising_metrics);
                        if let Some(flows)=objective.circuit_flows.take(){
                            merge_validated_flows(&mut circuit_flows,flows);
                        }
                        relations.add(objective.relation_gradient.take());
                        if let Some(grads)=objective.gradients.take(){
                            let _phase=profile::phase("microbatch.finish_gradients",||device.clone());
                            recovery.accumulate_microbatch(&model,&mut accumulated,grads);
                        }else{recovery.leave();}
                    },
                    Err(error)=>{
                        write_phase_value(&phase_log,json!({"kind":"microbatch_failed","step":step,"microbatch":micro,
                            "nonfinite_failures":usize::from(error.contains("non-finite")||error.contains("nonfinite")),"error":error}))?;
                        // Resource-target overflow fails H070 admission, never a retried/skipped batch.
                        if super::production_recovery::is_fatal_cuda_error(&error)
                            ||error.contains("pre-birth missing-count target overflow") {return Err(error);}
                        objective_failure=Some(error);recovery.leave();break;
                    },
                }
                if let Some(timer)=micro_phase {
                    let timing=timer.finish();
                    write_phase_value(&phase_log,json!({"kind":"microbatch_complete","step":step,"microbatch":micro,"timing":timing}))?;
                }
                check_phase_log(&phase_log)?;
            }
            // The definitions' backward, once, on every microbatch's summed leaf gradient.
            if objective_failure.is_none()&&let Some(relations)=relations.take(){
                let _phase=profile::phase("relation_encoder.backward",||device.clone());
                let grads={let _component=dre_core::profile::component("relation_backward",||device.clone());
                    relations.backward(&model, || source_training::relation_embeddings(
                        &model, &relation_inventory, tracked_frozen_relation_bank.as_ref(),
                    ))};
                if let Some(grads)=grads {recovery.accumulate_microbatch(&model,&mut accumulated,grads);}
            }
            drop(relations);
            normalize_revision_gradients(&model, &mut accumulated,
                denoising_values[DenoisingMetric::RevisionEligibleDocuments as usize]);
            let (grads,norm,unclipped_norm,group_norms,revision_gradients)={let _phase=profile::phase("gradient_norm_clip",||device.clone());
                let unclipped=unclipped_parameters(&model);
                let (grads,group_norms,norm,unclipped_norm)=if config.train.phase==TrainingPhase::CircuitFirst {
                    let group_norms=super::production_gradient::group_gradient_norms(&model,&accumulated);
                    let accumulated=retain_gradients(&model,accumulated,&circuit_first_parameters(&model));
                    let (grads,norm,unclipped_norm)=clip_neural_gradients(&model,&model.denoiser.chain_circuit,accumulated,
                        config.train.optimizer.gradient_clip_norm,&unclipped);
                    (grads,group_norms,norm,unclipped_norm)
                } else {
                    super::production_gradient::clip_neural_gradients_with_group_norms(&model,&model.denoiser.chain_circuit,accumulated,
                        config.train.optimizer.gradient_clip_norm,&unclipped)
                };
                recovery.finish_gradient_clip(&model,&grads);
                let revision_gradients = revision_projection_gradient_norms(&model, &grads);
                (grads,norm,unclipped_norm,group_norms,revision_gradients)};
            // The gate head, soft-mask scalars and κ stay out of the clip, so their norm is checked too:
            // a non-finite gradient there never reaches AdamW or a save.
            if objective_failure.is_none()&&norm.is_finite()&&unclipped_norm.is_finite()&&loss.is_finite()
                &&revision_gradients.iter().all(|norm| norm.is_finite()){
                // Eq.(9): add this update to the pending sums; at the phase's threshold, step with
                // the momentum-corrected per-sequence flows and reach. A refused step leaves the
                // momentum, T and the pending sums as they were before this update (its flows are not
                // added); the batch is retried and skipped, and the next batch failing alike stops the run.
                let prepared=circuit_flows.as_ref().map(|flows|{
                    let (next,taken)=momentum.accumulate(flows,accumulation);
                    let report=json!({"targets":taken.targets,"documents":flows.documents,"pending_targets":taken.pending_targets,
                        "threshold":accumulation,"step_taken":taken.step.is_some()});
                    taken.step.as_ref().map(|step|prepare_circuit_update(&model.denoiser.chain_circuit,step,circuit_step)).transpose()
                        .map(|update|(update,(next,taken.completed_steps),report))
                }).transpose();
                match prepared {
                    Ok(Some((update,next,report)))=>break(grads,update,Some(next),report,norm,group_norms,revision_gradients,loss,denoising_values,tokens,slots),
                    Ok(None)=>break(grads,None,None,serde_json::Value::Null,norm,group_norms,revision_gradients,loss,denoising_values,tokens,slots),
                    Err(error)=>objective_failure=Some(error),
                }
            }
            eprintln!("nonfinite_update step={step} loss={loss} gradient_norm={norm} unclipped_gradient_norm={unclipped_norm} objective_failure={objective_failure:?}");
            super::production_gradient::report_nonfinite_gradients(&model,&grads);
            state.nonfinite_gradient_failures+=1;
            let reason=objective_failure.unwrap_or_else(||format!("non-finite triplet update loss={loss} gradient_norm={norm} unclipped_gradient_norm={unclipped_norm} revision_gradients={revision_gradients:?}"));
            // Both attempts start from the same memory: drop the failed attempt's buffers and return
            // its unused pages, as after every completed update.
            drop((grads,circuit_flows));device.memory_cleanup();
            if retried||!options.retry_nonfinite_gradient_once{
                // The batch failed again with the same seeds, so it fails the same way on every try:
                // skip it, record it in the resume state and the metrics, and train on; or, before any
                // save, stop for the model's state, leaving `latest` as the retry wrote it.
                if let Err(error)=skip_batch(&mut state.skipped_batches,step,&hash,&reason,examples.len()){
                    log(&mut metrics,json!({"kind":"state_failure","step":step,"batch":hash,"failure":FailureKind::of(&reason),
                        "reason":reason,"skipped_batches":state.skipped_batches.len()}))?;
                    return Err(error);
                }
                eprintln!("skipped_batch step={step} batch={hash} reason={reason}");
                state.failed_batch=None;state.loader=loader_snapshot(&loader,&bundled_tokenizer)?;
                log(&mut metrics,json!({"kind":"skipped_batch","step":step,"batch":hash,"failure":FailureKind::of(&reason),"reason":reason,
                    "documents":examples.len(),"skipped_batches":state.skipped_batches.len()}))?;
                save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&momentum,&state).map_err(|e|e.to_string())?;
                continue 'updates;
            }
            state.failed_batch=Some(hash.clone());state.loader=serde_json::to_value(&before).map_err(|e|e.to_string())?;
            save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&momentum,&state).map_err(|e|e.to_string())?;
            state.nonfinite_gradient_retries+=1;retried=true;
        };
        let rate=config.train.optimizer.learning_rate_at(step,schedule_end);
        let group_rates=optimizer_rates.set(&config.train.optimizer,step,schedule_end);
        {let _phase=profile::phase("optimizer",||device.clone());
            model=optimizer.step(rate,model,grads);
            if let Some(update)=circuit_update {model=update.apply(model);}
            recovery.finish_optimizer(&model);}
        if let Some((next,steps))=next_momentum {momentum=next;circuit_steps=steps;}
        // Return unused backing pages; model parameters and Adam moments remain live.
        device.memory_cleanup();
        state.next_step+=1;state.consumed_tokens+=tokens as u64;state.failed_batch=None;
        state.elapsed_seconds=elapsed_before+started.elapsed().as_secs_f64();state.loader=loader_snapshot(&loader,&bundled_tokenizer)?;
        let update_timing=update_phase.map(|timer|timer.finish());
        check_phase_log(&phase_log)?;
        let update_seconds=step_started.elapsed().as_secs_f64();
        let cuda_memory=super::production_memory::cuda_memory_snapshot();
        let clip=config.train.optimizer.gradient_clip_norm;
        let memory=memory_snapshot();
        let (graph_gate_bias,endpoint_prior_strengths)=head_diagnostics(&model);
        let step_metric = |key: DenoisingMetric| denoising_values[key as usize];
        let conditional_loss = step_metric(DenoisingMetric::TargetNll)
            / step_metric(DenoisingMetric::Documents).max(1.0);
        log(&mut metrics,json!({"kind":"step","step":state.next_step,"phase":config.train.phase,"loss":loss,"gradient_norm":norm,
            "gradient_group_norms":group_norms,"clip_scale":super::production_gradient::clip_scale(norm,clip),
            "conditional_loss":conditional_loss,"gain_gradient":revision_gradients[0],"strength_gradient":revision_gradients[1],
            "informative_gain_pairs":step_metric(DenoisingMetric::InformativeGainPairs),
            "informative_strength_pairs":step_metric(DenoisingMetric::InformativeStrengthPairs),
            "learning_rate":rate,"soft_mask_learning_rate":group_rates[SOFT_MASK_GROUP],"gate_learning_rate":group_rates[GATE_GROUP],
            "circuit_step":circuit_step,"circuit_accumulation":circuit_report,"circuit_steps":circuit_steps,
            "tokens":tokens,"slots":slots,"consumed_tokens":state.consumed_tokens,"seconds":update_seconds,
            "logical_documents":examples.len(),"physical_microbatches":plans.len(),"optimizer_step":true,
            "microbatch_shapes":plans.iter().map(|physical|json!({"rows":physical.placement.len(),"tokens":physical.tokens,
                "queries":physical.slots_per_row,"documents":physical.placement.iter().map(Vec::len).sum::<usize>()})).collect::<Vec<_>>(),
            "documents_per_second":examples.len() as f64/update_seconds,"tokens_per_second":tokens as f64/update_seconds,
            "timing_boundary":"loader through completed optimizer parameter buffers, unused-page cleanup and loader snapshot; excludes validation/checkpoint and step diagnostic readbacks",
            "denoising":denoising_report(&denoising_values),"memory":memory,"cuda_memory":cuda_memory,
            "graph_gate_bias":graph_gate_bias,
            "phase_timing":update_timing,
            "h2_endpoint_prior_strengths":endpoint_prior_strengths}))?;
        let last=!options.train_indefinitely&&state.next_step==state.total_steps;
        let Some(validate)=post_update_validation(STOP.load(Ordering::Relaxed),options.throughput_only,last,state.next_step,options.eval_interval)else{break;};
        if validate{
            let _phase=profile::phase("validation",||device.clone());
            plain.seed(seed(state.rng_seed,state.next_step,usize::MAX));
            let report=validation(&model.valid(),&config,&heldout,&tokenizer,&plain,options.extraction_limits()?,options.max_padded_tokens)?;
            let selection_score=report["selection_score"].as_f64().ok_or("validation report lacks numeric selection_score")?;
            let best=state.record_selection(selection_score);
            log(&mut metrics,json!({"kind":"validation","step":state.next_step,"selection_score":selection_score,"report":report}))?;
            if options.checked_diagnostics&&!checked.is_empty(){
                let report=crate::eval::production_validation::extraction_diagnostics(&model.valid(),&config,&checked,
                    Arc::clone(&tokenizer),crate::extract::ExtractionMode::ProposedEntities,&plain,
                    options.extraction_limits()?,options.max_padded_tokens)?;
                log(&mut metrics,json!({"kind":"checked_diagnostics","step":state.next_step,"report":report}))?;
            }
            if best{save_production_bundle(&options.output,"best",&model,&config,&tokenizer_files,&optimizer,&momentum,&state).map_err(|e|e.to_string())?;}
        }
        if last||checkpoint.elapsed().as_secs_f64()>=options.checkpoint_minutes*60.0
            ||options.checkpoint_steps.is_some_and(|interval|state.next_step%interval==0){
            let _phase=profile::phase("checkpoint.latest",||device.clone());
            save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&momentum,&state).map_err(|e|e.to_string())?;checkpoint=Instant::now();
        }
    }
    state.elapsed_seconds=elapsed_before+started.elapsed().as_secs_f64();state.loader=loader_snapshot(&loader,&bundled_tokenizer)?;
    save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&momentum,&state).map_err(|e|e.to_string())?;
    log(&mut metrics,json!({"kind":"finish","step":state.next_step,"consumed_tokens":state.consumed_tokens,"best_f1":state.best_f1,
        "selection_score":state.latest_f1,"selection_score_identity":state.selection_score_identity,
        "memory_guard":memory_guard.checkpoint_requested(),"elapsed_seconds":state.elapsed_seconds}))?;
    if memory_guard.checkpoint_requested(){
        return Err(format!("{} requested graceful checkpoint exit",super::production_memory::MEMORY_GUARD_PREFIX));
    }
    Ok(())
}

fn profile_cohort_eligible<'a>(tokens:usize,mut relation_labels:impl Iterator<Item=&'a str>)->bool {
    (513..=768).contains(&tokens)&&relation_labels.any(|label|label!="NO_RELATION")
}

/// One read-only, real-data production objective/backward for an admitted CUDA profiling process.
/// No optimizer state, validation, training continuation, checkpoint writes, or failure replay is used.
pub fn profile_microbatch(options:&ProductionOptions,batch:usize)->Result<Value,String>{
    if !matches!(batch,1|2|4|8|16){return Err("profile microbatch size must be 1, 2, 4, 8, or 16".into());}
    if !cfg!(feature="cuda"){return Err("profile-microbatch requires a CUDA-enabled binary".into());}
    options.validate()?;
    if !options.freeze_encoder{return Err("isolated microbatch profiling requires freeze_encoder=true".into());}
    let phase_path=options.output.join(format!("profile-b{batch}-phases.jsonl"));
    let (sink,phase_log)=open_phase_log(&phase_path)?;
    let session=profile::phase_session(PhaseContext{step:Some(0),microbatch:Some(0),denoising_pass:None},
        options.profile_phase_sync,sink);
    let session_id=session.id();
    let result=(||->Result<Value,String>{
        STOP.store(false,Ordering::Relaxed);
        let memory_guard=MemoryGuard::start(options.memory_headroom_bytes,&STOP)?;
        let plain=gpu_device();let device=plain.autodiff();
        let run_phase=profile::phase("profile_microbatch",||device.clone());
        let latest=options.output.join("latest");
        let bundle={let _phase=profile::phase("load_bundle",||device.clone());
            load_bundle(&latest,&device).map_err(|error|error.to_string())?};
        let config=bundle.config;let mut model=bundle.model;
        if !config.train.freeze_encoder{return Err("profiling checkpoint must declare a frozen encoder".into());}
        model.encoder=model.encoder.set_require_grad(false);
        model.encoder_bank_projection=model.encoder_bank_projection.set_require_grad(false);
        model.relation_definition_pool=model.relation_definition_pool.set_require_grad(true);
        model.relation_definition_norm=model.relation_definition_norm.set_require_grad(true);
        model.relation_definition_projection=model.relation_definition_projection.set_require_grad(true);
        let pad=bundle.tokenizer.special_id("<pad>").ok_or("profiling tokenizer has no <pad>")?;
        let mut examples={
            let _phase=profile::phase("profile.cohort_select",||device.clone());
            let mut loader_config=options.loader_config();
            loader_config.max_tokens=config.train.max_document_tokens;
            // Restart the same finite one-document stream for every B; require positive gold
            // so every selected document exercises matching as well as the backward path.
            loader_config.documents_per_batch=1;loader_config.tokens_per_batch=0;
            loader_config.training_tokens=u64::MAX;loader_config.train_indefinitely=false;
            loader_config.allocation_recovery=None;
            let mut loader=Loader::new(loader_config,&config.ontology)?;
            let mut selected=Vec::with_capacity(batch);
            while selected.len()<batch {
                let next=loader.next_batch()?;
                if next.is_empty(){return Err(format!("source inventory exhausted after finding {} profiling documents with 513..768 tokens and an annotated non-NO_RELATION relation",selected.len()));}
                for example in next {
                    if profile_cohort_eligible(example.tokenized.len(),example.record.relations.iter().map(|relation|relation.label.as_str())) {
                        selected.push(example);
                        if selected.len()==batch{break;}
                    }
                }
            }
            selected
        };
        if let Some(input)=&options.checked_training_negatives {
            let mut negatives=CheckedTrainingNegatives::load(input,&config)?;
            for example in &mut examples {negatives.attach(example,&config)?;}
        }
        let physical=PlannedMicrobatch{placement:(0..batch).map(|index|vec![index]).collect(),
            tokens:768,slots_per_row:options.slot_limit()?,oversized_document:false};
        let identities=examples.iter().map(|example|json!({"id":example.record.id,"source":example.record.source,
            "output_schema":example.output_schema,"language":example.record.language,"tokens":example.tokenized.len(),
            "released_relation_rows":example.record.relations.len(),"text_sha256":
                dre_text::source::sha256_hex(&dre_text::source::sha256(example.record.text.as_bytes()))})).collect::<Vec<_>>();
        write_phase_value(&phase_log,json!({"kind":"microbatch_profile_start","session_id":session_id,
            "batch":batch,"shape":{"batch":batch,"tokens":768,"slot_memory_ceiling":options.slot_limit()?},"documents":identities,
            "checkpoint":latest,"profile_phase_sync":options.profile_phase_sync,
            "optimizer_loaded":false,"optimizer_step":false,"checkpoint_write":false,"validation":false}))?;
        let relation_inventory=model.prepare_relation_inventory(&bundle.tokenizer,&config.ontology.relations,&device)?;
        let cached_relation_h=model.encode_relation_backbone(&relation_inventory).detach();
        device.seed(seed(options.seed,0,0));
        let relations=model.pool_relation_definitions(cached_relation_h,&relation_inventory);
        let mut objective=triplet_objective(&model,&config,&examples,&physical,options.slot_limit()?,options.call_limit()?,options.own_trajectory_probability(0),0,options.seed,0,pad,&relations,&device,false)?;
        let loss=f64::from(host(objective.total.inner())[0]);
        let values=objective.denoising_metrics;
        let denoising_values:[f64;JOINT_METRIC_WIDTH]=std::array::from_fn(|index|f64::from(values[index]));
        let gradients=objective.gradients.take().ok_or("profiling objective produced no gradients")?;
        let gradient_norm={let _phase=profile::phase("profile.gradient_norm",||device.clone());
            super::production_gradient::global_gradient_norm(&model,&gradients)};
        let finite=loss.is_finite()&&gradient_norm.is_finite()&&values.iter().all(|value|value.is_finite());
        let measured=run_phase.map(|timer|timer.finish()).unwrap_or_default();
        let report=json!({"kind":"microbatch_profile_complete","session_id":session_id,"batch":batch,
            "shape":{"batch":batch,"tokens":768,"slot_memory_ceiling":options.slot_limit()?,"byte_classes":objective.byte_classes},
            "documents":identities,"checkpoint":latest.canonicalize().map_err(|error|error.to_string())?,
            "phase_file":phase_path,"profile_phase_sync":options.profile_phase_sync,
            "timing":measured,"objective_timing":objective.timing,"denoising_wall_seconds":objective.denoising_wall_seconds,
            "loss":loss,"gradient_norm":gradient_norm,"finite":finite,"valid_tokens":objective.tokens,"slots":objective.slots,
            "denoising":denoising_report(&denoising_values),"cuda_memory":super::production_memory::cuda_memory_snapshot(),
            "host_memory":memory_snapshot(),"memory_guard_requested_stop":memory_guard.checkpoint_requested(),
            "optimizer_loaded":false,"optimizer_step":false,"checkpoint_write":false,"validation":false,
            "readback_count_unit":"wrapped logical host download calls",
            "timing_semantics":"wall/queued-device synchronization; not guaranteed pure GPU kernel latency"});
        write_phase_value(&phase_log,&report)?;
        if !finite{return Err("profiling objective or gradients were non-finite".into());}
        if memory_guard.checkpoint_requested(){return Err("host memory reserve requested the profiling run to stop".into());}
        check_phase_log(&phase_log)?;
        Ok(report)
    })();
    if let Err(error)=&result {
        write_phase_value(&phase_log,json!({"kind":"microbatch_profile_error","session_id":session_id,"batch":batch,"error":error}))?;
    }
    result
}

#[path="production_query.rs"]
mod source_training;
pub(crate) use source_training::{CountState,UpdateRelations,gold_likelihood,triplet_objective,triplet_plans};
#[cfg(test)]
pub(crate) use source_training::exp004_tests;
use source_training::{JOINT_METRIC_WIDTH,denoising_report,
    denoising_values_report,accumulate_denoising_metrics,DenoisingMetric};

#[cfg(test)]
mod phase_telemetry_tests {
    use super::*;

    #[test]
    fn removed_document_cap_is_rejected_and_both_packing_budgets_remain_resume_identity_cpu() {
        let options=ProductionOptions::default();
        let saved=serde_json::to_value(&options).unwrap();
        for field in ["max_padded_tokens","max_padded_slots"] {
            let mut changed=saved.clone();
            changed[field]=json!(changed[field].as_u64().unwrap()+1);
            assert!(!same_experiment_options(&changed,&options).unwrap(),"{field}");
        }
        let mut obsolete=saved;
        obsolete["max_documents_per_microbatch"]=json!(8);
        let error=serde_json::from_value::<ProductionOptions>(obsolete.clone()).unwrap_err();
        assert!(error.to_string().contains("unknown field"));
        assert!(!same_experiment_options(&obsolete,&options).unwrap(),"old policy cannot silently resume under new placement");
    }

    #[test]
    fn operational_slot_and_call_limits_are_mandatory_and_separate_from_materialized_slots() {
        let mut options=ProductionOptions::default();
        assert!(options.slot_limit().is_err());assert!(options.call_limit().is_err());
        options.max_slots=Some(0);options.max_calls=Some(7);
        assert_eq!(options.slot_limit().unwrap(),0);assert_eq!(options.call_limit().unwrap(),7);
        options.validate().unwrap();
        options.max_calls=Some(0);assert!(options.validate().is_err());
    }

    /// The exposure schedule round-trips through the options and the recorded options a bundle
    /// resumes from; recordings older than the schedule mean the registered mix without a warm-up,
    /// and a warm-up cannot be added or changed at a resume.
    #[test]
    fn exposure_schedule_round_trips_and_old_recordings_mean_the_registered_mix_cpu() {
        let registered=ProductionOptions{max_slots:Some(8),max_calls:Some(7),..Default::default()};
        let warmup=ProductionOptions{exposure_warmup_start_step:8064,exposure_warmup_updates:24,..registered.clone()};
        let value=serde_json::to_value(&warmup).unwrap();
        let back:ProductionOptions=serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(&back).unwrap(),value);
        assert!(same_experiment_options(&value,&back).unwrap());
        assert_eq!((back.own_trajectory_probability(8063),back.own_trajectory_probability(8064)),(0.5,0.0));
        assert_eq!((back.own_trajectory_probability(8087),back.own_trajectory_probability(8088)),(0.0,0.5));
        let mut old=serde_json::to_value(&registered).unwrap();
        for key in ["exposure_own_probability","exposure_warmup_start_step","exposure_warmup_updates"]{old.as_object_mut().unwrap().remove(key);}
        let parsed:ProductionOptions=serde_json::from_value(old.clone()).unwrap();
        assert_eq!((parsed.exposure_own_probability,parsed.exposure_warmup_updates),(REGISTERED_OWN_PROBABILITY,0));
        assert!(same_experiment_options(&old,&registered).unwrap(),"recordings before the schedule ran the registered mix");
        assert!(!same_experiment_options(&old,&warmup).unwrap(),"a warm-up cannot be added at a resume");
        assert!(!same_experiment_options(&value,&ProductionOptions{exposure_warmup_updates:12,..warmup.clone()}).unwrap());
        registered.validate().unwrap();
        for probability in [-0.1,1.1,f64::NAN] {
            assert!(ProductionOptions{exposure_own_probability:probability,..registered.clone()}.validate().is_err(),"{probability}");
        }
    }

    #[cfg(not(feature="cuda"))]
    #[test]
    fn profile_batch_admission_includes_eight_and_sixteen_without_running_a_device() {
        let options=ProductionOptions::default();
        for batch in [1,2,4,8,16] {
            assert_eq!(profile_microbatch(&options,batch).unwrap_err(),"profile-microbatch requires a CUDA-enabled binary");
        }
        for batch in [0,3,32] {
            assert_eq!(profile_microbatch(&options,batch).unwrap_err(),"profile microbatch size must be 1, 2, 4, 8, or 16");
        }
    }

    #[test]
    fn profiling_cohort_requires_length_and_annotated_positive_relation() {
        for tokens in [512,769] {
            assert!(!profile_cohort_eligible(tokens,["redocred:r"].into_iter()));
        }
        for tokens in [513,768] {
            assert!(!profile_cohort_eligible(tokens,std::iter::empty()));
            assert!(!profile_cohort_eligible(tokens,["NO_RELATION"].into_iter()));
            assert!(profile_cohort_eligible(tokens,["NO_RELATION","redocred:r"].into_iter()));
        }
    }

    #[test]
    fn phase_sync_is_diagnostic_but_schedule_and_rng_remain_strict() {
        let mut options=ProductionOptions::default();
        let mut saved=serde_json::to_value(&options).unwrap();
        options.profile_phase_sync=true;
        assert!(same_experiment_options(&saved,&options).unwrap());
        saved.as_object_mut().unwrap().remove("profile_phase_sync");
        assert!(same_experiment_options(&saved,&options).unwrap());
        options.seed+=1;
        assert!(!same_experiment_options(&saved,&options).unwrap());
        options.seed-=1;options.learning_rate*=2.0;
        assert!(!same_experiment_options(&saved,&options).unwrap());
    }

    fn resume_fixture(options:&ProductionOptions)->ResumeState{
        ResumeState {version:1,next_step:18,total_steps:10000,elapsed_seconds:1234.5,consumed_tokens:123456,
            rng_seed:options.seed,accumulation:1,batch_documents:16,batch_tokens:0,
            packing:MicrobatchLimits {row_tokens:512,row_slots:256,max_padded_tokens:2048,max_padded_slots:1024,
                length_bucket:32,max_document_tokens:4096},
            packing_policy:PACKING_POLICY.into(),best_f1:Some(0.25),latest_f1:Some(0.125),
            selection_score_identity:Some(SELECTION_SCORE_IDENTITY.into()),
            loader:json!({"pending_seed":u64::MAX,"draw":47}),validation_identity:"full-native-cohort".into(),
            validation_per_shard:2,recorded_options:serde_json::to_value(&options).unwrap(),tensor_transfer:None,
            nonfinite_gradient_retries:1,nonfinite_gradient_failures:0,failed_batch:Some("pending-batch".into()),skipped_batches:Vec::new()}
    }
    #[test]
    fn production_packing_previous_identity_is_readable_and_refuses_exact_resume_cpu() {
        let options = ProductionOptions::default();
        let mut saved = resume_fixture(&options);
        saved.packing_policy = super::super::production_packing::PREVIOUS_PACKING_POLICY.into();
        saved.validate().unwrap();
        let error = apply_resume_options(&mut saved, &options).unwrap_err();
        assert!(error.contains("packing identity"));
        saved.packing_policy = "unrecognized_packing".into();
        assert!(saved.validate().is_err());
    }
    #[test]
    fn validation_interval_resume_preserves_training_and_selection_state_cpu() {
        let mut options=ProductionOptions::default();
        options.seed=9_007_199_254_740_993;
        options.eval_interval=6;
        let mut state=resume_fixture(&options);
        let mut preserved=serde_json::to_value(&state).unwrap();
        preserved.as_object_mut().unwrap().remove("recorded_options");
        let optimizer=crate::config::OptimizerConfig::new();
        let rate=state.learning_rate(&optimizer,state.next_step);
        options.eval_interval=24;
        apply_resume_options(&mut state,&options).unwrap();
        assert_eq!(state.recorded_options["eval_interval"],24);
        assert_eq!(state.recorded_options["seed"].as_u64(),Some(options.seed));
        assert_eq!(state.learning_rate(&optimizer,state.next_step),rate);
        let mut actual=serde_json::to_value(&state).unwrap();
        actual.as_object_mut().unwrap().remove("recorded_options");
        assert_eq!(actual,preserved,"cadence must not reset training, loader, or selection");
        apply_resume_options(&mut state,&options).unwrap();
        for field in ["steps","warmup_steps","validation_per_shard","seed","training_tokens"] {
            let mut changed=state.recorded_options.clone();
            changed[field]=json!(changed[field].as_u64().unwrap()+1);
            assert!(!same_experiment_options(&changed,&options).unwrap(),"{field} must stay strict");
        }
        let recorded=state.recorded_options.clone();
        options.learning_rate*=2.0;
        assert!(apply_resume_options(&mut state,&options).is_err());
        assert_eq!(state.recorded_options,recorded,"rejected changes must not update the checkpoint policy");
    }

    #[test]
    fn relocated_output_resume_preserves_clocks_but_rejects_training_changes_cpu(){
        let mut options=ProductionOptions::default();options.freeze_encoder=false;options.seed=u64::MAX-123;
        let mut state=resume_fixture(&options);
        let mut expected=serde_json::to_value(&state).unwrap();expected.as_object_mut().unwrap().remove("recorded_options");
        options.output=PathBuf::from("runs/shared-scorer-copy");
        apply_resume_options(&mut state,&options).unwrap();
        assert_eq!(state.recorded_options["output"],"runs/shared-scorer-copy");
        let mut actual=serde_json::to_value(&state).unwrap();actual.as_object_mut().unwrap().remove("recorded_options");
        assert_eq!(actual,expected);
        let recorded=state.recorded_options.clone();
        options.freeze_encoder=true;assert!(apply_resume_options(&mut state,&options).is_err());options.freeze_encoder=false;
        options.seed-=1;assert!(apply_resume_options(&mut state,&options).is_err());options.seed+=1;
        options.learning_rate*=2.0;assert!(apply_resume_options(&mut state,&options).is_err());
        assert_eq!(state.recorded_options,recorded);
    }

    #[test]
    fn relocated_resume_restores_real_loader_pending_rng_and_exact_recovery_journal_cpu(){
        use super::super::production_recovery::{RecoveryJournal,BatchRecovery,document_identity,JOURNAL_FILE};
        struct Scratch(PathBuf);
        impl Drop for Scratch{fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
        let root=Scratch(std::env::temp_dir().join(format!("dre-relocated-loader-{}",burn::module::ParamId::new().val())));
        let previous=root.0.join("old");let current=root.0.join("new");
        let fixture:Value=serde_json::from_str(include_str!("../../tests/fixtures/relation_native.json")).unwrap();
        let native=fixture["records"].as_array().unwrap().iter().find(|row|row["source"]=="webred").unwrap();
        let names=serde_json::from_value(fixture["relations"].clone()).unwrap();
        let base=crate::data::convert(&native["native"],"webred","en","train",&names).unwrap();
        let records:Vec<_>=(0..37).map(|index|{let mut record=base.clone();record.id=format!("relocated-{index}");record}).collect();
        let shard=root.0.join("prepared/webred/en/train.jsonl");
        std::fs::create_dir_all(shard.parent().unwrap()).unwrap();
        std::fs::write(&shard,records.iter().map(|record|serde_json::to_string(record).unwrap()+"\n").collect::<String>()).unwrap();
        let (files,_)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
        let mut tokenizer_config=files.config.clone();tokenizer_config.model_file=files.model_file_name();
        for output in [&previous,&current]{
            let latest=output.join("latest");std::fs::create_dir_all(&latest).unwrap();
            std::fs::write(latest.join(TOKENIZER_CONFIG_FILE),tokenizer_config.to_json()).unwrap();
            std::fs::write(latest.join(files.model_file_name()),&files.model_bytes).unwrap();
        }
        let mut options=ProductionOptions::default();
        options.output=previous.clone();options.prepared_root=root.0.join("prepared");options.checked_root=root.0.join("checked");
        options.workers=1;options.batch_documents=2;options.seed=u64::MAX-123;options.train_indefinitely=true;
        let mut old_config=options.loader_config();old_config.tokenizer_config=previous.join("latest").join(TOKENIZER_CONFIG_FILE);
        let ontology=OntologyConfig::from_native_labels(Loader::discover(&old_config).unwrap()).unwrap();
        let mut original=Loader::new(old_config.clone(),&ontology).unwrap();original.next_batch().unwrap();
        let mut saved=original.snapshot();assert!(!saved.pending.is_empty());drop(original);
        saved.allocation_recovery.batches.insert("checkpoint-only".into(),BatchRecovery{step:17,max_documents:1,reason:"retained checkpoint replay".into()});
        let text=std::fs::read_to_string(&shard).unwrap();
        let pending_record:crate::data::Record=serde_json::from_str(text[saved.pending[0].byte_offset as usize..].lines().next().unwrap()).unwrap();
        let tokenizer=dre_text::SentencePieceTokenizer::load(&old_config.tokenizer_config).unwrap().0;
        let labels=crate::schema_domain::native_label_indices(&ontology).unwrap();
        let excluded=super::super::production_data::prepare_example(pending_record,&tokenizer,&labels,old_config.max_tokens).unwrap().unwrap();
        let mut disk=RecoveryJournal::default();
        disk.batches.insert("disk-only".into(),BatchRecovery{step:18,max_documents:1,reason:"retained disk replay".into()});
        let bytes=serde_json::to_vec_pretty(&disk).unwrap();
        let old_path=previous.join(JOURNAL_FILE);let new_path=current.join(JOURNAL_FILE);
        std::fs::write(&old_path,&bytes).unwrap();
        let mut requested=old_config.clone();requested.tokenizer_config=current.join("latest").join(TOKENIZER_CONFIG_FILE);
        requested.allocation_recovery=Some(new_path.clone());
        let mut relocated=saved.clone();
        relocate_loader_state(&mut relocated,&requested,&previous,&current).unwrap();
        let mut expected=saved.clone();expected.config=requested.clone();assert_eq!(relocated,expected);
        assert_eq!(std::fs::read(&old_path).unwrap(),bytes);assert_eq!(std::fs::read(&new_path).unwrap(),bytes);
        let mut uninterrupted=Loader::restore(old_config.clone(),&ontology,saved.clone()).unwrap();
        let mut restored=Loader::restore(requested.clone(),&ontology,relocated.clone()).unwrap();
        assert!(restored.allocation_recovery().batches.contains_key("checkpoint-only"));
        assert!(restored.allocation_recovery().batches.contains_key("disk-only"));
        // Verify WP-0.2: a journal attempting to permanently drop a document is refused cleanly.
        let mut dropping_disk=disk.clone();
        dropping_disk.skipped_documents.insert(document_identity(&excluded),"irreducible refusal".into());
        std::fs::write(&new_path,serde_json::to_vec_pretty(&dropping_disk).unwrap()).unwrap();
        assert!(matches!(Loader::restore(requested.clone(),&ontology,relocated), Err(ref e) if e.contains("refusing to silently drop")));
        std::fs::write(&new_path,&bytes).unwrap();
        for _ in 0..3{
            let left=uninterrupted.next_batch().unwrap();let right=restored.next_batch().unwrap();
            assert_eq!(left.iter().map(|example|example.record.clone()).collect::<Vec<_>>(),right.iter().map(|example|example.record.clone()).collect::<Vec<_>>());
            let left=uninterrupted.snapshot();let mut right=restored.snapshot();right.config=left.config.clone();
            assert_eq!(left,right,"relocation must retain pending references, recovery accounting, RNG and all loader clocks");
        }
        drop(uninterrupted);drop(restored);
        let mut changed=requested.clone();changed.seed-=1;let mut rejected=saved.clone();
        assert!(relocate_loader_state(&mut rejected,&changed,&previous,&current).is_err());assert_eq!(rejected,saved);
        let mut unmanaged=saved.clone();unmanaged.config.allocation_recovery=Some(previous.join("other.json"));
        assert!(relocate_loader_state(&mut unmanaged,&requested,&previous,&current).is_err());
        let conflicting=serde_json::to_vec(&RecoveryJournal::default()).unwrap();std::fs::write(&new_path,&conflicting).unwrap();
        let mut rejected=saved.clone();
        assert!(relocate_loader_state(&mut rejected,&requested,&previous,&current).is_err());
        assert_eq!(rejected,saved);assert_eq!(std::fs::read(&old_path).unwrap(),bytes);assert_eq!(std::fs::read(&new_path).unwrap(),conflicting);
        // A replay after an allocation failure relocates again: the target holds the source and this run's entry.
        let mut replayed=disk.clone();
        replayed.batches.insert("this-run".into(),BatchRecovery{step:19,max_documents:2,reason:"allocation failure after relocation".into()});
        let replayed=serde_json::to_vec(&replayed).unwrap();std::fs::write(&new_path,&replayed).unwrap();
        let mut again=saved.clone();
        relocate_loader_state(&mut again,&requested,&previous,&current).unwrap();
        assert_eq!(std::fs::read(&new_path).unwrap(),replayed,"the replay keeps the target journal");
        std::fs::write(&new_path,&conflicting).unwrap();
        std::fs::remove_file(&old_path).unwrap();preserve_relocated_recovery(&old_path,&new_path).unwrap();
        assert_eq!(std::fs::read(&new_path).unwrap(),conflicting,"absent source must not erase a target journal");
        std::fs::remove_file(&new_path).unwrap();preserve_relocated_recovery(&old_path,&new_path).unwrap();assert!(!new_path.exists());
    }

    #[test]
    fn candidate_policy_transition_resets_only_incomparable_selection_scores_cpu(){
        for (previous_policy,previous_score_identity) in [
            (None,Some(SELECTION_SCORE_IDENTITY)),
            (Some("first_valid_sample_v1"),Some(SELECTION_SCORE_IDENTITY)),
            (Some(crate::config::CANDIDATE_SELECTION_POLICY),None),
            (Some(crate::config::CANDIDATE_SELECTION_POLICY),Some("pooled_validation_micro_f1")),
        ]{
            let mut saved=serde_json::to_value(resume_fixture(&ProductionOptions::default())).unwrap();
            if let Some(identity)=previous_score_identity{saved["selection_score_identity"]=json!(identity);}
            else{saved.as_object_mut().unwrap().remove("selection_score_identity");}
            let mut state:ResumeState=serde_json::from_value(saved).unwrap();
            state.validate().unwrap();
            let mut expected=state.clone();
            expected.best_f1=None;expected.latest_f1=None;
            expected.selection_score_identity=Some(SELECTION_SCORE_IDENTITY.into());
            let transition=reset_selection_for_policy(&mut state,previous_policy,Some(crate::config::LOCAL_ATTENTION_POLICY)).unwrap();
            assert_eq!(transition,json!({"previous_policy":previous_policy,
                "current_policy":crate::config::CANDIDATE_SELECTION_POLICY,
                "previous_attention_policy":crate::config::LOCAL_ATTENTION_POLICY,"current_attention_policy":crate::config::LOCAL_ATTENTION_POLICY,
                "previous_selection_score_identity":previous_score_identity,"current_selection_score_identity":SELECTION_SCORE_IDENTITY,
                "previous_best_f1":0.25,"previous_latest_f1":0.125,"selection_reset":true}));
            assert_eq!(serde_json::to_value(&state).unwrap(),serde_json::to_value(&expected).unwrap(),
                "policy migration must preserve optimizer clocks, schedule, RNG, loader, and all other resume state");
            assert!(state.record_selection(0.1),"first current-policy validation must select even below the historical best");
            let selected=serde_json::to_value(&state).unwrap();
            assert!(reset_selection_for_policy(&mut state,Some(crate::config::CANDIDATE_SELECTION_POLICY),Some(crate::config::LOCAL_ATTENTION_POLICY)).is_none());
            assert_eq!(serde_json::to_value(&state).unwrap(),selected,"same-policy resumes must preserve their selected best");
            assert!(!state.record_selection(0.09),"later lower selection scores must not replace the selected best");
            assert_eq!(state.best_f1,Some(0.1));assert_eq!(state.latest_f1,Some(0.09));
            let saved=serde_json::to_value(&state).unwrap();
            let mut restored:ResumeState=serde_json::from_value(saved.clone()).unwrap();
            assert!(reset_selection_for_policy(&mut restored,Some(crate::config::CANDIDATE_SELECTION_POLICY),Some(crate::config::LOCAL_ATTENTION_POLICY)).is_none());
            assert_eq!(serde_json::to_value(&restored).unwrap(),saved,"persisted identity must prevent a second reset");
        }
        let mut state=resume_fixture(&ProductionOptions::default());
        let original=serde_json::to_value(&state).unwrap();
        assert!(reset_selection_for_policy(&mut state,Some(crate::config::CANDIDATE_SELECTION_POLICY),Some(crate::config::LOCAL_ATTENTION_POLICY)).is_none());
        assert_eq!(serde_json::to_value(&state).unwrap(),original);
    }

    #[test]
    fn attention_policy_transition_resets_only_selection_scores_cpu(){
        let mut state=resume_fixture(&ProductionOptions::default());
        let mut expected=state.clone();expected.best_f1=None;expected.latest_f1=None;
        let transition=reset_selection_for_policy(&mut state,Some(crate::config::CANDIDATE_SELECTION_POLICY),
            Some("all_local_attention_radius128")).unwrap();
        assert_eq!(transition["selection_reset"],true);
        assert_eq!(serde_json::to_value(&state).unwrap(),serde_json::to_value(&expected).unwrap());
        state.record_selection(0.1);
        let selected=serde_json::to_value(&state).unwrap();
        assert!(reset_selection_for_policy(&mut state,Some(crate::config::CANDIDATE_SELECTION_POLICY),Some(crate::config::LOCAL_ATTENTION_POLICY)).is_none());
        assert_eq!(serde_json::to_value(&state).unwrap(),selected);
    }

    #[test]
    fn record_selection_compares_human_source_selection_scores_cpu(){
        let mut state=resume_fixture(&ProductionOptions::default());
        let lower_human_score=json!({"f1":0.99,"selection_score":0.2});
        assert!(!state.record_selection(lower_human_score["selection_score"].as_f64().unwrap()));
        assert_eq!(state.best_f1,Some(0.25));assert_eq!(state.latest_f1,Some(0.2));
        let higher_human_score=json!({"f1":0.01,"selection_score":0.3});
        assert!(state.record_selection(higher_human_score["selection_score"].as_f64().unwrap()));
        assert_eq!(state.best_f1,Some(0.3));assert_eq!(state.latest_f1,Some(0.3));
        assert!(!state.record_selection(0.3),"ties must not replace the best checkpoint");
        assert_eq!(state.best_f1,Some(0.3));assert_eq!(state.latest_f1,Some(0.3));
    }

    #[test]
    fn phase_jsonl_flushes_step_metrics_before_phase_completion_cpu() {
        struct Scratch(PathBuf);
        impl Drop for Scratch {
            fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}
        }
        let scratch=Scratch(std::env::temp_dir().join(format!("dre-production-phases-{}",burn::module::ParamId::new().val())));
        let path=scratch.0.join("phases.jsonl");
        let (sink,state)=open_phase_log(&path).unwrap();
        let session=profile::phase_session(PhaseContext{step:Some(17),microbatch:Some(2),denoising_pass:None},false,sink);
        let denoising_pass=profile::phase_scope(None,Some(3));
        let timer=profile::phase("denoising_pass",||panic!("unsynchronized telemetry must not resolve a device")).unwrap();
        let first=std::fs::read_to_string(&path).unwrap();
        let begin:Value=serde_json::from_str(first.trim()).unwrap();
        assert_eq!(begin["kind"],"phase_begin");
        assert_eq!(begin["step"],17);assert_eq!(begin["microbatch"],2);assert_eq!(begin["denoising_pass"],3);
        profile::host_readback("fixture",||7);
        let values=std::array::from_fn::<f32,JOINT_METRIC_WIDTH,_>(|index|index as f32);
        profile::phase_values("denoising_metrics",&values);
        let records=std::fs::read_to_string(&path).unwrap().lines()
            .map(|line|serde_json::from_str::<Value>(line).unwrap()).collect::<Vec<_>>();
        assert_eq!(records.len(),2);
        assert_eq!(records[1]["kind"],"phase_values");
        assert_eq!(records[1]["metrics"]["target_variables"],json!(1.0));
        assert_eq!(records[1]["metrics"]["field_revealed_fraction"].as_array().unwrap().len(),5);
        assert_eq!(records[1]["metrics"]["field_soft_mask_strength"].as_array().unwrap().len(),5);
        assert_eq!(records[1]["session_id"],begin["session_id"]);
        let measurement=timer.finish();
        assert_eq!(measurement.readbacks.calls,1);
        drop(denoising_pass);drop(session);
        write_phase_value(&state,json!({"kind":"fixture_complete","finite":true})).unwrap();
        check_phase_log(&state).unwrap();
        let records=std::fs::read_to_string(&path).unwrap().lines()
            .map(|line|serde_json::from_str::<Value>(line).unwrap()).collect::<Vec<_>>();
        assert_eq!(records.len(),4);
        assert_eq!(records[2]["kind"],"phase_end");
        assert_eq!(records[2]["readback_calls"],1);
        assert_eq!(records[2]["synchronized"],false);
        assert_eq!(records[3]["kind"],"fixture_complete");
        assert!(records[3]["unix_time"].as_f64().unwrap()>0.0);
    }
}

#[cfg(test)]
mod parameter_group_tests {
    use super::*;
    struct Paths {path:Vec<String>,found:Vec<(String,ParamId)>}
    impl ModuleVisitor for Paths {
        fn enter_module(&mut self,name:&str,_kind:&str) {self.path.push(name.into());}
        fn exit_module(&mut self,_name:&str,_kind:&str) {self.path.pop();}
        fn visit_float<const D:usize>(&mut self,parameter:&Param<Tensor<D>>) {self.found.push((self.path.join("."),parameter.id));}
    }

    #[test]
    fn wave4b_zero_decay_matches_encoder_paths_without_overriding_auxiliary_groups() {
        let id=ParamId::from(1u64);
        for path in [
            "encoder.backbone.stages.1.operator.Kron.forward.decay_bias",
            "encoder.backbone.stages.1.operator.Kron.cache.gate",
            "encoder.backbone.stages.1.operator.Kron.cache.sink",
            "encoder.backbone.stages.1.operator.Kron.norm.gamma",
            "encoder.backbone.stages.1.operator.Kron.decay_scale",
            "encoder.backbone.stages.1.operator.Kron.output_gate.bias",
            "encoder.backbone.embedding.table.weight",
        ] {assert!(NO_DECAY.matches(&id,Some(path)),"{path}");}
        for path in [
            "encoder.backbone.stages.1.operator.Kron.output_gate.weight",
            "encoder.backbone.stages.1.operator.Lngram.tables.0.weight",
            "denoiser.gate_head.initial.bias",
            "denoiser.chain_circuit.transition_gate_delta.bias",
            "denoiser.revision_out.bias",
            "denoiser.count_output.bias",
            "same_entity_linker.score.bias",
        ] {assert!(!NO_DECAY.matches(&id,Some(path)),"{path}");}
    }

    #[test]
    fn wave5b_span_and_count_scalars_skip_weight_decay_and_log_their_groups() {
        let id=ParamId::from(1u64);
        for path in [
            "denoiser.span_pair_strength",
            "denoiser.span_pair_oob_before",
            "denoiser.span_pair_oob_wide",
            "mention_head.start_prior_strength",
            "mention_head.end_prior_strength",
            "mention_head.object_start_prior_strength",
            "mention_head.object_end_prior_strength",
            "relation_definition_norm.gamma",
        ] {assert!(NO_DECAY.matches(&id,Some(path)),"{path}");}
        assert!(AUXILIARY_NO_DECAY.matches(&id,Some("denoiser.count_gates")));
        assert!(!NO_DECAY.matches(&id,Some("denoiser.count_gates")));
        assert!(!NO_DECAY.matches(&id,Some("mention_head.first.weight")));
        let groups=parameter_group_description(&OptimizerConfig::new());
        assert!(groups["revision"].as_str().unwrap().contains("zero weight decay"));
        assert!(groups["auxiliary_no_decay"].as_str().unwrap().contains("count and same-entity"));
        assert!(groups["no_decay"].as_str().unwrap().contains("span prior scalars"));
    }

    #[test]
    fn wave4b_indefinite_phase_change_keeps_the_configured_warmup() {
        let optimizer=OptimizerConfig::new().with_schedule_start(80).with_warmup_steps(4);
        let indefinite=ProductionOptions{steps:20,train_indefinitely:true,..ProductionOptions::default()};
        let end=schedule_end(&optimizer,20,&indefinite);
        assert_eq!(end,100);
        assert_eq!(optimizer.learning_rate_at(80,end),optimizer.learning_rate/4.0);
        assert_eq!(optimizer.learning_rate_at(83,end),optimizer.learning_rate);
        assert_eq!(schedule_end(&optimizer,200,&indefinite),200);
        let finite=ProductionOptions{train_indefinitely:false,..indefinite};
        assert_eq!(schedule_end(&optimizer,83,&finite),83);
    }

    #[test]
    fn wave4b_resume_precision_preserves_existing_parameter_ids_and_weights_cpu(){
        let (_,mut config)=super::source_training::exp004_tests::example();
        let device=Device::cpu().autodiff();
        let mut model=config.init(&device).unwrap();
        let mut before=Paths{path:Vec::new(),found:Vec::new()};
        model.denoiser.visit(&mut before);
        let relation=model.denoiser.relation_head.weight.val().inner().into_data();
        apply_denoiser_precision(&mut config,&mut model,Precision::Bf16Mixed,&device);
        let mut after=Paths{path:Vec::new(),found:Vec::new()};
        model.denoiser.visit(&mut after);
        assert_eq!(before.found,after.found);
        assert_eq!(model.denoiser.relation_head.weight.val().inner().into_data(),relation);
        assert_eq!(config.denoiser.precision,Precision::Bf16Mixed);
    }

    #[test]
    fn h160_auxiliary_zero_decay_keeps_restored_adam_state_and_scheduled_rate_cpu() {
        use burn::store::burn_pack::Reader;

        #[derive(Module, Debug)]
        struct CountFixture {
            count_output: Param<Tensor<1>>,
            relation_head: Param<Tensor<1>>,
        }
        #[derive(Module, Debug)]
        struct LinkerFixture {
            weight: Param<Tensor<1>>,
        }
        #[derive(Module, Debug)]
        struct AuxiliaryFixture {
            denoiser: CountFixture,
            same_entity_linker: LinkerFixture,
        }

        let plain = Device::ndarray();
        let device = plain.clone().autodiff();
        let parameter = |values| Param::from_tensor(Tensor::<1>::from_floats(values, &device));
        let model = AuxiliaryFixture {
            denoiser: CountFixture {
                count_output: parameter([1.5f32, -2.0]),
                relation_head: parameter([2.0, -0.5]),
            },
            same_entity_linker: LinkerFixture { weight: parameter([-1.0, 0.25]) },
        };
        let gradients = |model: &AuxiliaryFixture, values| {
            let mut result = GradientsParams::new();
            for id in [model.denoiser.count_output.id, model.denoiser.relation_head.id, model.same_entity_linker.weight.id] {
                result.register(id, Tensor::<1>::from_floats(values, &plain));
            }
            result
        };
        let config = OptimizerConfig::new().with_weight_decay(0.05);
        let mut baseline = AdamWConfig::new().with_beta_1(config.beta_1 as f32).with_beta_2(config.beta_2 as f32)
            .with_epsilon(config.epsilon as f32).with_weight_decay(config.weight_decay as f32).init();
        let first = gradients(&model, [0.2f32, -0.4]);
        let saved = baseline.step(0.02, model, first);
        let mut candidate = production_optimizer(&config).from_bytes(baseline.into_bytes().unwrap()).unwrap();
        let check_record = |left: &ModuleOptimizer, right: &ModuleOptimizer| {
            let left = Reader::from_bytes(left.into_bytes().unwrap()).unwrap();
            let right = Reader::from_bytes(right.into_bytes().unwrap()).unwrap();
            assert_eq!(left.scalars(), right.scalars());
            assert_eq!(left.metadata(), right.metadata());
            let mut names = left.tensor_names();
            names.sort_unstable();
            let mut restored_names = right.tensor_names();
            restored_names.sort_unstable();
            assert_eq!(names, restored_names);
            assert_eq!(names.len(), 6);
            for name in names { assert_eq!(left.tensor_data(name).unwrap(), right.tensor_data(name).unwrap()); }
        };
        check_record(&baseline, &candidate);

        let rate = 0.07;
        let next = [0.35f32, 0.12];
        let expected = baseline.step(rate, saved.clone(), gradients(&saved, next));
        let updated = candidate.step(rate, saved.clone(), gradients(&saved, next));
        check_record(&baseline, &candidate);
        let values = |parameter: &Param<Tensor<1>>| parameter.val().into_data().try_to_vec_as::<f32>().unwrap();
        for (before, decay, no_decay) in [
            (&saved.denoiser.count_output, &expected.denoiser.count_output, &updated.denoiser.count_output),
            (&saved.same_entity_linker.weight, &expected.same_entity_linker.weight, &updated.same_entity_linker.weight),
        ] {
            for ((before, decay), no_decay) in values(before).into_iter().zip(values(decay)).zip(values(no_decay)) {
                let expected_difference = rate * config.weight_decay * f64::from(before);
                assert!((f64::from(no_decay - decay) - expected_difference).abs() < 3e-7);
            }
        }
        assert_eq!(values(&expected.denoiser.relation_head), values(&updated.denoiser.relation_head));
    }

    #[test]
    fn h149_wiring_gate_residual_uses_router_rate_without_decay_cpu() {
        use dre_relations::chain_circuit::{ChainCircuit,ChainCircuitConfig};

        #[derive(Module,Debug)]
        struct DenoiserFixture {chain_circuit:ChainCircuit}
        #[derive(Module,Debug)]
        struct ModelFixture {denoiser:DenoiserFixture}

        fn fixed<const D:usize>(value:Tensor<D>,fill:f32)->Tensor<D> {
            let require_grad=value.is_require_grad();
            Tensor::full(value.dims(),fill,&value.device()).detach().set_require_grad(require_grad)
        }
        let plain=Device::ndarray();
        let device=plain.clone().autodiff();
        let mut circuit=ChainCircuitConfig::new(2).with_states(4).with_gate_groups(2).init(&device);
        let layer=&mut circuit.transition_gate_delta;
        layer.weight=layer.weight.clone().map(|value|fixed(value,2.0));
        layer.bias=layer.bias.take().map(|bias|bias.map(|value|fixed(value,-3.0)));
        let mut actual=ModelFixture{denoiser:DenoiserFixture{chain_circuit:circuit}};
        let mut expected=actual.clone();
        let gradients=|model:&ModelFixture| {
            let layer=&model.denoiser.chain_circuit.transition_gate_delta;
            let bias=layer.bias.as_ref().unwrap();
            let mut grads=GradientsParams::new();
            grads.register(layer.weight.id,Tensor::<2>::full(layer.weight.val().dims(),0.25,&plain));
            grads.register(bias.id,Tensor::<1>::full(bias.val().dims(),-0.5,&plain));
            grads
        };
        let config=OptimizerConfig::new().with_weight_decay(0.5).with_warmup_steps(4);
        let (mut optimizer,rates)=production_optimizer_with_rates(&config);
        let mut reference=AdamWConfig::new().with_beta_1(config.beta_1 as f32).with_beta_2(config.beta_2 as f32)
            .with_epsilon(config.epsilon as f32).with_weight_decay(0.0).init();
        for (step,network_rate) in [(0,0.07),(10,0.013)] {
            let gate_rate=rates.set(&config,step,100)[GATE_GROUP];
            let actual_grads=gradients(&actual);
            let expected_grads=gradients(&expected);
            actual=optimizer.step(network_rate,actual,actual_grads);
            expected=reference.step(gate_rate,expected,expected_grads);
            let actual_layer=&actual.denoiser.chain_circuit.transition_gate_delta;
            let expected_layer=&expected.denoiser.chain_circuit.transition_gate_delta;
            assert_eq!(actual_layer.weight.val().into_data(),expected_layer.weight.val().into_data());
            assert_eq!(actual_layer.bias.as_ref().unwrap().val().into_data(),expected_layer.bias.as_ref().unwrap().val().into_data());
        }
    }

    /// T12: explicit groups are disjoint, and the router bypasses the neural clip.
    /// The circuit-first phase keeps the leaf and count projections trainable.
    #[test]
    fn parameter_groups_partition_the_model_and_skip_the_clip_cpu() {
        use super::super::production_gradient::clip_neural_gradients_with_group_norms;

        let (_,mut config)=super::source_training::exp004_tests::example();
        config.denoiser.circuit_states=4;
        config.denoiser.gate_groups=2;
        let device=Device::ndarray();
        let model=config.init(&device).unwrap();
        let mut paths=Paths{path:Vec::new(),found:Vec::new()};model.visit(&mut paths);
        let soft=paths.found.iter().filter(|(path,id)|SOFT_MASK.matches(id,Some(path))).map(|(_,id)|*id).collect::<Vec<_>>();
        let gates=paths.found.iter().filter(|(path,id)|GATES.matches(id,Some(path))).map(|(_,id)|*id).collect::<Vec<_>>();
        let revision=paths.found.iter().filter(|(path,id)|REVISION.matches(id,Some(path))).map(|(_,id)|*id).collect::<Vec<_>>();
        let aux=paths.found.iter().filter(|(path,id)|AUXILIARY_NO_DECAY.matches(id,Some(path))).map(|(_,id)|*id).collect::<Vec<_>>();
        assert_eq!((soft.len(),gates.len(),revision.len()),(7,6,6),"six S1 scalars and κ; three gate layers and three H162 revision layers with biases");
        assert!(!aux.is_empty(),"count head and same_entity_linker parameters are excluded from global w(t) clip");
        assert!(soft.iter().all(|id|!gates.contains(id)&&!revision.contains(id)),"no parameter is in two groups");
        assert!(gates.iter().all(|id|!revision.contains(id)),"no parameter is in two groups");
        assert!(aux.iter().all(|id|!soft.contains(id)&&!gates.contains(id)&&!revision.contains(id)),"no parameter is in two groups");
        assert!(paths.found.iter().filter(|(_, id)| revision.contains(id))
            .all(|(path, id)| !NO_DECAY.matches(id, Some(path))));
        let mut unclipped=unclipped_parameters(&model);unclipped.sort();
        let mut expected=[soft.clone(),gates.clone(),revision.clone(),aux].concat();expected.sort();
        assert_eq!(unclipped,expected);
        let circuit=&model.denoiser.chain_circuit;
        let gate_delta=&circuit.transition_gate_delta;
        let gate_bias=gate_delta.bias.as_ref().unwrap();
        assert!(gates.contains(&gate_delta.weight.id)&&gates.contains(&gate_bias.id));
        assert!(!gates.contains(&circuit.transition.id));
        let mut grads=GradientsParams::new();
        let ones=|dims:[usize;2]|Tensor::<2>::ones(dims,&device)*1e3;
        let head=model.denoiser.relation_head.weight.val();grads.register(model.denoiser.relation_head.weight.id,ones(head.dims()));
        let gate=model.denoiser.gate_head.initial.weight.val();grads.register(model.denoiser.gate_head.initial.weight.id,ones(gate.dims()));
        grads.register(gate_delta.weight.id,ones(gate_delta.weight.val().dims()));
        grads.register(gate_bias.id,Tensor::<1>::ones(gate_bias.val().dims(),&device)*1e3);
        grads.register(circuit.transition.id,Tensor::<3>::ones(circuit.transition.val().dims(),&device)*1e3);
        grads.register(model.denoiser.soft_evidence.id,Tensor::<1>::ones([2],&device));
        let position_layers=std::iter::once(&circuit.endpoint_position_hidden).chain(&circuit.endpoint_position_out);
        for layer in position_layers.clone() {
            grads.register(layer.weight.id,ones(layer.weight.val().dims()));
            if let Some(bias)=&layer.bias {
                grads.register(bias.id,Tensor::<1>::ones(bias.val().dims(),&device)*1e3);
            }
        }
        let projection = &model.denoiser.revision_out;
        let projection_bias = projection.bias.as_ref().unwrap();
        let hidden = projection.weight.val().dims()[0];
        let mut projection_grad = vec![0.0; hidden * 6];
        projection_grad[..6].copy_from_slice(&[0.0, 0.0, 8.0, 24.0, 0.0, 0.0]);
        grads.register(projection.weight.id, Tensor::<1>::from_floats(projection_grad.as_slice(), &device).reshape([hidden, 6]));
        grads.register(projection_bias.id, Tensor::<1>::from_floats([0.0, 6.0, 0.0, 0.0, 10.0, 0.0], &device));
        normalize_revision_gradients(&model, &mut grads, 2.0);
        let (grads,_,norm,unclipped_norm)=clip_neural_gradients_with_group_norms(&model,circuit,grads,1.0,&unclipped);
        assert_eq!(revision_projection_gradient_norms(&model, &grads), [5.0, 13.0]);
        assert!(unclipped_norm.is_finite()&&unclipped_norm>0.0);
        assert!(norm>1.0);
        assert!(grads.get::<3>(circuit.transition.id).is_none(),"ω takes Eq.(9), not AdamW");
        let host2=|id|grads.get::<2>(id).unwrap().into_data().to_vec::<f32>().unwrap();
        assert!(host2(model.denoiser.gate_head.initial.weight.id).iter().all(|&g|g==1e3),"the gate head is outside the clip");
        assert!(host2(gate_delta.weight.id).iter().all(|&g|g==1e3));
        assert!(grads.get::<1>(gate_bias.id).unwrap().into_data().to_vec::<f32>().unwrap().iter().all(|&g|g==1e3));
        assert!(host2(model.denoiser.relation_head.weight.id).iter().all(|&g|g<1e3),"the network is clipped");
        assert_eq!(grads.get::<1>(model.denoiser.soft_evidence.id).unwrap().into_data().to_vec::<f32>().unwrap(),vec![1.0,1.0]);
        let kept=retain_gradients(&model,grads,&circuit_first_parameters(&model));
        assert!(kept.get::<2>(model.denoiser.relation_head.weight.id).is_none()&&kept.get::<2>(model.denoiser.gate_head.initial.weight.id).is_none());
        assert!(kept.get::<2>(gate_delta.weight.id).is_none()&&kept.get::<1>(gate_bias.id).is_none());
        for layer in position_layers {
            assert!(kept.get::<2>(layer.weight.id).is_some());
            if let Some(bias)=&layer.bias {assert!(kept.get::<1>(bias.id).is_some());}
        }
        let mut invalid=GradientsParams::new();
        invalid.register(gate_bias.id,Tensor::<1>::full(gate_bias.val().dims(),f32::NAN,&device));
        let (_,_,norm,unclipped_norm)=clip_neural_gradients_with_group_norms(&model,circuit,invalid,1.0,&unclipped);
        assert_eq!(norm,0.0);
        assert!(unclipped_norm.is_nan(),"the update's finite check includes the gate residual");
        let optimizer=OptimizerConfig::new().with_warmup_steps(4);
        let rates_a=GroupRates::new();
        let rates_b=GroupRates::new();
        assert_eq!(rates_a.set(&optimizer,0,100),[optimizer.soft_mask_learning_rate/4.0,GATE_LEARNING_RATE/4.0]);
        assert_eq!(rates_b.set(&optimizer,50,100),[optimizer.soft_mask_learning_rate,GATE_LEARNING_RATE]);
        assert_eq!(f64::from_bits(rates_a.0[SOFT_MASK_GROUP].load(Ordering::Relaxed)),optimizer.soft_mask_learning_rate/4.0,"per-optimizer rates stay isolated");
        let transition=|model:&RelationExtractor|model.denoiser.gate_head.transition.weight.val().into_data().to_vec::<f32>().unwrap();
        let gate_values=|model:&RelationExtractor| {
            let gate=&model.denoiser.chain_circuit.transition_gate_delta;
            let mut values=gate.weight.val().into_data().to_vec::<f32>().unwrap();
            values.extend(gate.bias.as_ref().unwrap().val().into_data().to_vec::<f32>().unwrap());
            values
        };
        let mut grid=model.clone();
        grid.denoiser.gate_head.transition.weight=grid.denoiser.gate_head.transition.weight.clone().map(|value|value.ones_like());
        let gate=&mut grid.denoiser.chain_circuit.transition_gate_delta;
        gate.weight=gate.weight.clone().map(|value|value.ones_like());
        gate.bias=gate.bias.take().map(|bias|bias.map(|value|value.ones_like()));
        let joint=phase_gates(grid.clone(),TrainingPhase::Joint);
        let circuit_first=phase_gates(grid,TrainingPhase::CircuitFirst);
        assert!(transition(&joint).iter().chain(&gate_values(&joint)).all(|&g|g==1.0),"joint keeps loaded gates");
        assert!(transition(&circuit_first).iter().chain(&gate_values(&circuit_first)).all(|&g|g==0.0),"circuit-first runs at zero gates");
    }
}

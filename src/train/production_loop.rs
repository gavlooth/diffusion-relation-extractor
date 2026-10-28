//! Resumable relation training with joint full-document source boundaries in EXP-004.
use std::collections::{BTreeMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::{GradientsAccumulator, GradientsParams};
#[cfg(test)]
use burn::optim::{AdamWConfig, ModuleOptimizer};
use burn::prelude::*;
use dre_core::{BatchLayout, DocumentLayout, Precision, gpu_device};
use dre_relations::{Candidates, DocumentEntities, Entity, GoldRelation, RelationTargets, SlotPlan, relation_loss};
use rand::{SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{OntologyConfig, RelationExtractor, RelationExtractorConfig, TextConfig};
use super::batch::BatchInputs;
use super::checkpoint_bundle::{TOKENIZER_CONFIG_FILE, TokenizerFiles, load_bundle};
use super::production_checkpoint::{OPTIMIZER_FILE, NonfiniteQuantity, ResumeState, cleanup_incomplete_bundles, production_optimizer, read_resume, save_production_bundle};
use super::production_data::{Loader, LoaderConfig, LoaderState, ProductionExample, fixed_validation};
use super::training_loop::clip_and_split;
use super::production_memory::{MINIMUM_RESERVE_BYTES, CHECKPOINT_MARGIN_BYTES, MemoryGuard, memory_available, memory_snapshot};
use super::production_packing::{PACKING_POLICY,MicrobatchLimits,PlannedMicrobatch,plan_microbatches,plan_query_microbatches};
use crate::extract::ExtractionMode;
#[cfg(test)]
use crate::eval::modes::extraction_counts;

const SOURCE_BOUNDARY_LOSS_CHUNK:usize=65_536;

static STOP: AtomicBool = AtomicBool::new(false);
unsafe extern "C" { fn signal(number: i32, handler: extern "C" fn(i32)) -> usize; }
extern "C" fn stop(_: i32) { STOP.store(true, Ordering::Relaxed); }


struct InitializeParameters;
impl ModuleVisitor for InitializeParameters {
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
        // Initialize every lazy parameter under the model seed before per-microbatch RNG reseeding.
        let _ = parameter.val();
    }
}

/// Freeze only pair parameters in phase 2; pair operations still differentiate their encoder inputs.
fn pair_parameters_for_phase(pairs:dre_relations::PairEncoder,phase:u8)->dre_relations::PairEncoder {
    pairs.set_require_grad(phase==1)
}

/// Tensor-presence only: inspect retained gradients without device readbacks or norm synchronization.
fn module_gradient_presence(module:&impl Module,gradients:&GradientsParams)->bool {
    struct Visitor<'a> {gradients:&'a GradientsParams,present:bool}
    impl ModuleVisitor for Visitor<'_> {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            if !self.present {self.present=self.gradients.get::<D>(param.id).is_some();}
        }
    }
    let mut visitor=Visitor {gradients,present:false};module.visit(&mut visitor);visitor.present
}
fn learned_head_gradient_presence(model:&RelationExtractor,gradients:&GradientsParams)->[bool;4] {
    [module_gradient_presence(&model.boundary_pair_scorer,gradients),module_gradient_presence(&model.fact_output_decider,gradients),
        module_gradient_presence(&model.duplicate_fact_detector,gradients),module_gradient_presence(&model.same_entity_linker,gradients)]
}

/// Counts are pooled over physical modes/microbatches before dividing; unknown and padded rows add no mass.
fn fact_output_supervision(known:usize,positive:usize,has_gradient_tensor:bool)->Value {
    debug_assert!(positive<=known);
    json!({"known":known,"positive":positive,
        "positive_rate":(known>0).then(||positive as f64/known as f64),"has_gradient_tensor":has_gradient_tensor})
}

fn is_true(value:&bool)->bool {*value}

fn fixed_validation_identity(native:&[ProductionExample],checked:&[ProductionExample])->Result<String,String> {
    Ok(dre_text::source::sha256_hex(&dre_text::source::sha256(&serde_json::to_vec(
        &native.iter().chain(checked).map(|example|&example.record).collect::<Vec<_>>()).map_err(|error|error.to_string())?)))
}


#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProductionOptions {
    pub prepared_root: PathBuf,
    pub checked_root: PathBuf,
    /// Execute the non-selection checked side report; the fixed validation cohort still includes its records.
    #[serde(skip_serializing_if="is_true")]
    pub checked_diagnostics:bool,
    pub tokenizer: PathBuf,
    pub output: PathBuf,
    pub steps: usize,
    pub phase1_steps: usize,
    pub warm_start_tokens: u64,
    pub phase1_consolidation_tokens: u64,
    pub phase2_consolidation_tokens: u64,
    /// Phase 1 stays finite; phase 2 runs until manual stop or a safety/error condition.
    #[serde(default,skip_serializing_if="std::ops::Not::not")]
    pub train_indefinitely:bool,
    pub warmup_steps: usize,
    pub batch_documents: usize,
    /// Nonpadding tokens per logical batch; zero retains document-count batching.
    pub batch_tokens: usize,
    /// Deliberate phase-2 reschedule, never an ordinary exact resume.
    pub phase2_restart: Option<Phase2Restart>,
    /// Recorded objective/policy cutover into an isolated experiment or named production run.
    pub experiment_start: Option<Phase2Restart>,
    /// Explicit same-policy conversion of an already-trained phase-2 checkpoint.
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub indefinite_continuation:Option<IndefiniteContinuationRequest>,
    /// Explicit token-indexed LR reset; only valid at an experiment_start boundary.
    #[serde(skip_serializing_if="Option::is_none")]
    pub experiment_learning_rate_restart: Option<LearningRateRestart>,
    /// Relocate into a new output while retaining the source token LR curve unchanged.
    #[serde(skip_serializing_if="std::ops::Not::not")]
    pub experiment_learning_rate_continue: bool,
    pub row_tokens: usize,
    pub row_slots: usize,
    pub max_padded_tokens: usize,
    pub max_padded_slots: usize,
    /// Phase-2 physical document limit; logical batches and every query remain unchanged.
    #[serde(skip_serializing_if="Option::is_none")]
    pub max_documents_per_microbatch: Option<usize>,
    /// Discard a nonfinite objective or phase-2 gradient set and recompute the identical batch once.
    #[serde(default,skip_serializing_if="std::ops::Not::not")]
    pub retry_nonfinite_gradient_once:bool,
    /// Execution tiling only: number of candidate queries per source-attention/head chunk.
    pub slot_chunk: usize,
    pub accumulation: usize,
    pub workers: usize,
    /// Native documents per shard; changes require a new recorded experiment_start.
    pub validation_per_shard: usize,
    pub eval_interval: usize,
    pub checkpoint_minutes: f64,
    /// When set, periodic snapshots use committed updates instead of elapsed minutes.
    #[serde(skip_serializing_if="Option::is_none")]
    pub checkpoint_steps: Option<usize>,
    pub seed: u64,
    pub precision: Precision,
    pub learning_rate: f64,
    pub memory_headroom_bytes: u64,
    /// A throughput trial writes its own complete resumable bundles, never the production ones.
    pub trial: bool,
    /// Isolate optimizer throughput from separately gated validation; forbidden for production.
    pub throughput_only: bool,
    /// Synchronized baseline-stage and phase-2 component profiles; synchronization changes fusion.
    pub profile_encoder: bool,
    /// Native strict extraction mode used to select deployable checkpoints.
    pub selection_mode: ExtractionMode,
    pub pointer_loss_weight: f64,
    pub mention_boundary_loss_weight: f64,
    /// Peak LR of the encoder group during joint phase-2 training.
    pub encoder_learning_rate: f64,
    pub source_queries: dre_relations::SourceQueryConfig,
    pub energy_rank_weight: f64,
    pub energy_rank_margin: f64,
    pub guidance: crate::config::GuidanceConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Phase2Restart {
    pub checkpoint: PathBuf,
    pub reason: String,
    pub remaining_tokens: u64,
    /// Fixed-step trial length; production uses the complete remaining token budget.
    #[serde(default)]
    pub trial_steps: Option<usize>,
}

#[derive(Debug,Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndefiniteContinuationRequest {
    pub checkpoint:PathBuf,
    pub reason:String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LearningRateRestart {
    pub peak_learning_rate: f64,
    pub warmup_tokens: u64,
}

impl LearningRateRestart {
    fn validate(&self,remaining_tokens:u64,floor:f64)->Result<(),String> {
        if !self.peak_learning_rate.is_finite() || self.peak_learning_rate<=0.0
            || self.peak_learning_rate<floor || self.warmup_tokens==0 || self.warmup_tokens>=remaining_tokens {
            return Err("LR restart needs a finite positive peak >= optimizer floor and 0 < warmup_tokens < remaining_tokens".into());
        }
        Ok(())
    }
}

impl Default for ProductionOptions {
    fn default() -> Self {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
        Self {
            prepared_root: home.join("data/dre/relations/prepared"),
            checked_root: home.join("data/dre/relations/llm_eval/checked"),
            checked_diagnostics:true,
            tokenizer: PathBuf::from("models/tokenizer/tokenizer.json"),
            output: PathBuf::from("runs/prod"), steps: 10000, phase1_steps: 6000,
            warmup_steps: 500, batch_documents: 16, row_tokens: 512, accumulation: 1,
            batch_tokens: 0, phase2_restart: None,
            experiment_start: None,
            train_indefinitely:false,indefinite_continuation:None,
            experiment_learning_rate_restart: None,
            experiment_learning_rate_continue: false,
            workers: 6, validation_per_shard: 8, eval_interval: 200,
            checkpoint_minutes: 15.0, seed: 20261015, precision: Precision::Fp32,
            checkpoint_steps: None,
            learning_rate: 2e-4, memory_headroom_bytes: MINIMUM_RESERVE_BYTES, trial: false, profile_encoder: false,
            throughput_only: false,
            row_slots: 512, max_padded_tokens: 8192, max_padded_slots: 2048,
            max_documents_per_microbatch: None,
            retry_nonfinite_gradient_once:false,
            slot_chunk: 64,
            pointer_loss_weight: 1.0,
            mention_boundary_loss_weight: 1.0, encoder_learning_rate: 1e-5,
            selection_mode: ExtractionMode::ProposedEntities,
            source_queries: dre_relations::SourceQueryConfig::new(),
            energy_rank_weight: 0.1, energy_rank_margin: 1.0,
            guidance: crate::config::GuidanceConfig::new(),
            warm_start_tokens: 500_000_000, phase1_consolidation_tokens: 100_000_000,
            phase2_consolidation_tokens: 100_000_000,
        }
    }
}

impl ProductionOptions {
    fn run_checked_diagnostics(&self,documents:usize)->bool {self.checked_diagnostics&&documents>0}

    fn restart_request(&self) -> Result<Option<(&'static str, &Phase2Restart)>, String> {
        if self.train_indefinitely && (self.trial||self.phase2_restart.is_some()||self.experiment_start.is_some()
            ||self.experiment_learning_rate_restart.is_some()||self.experiment_learning_rate_continue) {
            return Err("train_indefinitely excludes trials and finite restart/experiment learning-rate modes".into());
        }
        if let Some(request)=&self.indefinite_continuation {
            if !self.train_indefinitely||request.reason.trim().is_empty() {
                return Err("indefinite_continuation requires train_indefinitely and a nonempty reason".into());
            }
        }
        if self.max_documents_per_microbatch==Some(0) {
            return Err("max_documents_per_microbatch must be positive".into());
        }
        if self.experiment_learning_rate_continue
            && (self.experiment_start.is_none() || self.experiment_learning_rate_restart.is_some()) {
            return Err("LR continuation requires experiment_start and excludes an LR restart".into());
        }
        if let Some(schedule)=&self.experiment_learning_rate_restart {
            let request=self.experiment_start.as_ref().ok_or("LR restart requires experiment_start")?;
            schedule.validate(request.remaining_tokens,0.0)?;
        }
        match (&self.phase2_restart, &self.experiment_start) {
            (Some(_), Some(_)) => Err("phase2_restart and experiment_start are mutually exclusive".into()),
            (Some(request), None) => Ok(Some(("phase2_restart", request))),
            (None, Some(request)) => Ok(Some(("experiment_start", request))),
            (None, None) => Ok(None),
        }
    }

    fn validate_learning_rate_continuation(&self,state:&ResumeState,remaining_tokens:u64)->Result<(),String> {
        if !self.experiment_learning_rate_continue {return Ok(());}
        let change=state.schedule_changes.iter().rev().find(|change|!change.continue_learning_rate)
            .ok_or("LR continuation requires a saved token LR schedule")?;
        let schedule=change.token_learning_rate.as_ref().ok_or("LR continuation requires a saved token LR schedule")?;
        let end=schedule.start_consumed_tokens.checked_add(change.remaining_tokens)
            .ok_or("saved token LR endpoint overflows")?;
        if end.checked_sub(state.consumed_tokens)!=Some(remaining_tokens) {
            return Err("LR continuation token remainder differs from the saved schedule endpoint".into());
        }
        Ok(())
    }

    fn validate_document_cap_resume(&self,recorded:&Value)->Result<(),String> {
        let previous=recorded.get("max_documents_per_microbatch").cloned().map(serde_json::from_value::<Option<usize>>)
            .transpose().map_err(|error|error.to_string())?.flatten();
        if previous!=self.max_documents_per_microbatch {
            return Err("physical microbatch document limit changed without an explicit restart".into());
        }
        Ok(())
    }

    fn validate_validation_resume(&self,state:&ResumeState,experimenting:bool)->Result<(),String> {
        if self.validation_per_shard==0 {return Err("validation_per_shard must be positive".into());}
        if state.validation_per_shard!=self.validation_per_shard
            && !(experimenting&&self.experiment_start.is_some()) {
            return Err("validation_per_shard changed without a new recorded experiment_start".into());
        }
        Ok(())
    }

    fn checkpoint_due(&self, completed_steps: usize, elapsed_seconds: f64) -> bool {
        self.checkpoint_steps.map_or_else(
            || elapsed_seconds >= self.checkpoint_minutes * 60.0,
            |interval| completed_steps >= interval,
        )
    }

    fn loop_budget_allows(&self,state:&ResumeState)->bool {
        self.train_indefinitely||!self.trial||state.next_step<state.total_steps
    }

    fn loader_config(&self) -> LoaderConfig {
        LoaderConfig {
            prepared_root: self.prepared_root.clone(), checked_root: self.checked_root.clone(),
            tokenizer_config: self.tokenizer.clone(), max_tokens: dre_encoder::EncoderConfig::new().max_tokens,
            documents_per_batch: self.batch_documents, workers: self.workers, seed: self.seed,
            tokens_per_batch: self.batch_tokens,
            warm_start_tokens: self.warm_start_tokens,
            phase1_consolidation_tokens: self.phase1_consolidation_tokens,
            phase2_consolidation_tokens: self.phase2_consolidation_tokens,
            train_indefinitely:self.train_indefinitely,
            allocation_recovery: Some(self.output.join(super::production_recovery::JOURNAL_FILE)),
        }
    }

    fn packing_limits(&self, config: &RelationExtractorConfig) -> MicrobatchLimits {
        MicrobatchLimits {
            row_tokens: self.row_tokens, row_slots: self.row_slots,
            max_padded_tokens: self.max_padded_tokens, max_padded_slots: self.max_padded_slots,
            length_bucket: config.train.sampling.length_bucket, max_document_tokens: config.encoder.max_tokens,
        }
    }
}

/// Reject protected production destinations before cleanup or GPU initialization.
fn validate_experiment_output(options:&ProductionOptions)->Result<(),String> {
    if options.experiment_start.is_none() { return Ok(()); }
    let allowed=|path:&Path| {
        let parts=path.components().map(|part|part.as_os_str()).collect::<Vec<_>>();
        let experiments=parts.windows(2).any(|p|p==[std::ffi::OsStr::new("runs"),std::ffi::OsStr::new("exp")]);
        let named_production=parts.len()>=3 && parts[parts.len()-3]==std::ffi::OsStr::new("runs")
            && parts[parts.len()-2]==std::ffi::OsStr::new("prod")
            && path.file_name().and_then(|name|name.to_str()).is_some_and(|name|
                name!="latest" && name!="best" && !name.starts_with("preserved-") && !name.starts_with('.'));
        experiments || named_production
    };
    if options.output.components().any(|part|part==std::path::Component::ParentDir) {
        return Err("experiment_start output resolves outside runs/exp/ or a named runs/prod/ child".into());
    }
    if !allowed(&options.output) {
        return Err("experiment_start output must be under runs/exp/ or a named runs/prod/ child".into());
    }
    let ancestor=options.output.ancestors().find(|path|path.exists()).ok_or("output has no existing ancestor")?;
    let resolved=std::fs::canonicalize(ancestor).map_err(|e|e.to_string())?
        .join(options.output.strip_prefix(ancestor).map_err(|e|e.to_string())?);
    if !allowed(&resolved) {
        return Err("experiment_start output resolves outside runs/exp/ or a named runs/prod/ child".into());
    }
    std::fs::create_dir_all(&options.output).map_err(|e|e.to_string())?;
    let output=std::fs::canonicalize(&options.output).map_err(|e|e.to_string())?;
    if !allowed(&output) {
        return Err("experiment_start output resolves outside runs/exp/ or a named runs/prod/ child".into());
    }
    Ok(())
}

/// An explicit physical-only request changes one positive cap and no other serialized option.
fn physical_document_cap_change(recorded:&Value,current:&Value)->Option<(usize,usize)> {
    let recorded=recorded.as_object()?;
    let current=current.as_object()?;
    let key="max_documents_per_microbatch";
    let old=usize::try_from(recorded.get(key)?.as_u64()?).ok()?;
    let new=usize::try_from(current.get(key)?.as_u64()?).ok()?;
    if old==0||new==0||old==new||recorded.len()!=current.len()
        ||recorded.iter().any(|(name,value)|name!=key&&current.get(name)!=Some(value)) {
        return None;
    }
    Some((old,new))
}

/// Native indefinite resumes may change physical grouping without rewriting captured policy/history.
fn apply_indefinite_physical_document_cap_change(state:&mut ResumeState,current:&Value)->Option<(usize,usize)> {
    state.indefinite_continuation.as_ref()?;
    let (old,new)=physical_document_cap_change(&state.recorded_options,current)?;
    *state.recorded_options.get_mut("max_documents_per_microbatch")?=json!(new);
    Some((old,new))
}


/// Prefer a new explicit restart source. An identical recorded request resumes output/latest
/// even if its historical copied source has since been retired.
fn select_resume_checkpoint(options:&ProductionOptions)->Result<PathBuf,String> {
    let latest=options.output.join("latest");
    if let Some(request)=&options.indefinite_continuation {
        options.restart_request()?;
        if latest.is_dir() {
            let state=read_resume(&latest).map_err(|error|error.to_string())?;
            if state.indefinite_continuation.as_ref().and_then(|policy|policy.new_options.get("indefinite_continuation"))
                ==Some(&serde_json::to_value(request).map_err(|error|error.to_string())?) {
                return Ok(latest);
            }
            if state.indefinite_continuation.is_some() {
                return Err("output/latest already has an indefinite policy; resume its recorded request without replacing trained progress".into());
            }
            let source=std::fs::canonicalize(&request.checkpoint).map_err(|error|error.to_string())?;
            if source!=std::fs::canonicalize(&latest).map_err(|error|error.to_string())? {
                return Err("indefinite continuation must use current output/latest, not replace existing trained progress".into());
            }
            return Ok(latest);
        }
        return Err("indefinite continuation requires current output/latest".into());
    }
    let Some((key,restart))=options.restart_request()? else {return Ok(latest);};
    validate_experiment_output(options)?;
    if latest.is_dir() {
        let state=read_resume(&latest).map_err(|e|e.to_string())?;
        let requested=serde_json::to_value(restart).map_err(|e|e.to_string())?;
        if state.schedule_changes.last().and_then(|change|change.new_options.get(key))==Some(&requested) {
            return Ok(latest);
        }
    }
    if !restart.checkpoint.is_dir() {
        return Err(format!("explicit {key} checkpoint is not a directory: {}",restart.checkpoint.display()));
    }
    // load_bundle verifies all selected-source file checksums before restoring its weights/Adam.
    Ok(restart.checkpoint.clone())
}


/// The bundle has already verified its tokenizer; stored paths are relocatable metadata.
fn rebind_loader_tokenizer(state:&mut ResumeState,tokenizer:&Path)->Result<(),String> {
    let mut loader:LoaderState=serde_json::from_value(state.loader.clone()).map_err(|e|e.to_string())?;
    loader.config.tokenizer_config=tokenizer.to_owned();
    state.loader=serde_json::to_value(loader).map_err(|e|e.to_string())?;
    Ok(())
}

/// A previous best can compete only within the identical validation cohort.
fn restore_best_selection(state:&mut ResumeState,saved:&ResumeState)->Result<(),String> {
    if saved.validation_per_shard!=state.validation_per_shard || saved.validation_identity!=state.validation_identity {
        return Ok(());
    }
    if saved.selection_phase!=Some(2) || saved.selection_mode!=state.selection_mode {
        return Err("existing best has incompatible extraction selection phase or mode".into());
    }
    state.best_f1=match (state.best_f1,saved.best_f1) {
        (Some(a),Some(b))=>Some(a.max(b)),
        (a,b)=>a.or(b),
    };
    state.selection_phase=Some(2);
    Ok(())
}

/// Explicit continuation preserves training state; a copied/imported latest may move to a new output.
pub fn apply_indefinite_continuation(state:&mut ResumeState,config:&RelationExtractorConfig,
    options:&ProductionOptions)->Result<(),String> {
    options.restart_request()?;
    let request=options.indefinite_continuation.as_ref().ok_or("indefinite_continuation request required")?;
    if state.indefinite_continuation.is_some() {return Err("checkpoint is already indefinite; resume its recorded policy".into());}
    if !state.token_budget_schedule||state.phase()!=2 {
        return Err("indefinite continuation requires a trained production phase-2 checkpoint".into());
    }
    let current=serde_json::to_value(options).map_err(|error|error.to_string())?;
    let mut previous=state.recorded_options.clone();
    let mut comparable=current.clone();
    // Historical finite requests are provenance, not active requests at the new boundary.
    for value in [&mut previous,&mut comparable] {
        let object=value.as_object_mut().ok_or("indefinite continuation requires recorded production options")?;
        for key in ["train_indefinitely","indefinite_continuation","phase2_restart","experiment_start",
            "experiment_learning_rate_restart","experiment_learning_rate_continue","output"] {object.remove(key);}
    }
    if previous!=comparable {
        return Err("indefinite continuation may change only termination policy and output location, not training/data/validation options".into());
    }
    let mut loader:LoaderState=serde_json::from_value(state.loader.clone()).map_err(|error|error.to_string())?;
    loader.continue_indefinitely()?;
    loader.config.allocation_recovery=options.loader_config().allocation_recovery;
    let loader=serde_json::to_value(loader).map_err(|error|error.to_string())?;
    state.capture_indefinite_learning_rate(config,request.checkpoint.display().to_string(),request.reason.clone(),current)?;
    state.loader=loader;
    Ok(())
}

/// Recorded non-exact restore path. Preserve weights, Adam moments, RNG and phase-1 history.
pub fn apply_phase2_restart(state: &mut ResumeState, config: &RelationExtractorConfig,
    options: &ProductionOptions, old_options: Value) -> Result<(), String> {
    let (_,restart) = options.restart_request()?.ok_or("restart request required")?;
    options.validate_validation_resume(state,options.experiment_start.is_some())?;
    if options.experiment_start.is_some() {
        validate_experiment_output(options)?;
        let source = std::fs::canonicalize(&restart.checkpoint).map_err(|e|e.to_string())?;
        let output = std::fs::canonicalize(&options.output).map_err(|e|e.to_string())?;
        if source == output.join("latest") || source.parent() == Some(output.as_path()) {
            return Err("experiment_start requires a separate copied source bundle, not output/latest".into());
        }
    }
    if restart.reason.trim().is_empty() || restart.remaining_tokens == 0 || options.batch_tokens == 0
        || options.accumulation != 1 || restart.trial_steps == Some(0)
        || (!options.trial && restart.trial_steps.is_some()) {
        return Err("phase-2 restart needs a reason, positive token budget, accumulation=1 and valid trial length".into());
    }
    let mut loader: LoaderState = serde_json::from_value(state.loader.clone()).map_err(|e|e.to_string())?;
    if state.phase1_finished_at.is_none() {
        if loader.phase != 1 || loader.stage != 2 || !loader.pending.is_empty()
            || loader.stage_tokens < loader.config.phase1_consolidation_tokens {
            return Err("phase-2 restart requires a completed phase-1 checkpoint".into());
        }
    }
    let initial_learning_rate = state.learning_rate(&config.train.optimizer, state.next_step);
    options.validate_learning_rate_continuation(state,restart.remaining_tokens)?;
    if let Some(schedule)=&options.experiment_learning_rate_restart {
        if config.is_a5() {return Err("A5 keeps its recorded imported/new-parameter continuation learning rates".into());}
        if options.experiment_start.is_none() {return Err("LR restart requires experiment_start".into());}
        schedule.validate(restart.remaining_tokens,config.train.optimizer.learning_rate*config.train.optimizer.final_learning_rate_fraction)?;
    }
    let phase2_steps = usize::try_from(restart.remaining_tokens).map_err(|e|e.to_string())?.div_ceil(options.batch_tokens);
    let old_loader_config = loader.config.clone();
    let mut new_loader_config = options.loader_config();
    new_loader_config.tokenizer_config = old_loader_config.tokenizer_config.clone();
    let mut comparable = new_loader_config.clone();
    comparable.tokens_per_batch = old_loader_config.tokens_per_batch;
    comparable.allocation_recovery = old_loader_config.allocation_recovery.clone();
    if comparable != old_loader_config {
        return Err("phase-2 restart may change batching, not corpus, seed, workers or curriculum budgets".into());
    }
    let validation_changed=state.validation_per_shard!=options.validation_per_shard;
    let mut old_options=old_options;
    if validation_changed {
        old_options.as_object_mut().ok_or("restart source options must be an object")?
            .insert("validation_per_shard".into(),json!(state.validation_per_shard));
    }
    loader.config = new_loader_config;
    let delivered: u64 = loader.realized.strata.iter().filter(|(key,_)|key.starts_with("2/"))
        .map(|(_,count)|count.tokens).sum();
    loader.config.phase2_consolidation_tokens = if loader.phase == 2 { delivered } else { 0 }
        + restart.remaining_tokens;
    state.phase1_finished_at.get_or_insert(state.next_step);
    state.total_steps = state.next_step + restart.trial_steps.unwrap_or(phase2_steps);
    state.batch_tokens = options.batch_tokens;
    state.batch_documents = options.batch_documents;
    state.accumulation = options.accumulation;
    state.packing = options.packing_limits(config);
    state.token_budget_schedule = !options.trial;
    state.loader = serde_json::to_value(loader).map_err(|e|e.to_string())?;
    if options.experiment_start.is_some() {
        if validation_changed {
            state.validation_identity.clear();
            state.baseline_best_f1=None;
        }
        state.validation_per_shard=options.validation_per_shard;
        state.best_f1 = None;
        state.latest_f1 = None;
        state.selection_phase = None;
        state.selection_mode = options.selection_mode;
    }
    let new_options = serde_json::to_value(options).map_err(|e|e.to_string())?;
    state.schedule_changes.push(super::production_checkpoint::ScheduleChange {
        step:state.next_step, phase1_finished_at:state.phase1_finished_at.expect("validated"),
        reason:restart.reason.clone(),checkpoint:restart.checkpoint.display().to_string(),
        old_options,new_options:new_options.clone(),remaining_tokens:restart.remaining_tokens,
        phase2_steps,initial_learning_rate,
        continue_learning_rate:config.is_a5()||options.experiment_learning_rate_continue,
        token_learning_rate:options.experiment_learning_rate_restart.as_ref().map(|schedule|
            super::production_checkpoint::TokenLearningRateSchedule {
                start_consumed_tokens:state.consumed_tokens,peak_learning_rate:schedule.peak_learning_rate,
                warmup_tokens:schedule.warmup_tokens,a5_parameter_groups:None,
            }),
    });
    state.recorded_options = new_options;
    Ok(())
}

/// Cold checksum/ontology/count inventory is CPU-only and must precede timed GPU trials.
pub fn prepare_production_data(options: &ProductionOptions) -> Result<Value, String> {
    let started = Instant::now();
    let labels = Loader::discover(&options.loader_config())?;
    Ok(json!({"kind":"data_inventory","labels":labels.len(),"seconds":started.elapsed().as_secs_f64(),"prepared_root":options.prepared_root}))
}

fn loader_snapshot(loader: &Loader, bundled_tokenizer: &Path) -> Result<Value, String> {
    let mut snapshot = loader.snapshot();
    // Resume tokenization from the checkpoint's verified tokenizer, never a subsequently replaced model.
    snapshot.config.tokenizer_config = bundled_tokenizer.to_owned();
    serde_json::to_value(snapshot).map_err(|error| error.to_string())
}

struct ProductionBatch {
    inputs: BatchInputs,
    targets: RelationTargets,
    tokens: usize,
}

fn physical_input_data(examples:&[ProductionExample],physical:&PlannedMicrobatch,pad:u32,pad_document_axis:bool,device:&Device)->(Vec<i32>,BatchLayout,usize) {
    let placement=&physical.placement;
    let host=DocumentLayout::packed(placement.iter().map(|row|row.iter().map(|&index|examples[index].tokenized.len()).collect()).collect(),physical.tokens);
    let host=if pad_document_axis {
        let capacity=host.document_count().next_power_of_two();
        host.with_document_padding(capacity)
    } else {host};
    let mut ids=vec![pad as i32;placement.len()*physical.tokens];
    let mut used=0;
    for (row,indices) in placement.iter().enumerate() {
        let mut cursor=row*physical.tokens;
        for &index in indices {
            let example=&examples[index];
            for &id in example.tokenized.ids() {ids[cursor]=id as i32;cursor+=1;}
            used+=example.tokenized.len();
        }
    }
    (ids,BatchLayout::new(host,device),used)
}

fn make_batch(examples:&[ProductionExample],config:&RelationExtractorConfig,physical:&PlannedMicrobatch,pad:u32,device:&Device)->Result<ProductionBatch,String> {
    let placement = &physical.placement;
    let tokens = physical.tokens;
    let (ids,layout,used)=physical_input_data(examples,physical,pad,false,device);
    let mut documents = Vec::new();
    let mut pairs = Vec::new();
    let mut gold = Vec::new();
    for (row, indices) in placement.iter().enumerate() {
        let mut row_documents = Vec::new();
        let mut row_pairs = Vec::new();
        for (document, &index) in indices.iter().enumerate() {
            let example = &examples[index];
            row_documents.push(DocumentEntities { entities: example.entities.iter().map(|mentions| Entity::provided(mentions.clone())).collect() });
            row_pairs.push(example.candidate_pairs.clone());
            gold.extend(example.gold.iter().map(|g| GoldRelation { row, document, ..g.clone() }));
        }
        documents.push(row_documents);
        pairs.push(row_pairs);
    }
    let plan = SlotPlan::new(&layout.host, &documents, &Candidates::Supplied(pairs)).map_err(|error|error.to_string())?;
    let targets = RelationTargets::new(&plan, &gold, config.ontology.labels.len(), config.no_relation_label(), config.train.denoiser.no_relation_weight).map_err(|e| e.to_string())?;
    let slots = plan.tensors(device);
    let input_ids = Tensor::from_data(burn::tensor::TensorData::new(ids.clone(), [placement.len(), tokens]), device);
    Ok(ProductionBatch { inputs: BatchInputs { layout,input_ids,host_ids:ids,plan,slots },targets,tokens:used })
}

fn supervision_mass(candidates:&[(usize,usize)],gold:&[GoldRelation],no_relation:usize,negative_weight:f32)->f64 {
    let positive=gold.iter().filter(|relation|relation.label!=no_relation)
        .map(|relation|(relation.subject,relation.object)).collect::<HashSet<_>>();
    candidates.iter().map(|pair|if positive.contains(pair) {1.0} else {f64::from(negative_weight)}).sum()
}

fn physical_plans(examples: &[ProductionExample], limits: &MicrobatchLimits) -> Result<Vec<PlannedMicrobatch>, String> {
    let lengths: Vec<_> = examples.iter().map(|example| example.tokenized.len()).collect();
    let candidates: Vec<_> = examples.iter().map(|example| example.candidate_pairs.len()).collect();
    plan_microbatches(&lengths, &candidates, limits)
}

fn encode_observed(
    encoder: &dre_encoder::Encoder, ids: &Tensor<2, Int>, layout: &BatchLayout,
    config: &RelationExtractorConfig, device: &Device, profile: bool,
) -> Result<(dre_encoder::EncoderOutput, Option<Value>), String> {
    if !profile { return Ok((encoder.forward(ids, layout), None)); }
    device.sync().map_err(|error| format!("profile sync: {error:?}"))?;
    let mut previous = Instant::now();
    let mut stages = Vec::with_capacity(17);
    let encoded = encoder.forward_observed(ids, layout, |stage, _| {
        device.sync().expect("encoder stage profile sync");
        let seconds = previous.elapsed().as_secs_f64();
        let operator = if stage == 0 { json!("embedding_and_stream_init") } else { json!(&config.encoder.backbone.schedule[stage-1]) };
        stages.push(json!({"stage":stage,"operator":operator,"seconds":seconds}));
        previous = Instant::now();
    });
    device.sync().map_err(|error| format!("profile readout sync: {error:?}"))?;
    stages.push(json!({"stage":"final_readout","seconds":previous.elapsed().as_secs_f64()}));
    Ok((encoded, Some(json!({"rows":layout.host.batch(),"tokens_per_row":layout.host.tokens(),"precision":config.encoder.precision,"mixer_policy":config.mixer_policy,"stages":stages,"semantics":"synchronized_forward_only; excludes_backward; synchronization_changes_fusion"}))))
}


fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f32> { tensor.into_data().try_to_vec_as::<f32>().expect("float tensor") }

fn label_set_counts(predicted: usize, gold: &[usize], no_relation: usize) -> [u64; 3] {
    let positives = gold.iter().filter(|&&label| label != no_relation).count() as u64;
    let hit = u64::from(predicted != no_relation && gold.contains(&predicted));
    [hit, u64::from(predicted != no_relation) - hit, positives - hit]
}

fn baseline_validation(model: &RelationExtractor, config: &RelationExtractorConfig, examples: &[ProductionExample], limits: &MicrobatchLimits, pad: u32, device: &Device) -> Result<Value, String> {
    let mut slices: BTreeMap<(&str, &str, &str), [u64; 3]> = BTreeMap::new();
    let mut overall = [0u64; 3];
    let labels = config.ontology.labels.len();
    let nr = config.no_relation_label();
    let plans = physical_plans(examples, limits)?;
    for physical in &plans {
        if physical.slots_per_row == 0 { continue; } // Unknown-only diagnostics are not negative supervision.
        let batch = make_batch(examples, config, physical, pad, device)?;
        let i = &batch.inputs;
        let encoded = model.encode(&i.input_ids, &i.layout);
        let domains=crate::schema_domain::example_relation_domains(config,&i.plan,examples,&physical.placement,device)?;
        let predictions: Vec<usize> =
            host(domains.mask_logits(model.baseline_logits(&encoded, &i.layout, &i.slots, config.train.slot_chunk))).chunks(labels)
                .map(|scores| scores.iter().enumerate().max_by(|a,b| a.1.total_cmp(b.1)).unwrap().0).collect();
        for (row, slots) in i.plan.rows().iter().enumerate() {
            for (k, slot) in slots.iter().enumerate() {
                let flat = row * i.plan.slots_per_row() + k;
                let gold = batch.targets.labels(flat);
                let counts = label_set_counts(predictions[flat], gold, nr);
                let example = &examples[physical.placement[row][slot.document]];
                let key = (example.record.source.as_str(), example.record.language.as_str(), example.record.split.as_str());
                let slice = slices.entry(key).or_default();
                for j in 0..3 { overall[j] += counts[j]; slice[j] += counts[j]; }
            }
        }
    }
    let f1 = |c: [u64; 3]| { let den = 2*c[0]+c[1]+c[2]; if den == 0 {0.0} else {2.0*c[0] as f64/den as f64} };
    Ok(json!({"f1":f1(overall),"counts":overall,"slices":slices.iter().map(|(&(source,language,split),&v)|
        (format!("{source}/{language}/{split}"),json!({"counts":v,"f1":f1(v)}))).collect::<BTreeMap<_,_>>(),
        "documents":examples.len(),"semantics":"single_prediction_gold_label_set; unknown_pairs_not_scored; native_ontologies_separate"}))
}



fn validation(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],phase:u8,
    limits:&MicrobatchLimits,pad:u32,device:&Device,tokenizer:&TokenizerFiles,selection_mode:ExtractionMode,
    diagnostics:bool)->Result<Value,String> {
    if phase==1 {return baseline_validation(model,config,examples,limits,pad,device);}
    let tokenizer=dre_text::SentencePieceTokenizer::from_model_bytes(&tokenizer.model_bytes).map_err(|error|error.to_string())?;
    if diagnostics {
        crate::eval::production_validation::extraction_diagnostics(model,config,examples,tokenizer,selection_mode,device)
    } else {
        crate::eval::production_validation::extraction_validation(model,config,examples,tokenizer,selection_mode,device)
    }
}


pub(super) fn seed(base: u64, step: usize, micro: usize) -> u64 {
    let mut x = base ^ (step as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ (micro as u64).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}



fn update_cuda_memory_metrics(metrics: &mut Value) {
    #[cfg(feature = "cuda")]
    {
        let usage = burn::cubecl::cuda::cuda_memory_usage();
        for (key, value) in [
            ("cuda_pool_current_bytes", usage.committed_bytes),
            ("cuda_pool_peak_bytes", usage.peak_committed_bytes),
            ("cuda_reserved_current_bytes", usage.reserved_bytes),
            ("cuda_reserved_peak_bytes", usage.peak_reserved_bytes),
        ] {
            if let Some(slot) = metrics.get_mut(key) { *slot = json!(value); }
            else { metrics[key] = json!(value); }
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = metrics;
}
fn gpu_metrics() -> Value {
    let result = std::process::Command::new("nvidia-smi").args(["--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]).output();
    let mut metrics = match result {
        Ok(output) if output.status.success() => {
            let text = String::from_utf8_lossy(&output.stdout);
            let values: Vec<Option<f64>> = text.lines().next().unwrap_or("").split(',').map(|v| v.trim().parse().ok()).collect();
            json!({"utilization_percent":values.first().copied().flatten(),"used_mib":values.get(1).copied().flatten(),"total_mib":values.get(2).copied().flatten(),"mem_available_bytes":memory_available()})
        }
        _ => json!({"utilization_percent":null,"used_mib":null,"total_mib":null,"mem_available_bytes":memory_available()}),
    };
    update_cuda_memory_metrics(&mut metrics);
    #[cfg(feature = "cuda")]
    {
        use burn::cubecl::MemoryScope;
        let report_started = Instant::now();
        let report = burn::cubecl::Device::from(burn::cubecl::cuda::CudaDevice::default()).client()
            .memory_report(MemoryScope::Device);
        let usage = report.usage();
        metrics["cuda_live_snapshot_bytes"] = json!(usage.bytes_in_use);
        metrics["cuda_live_padding_snapshot_bytes"] = json!(usage.bytes_padding);
        metrics["cuda_runtime_pool_reserved_snapshot_bytes"] = json!(usage.bytes_reserved);
        metrics["cuda_runtime_report_streams"] = json!(report.streams.len());
        metrics["cuda_live_report_seconds"] = json!(report_started.elapsed().as_secs_f64());
        metrics["cuda_live_snapshot_unix_time"] = json!(SystemTime::now().duration_since(UNIX_EPOCH).expect("wall clock").as_secs_f64());
        metrics["cuda_live_snapshot_semantics"] = json!("host allocator report across device streams, sampled with30s GPU telemetry; not peak live activation memory");
        metrics["cuda_memory_semantics"] = json!("process CUDA backing pages including retained CubeCL pool; excludes context/driver/pinned CPU; reserved includes in-flight requests");
    }
    metrics
}

fn log(file: &mut File, mut value: Value) -> Result<(), String> {
    value["unix_time"] = json!(SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?.as_secs_f64());
    writeln!(file, "{value}").and_then(|_| file.flush()).map_err(|e| e.to_string())
}

pub fn production_train(options: &ProductionOptions) -> Result<(), String> {
    production_train_with_device(options,gpu_device)
}

fn production_train_with_device(options:&ProductionOptions,make_device:impl FnOnce()->Device)->Result<(),String> {
    let startup_profile=profile::begin("startup",profile::Context::default());
    options.restart_request()?;
    if options.throughput_only && !options.trial {
        return Err("throughput_only is restricted to explicitly marked trials".into());
    }
    if options.steps == 0 || options.phase1_steps == 0 || options.phase1_steps >= options.steps || options.batch_documents == 0 || options.accumulation == 0 || options.workers == 0 || options.validation_per_shard == 0 || options.eval_interval == 0 || options.row_slots == 0 || options.max_padded_tokens == 0 || options.max_padded_slots == 0 || !options.checkpoint_minutes.is_finite() || options.checkpoint_minutes <= 0.0 || !options.learning_rate.is_finite() || options.learning_rate <= 0.0 || options.memory_headroom_bytes < MINIMUM_RESERVE_BYTES {
        return Err("invalid production schedule/batch/worker/evaluation options".into());
    }
    if options.slot_chunk == 0 { return Err("slot_chunk must be positive".into()); }
    if options.checkpoint_steps == Some(0) { return Err("checkpoint_steps must be positive".into()); }
    options.source_queries.validate()?;
    if !options.encoder_learning_rate.is_finite() || options.encoder_learning_rate<=0.0
        || !options.mention_boundary_loss_weight.is_finite() || options.mention_boundary_loss_weight<0.0 {
        return Err("invalid encoder rate or mention loss weight".into());
    }
    let encoder_limit = dre_encoder::EncoderConfig::new().max_tokens;
    if options.row_tokens == 0 || options.row_tokens > encoder_limit {
        return Err(format!("row_tokens must be in 1..={encoder_limit}"));
    }
    let latest=select_resume_checkpoint(&options)?;
    cleanup_incomplete_bundles(&options.output).map_err(|e| e.to_string())?;
    STOP.store(false, Ordering::Relaxed);
    let memory_guard = MemoryGuard::start(options.memory_headroom_bytes, &STOP)?;
    unsafe { signal(15, stop); signal(2, stop); }
    let plain=make_device();
    let device=plain.clone().autodiff();
    let mut rescheduled = false;
    let mut recovery_policy_changed=false;
    let mut checked_diagnostics_changed=false;
    let mut evaluation_interval_changed=false;
    let mut converted_indefinite=false;
    let mut physical_document_cap_changed=None;
    let bundled_tokenizer = options.output.join("latest").join(TOKENIZER_CONFIG_FILE);
    let mut loader_config = options.loader_config();
    if latest.exists() { loader_config.tokenizer_config = latest.join(TOKENIZER_CONFIG_FILE); }
    let model_profile=profile::begin("startup_model_load",profile::Context::default());
    let (config, mut model, tokenizer_files, tokenizer, mut state) = if latest.exists() {
        let source_config:Value=serde_json::from_slice(&std::fs::read(latest.join(super::checkpoint_bundle::CONFIG_FILE))
            .map_err(|error|error.to_string())?).map_err(|error|error.to_string())?;
        let native=source_config["model"]==crate::config::A5_MODEL
            ||options.trial&&source_config["model"]==crate::config::DIAGNOSTIC_MODEL;
        if !native {
            return Err("native resume requires the current Kron-HOLA v10 policy (or a trial diagnostic bundle); prepare native v9 with explicit --import-v9 into a new output".into());
        }
        let mut bundle=load_bundle(&latest,&device).map_err(|error|error.to_string())?;
        let mut state=read_resume(&latest).map_err(|error|error.to_string())?;
        rebind_loader_tokenizer(&mut state,&loader_config.tokenizer_config)?;
        let current_options = serde_json::to_value(options).map_err(|e|e.to_string())?;
        converted_indefinite=options.indefinite_continuation.is_some()&&state.indefinite_continuation.is_none();
        if converted_indefinite {apply_indefinite_continuation(&mut state,&bundle.config,options)?;}
        physical_document_cap_changed=apply_indefinite_physical_document_cap_change(&mut state,&current_options);
        let recorded_indefinite=state.recorded_options.get("train_indefinitely").and_then(Value::as_bool).unwrap_or(false);
        if recorded_indefinite!=options.train_indefinitely
            ||state.indefinite_continuation.is_some()&&!options.train_indefinitely {
            return Err("indefinite termination policy changed without an explicit indefinite_continuation".into());
        }
        let request_key = options.restart_request()?.map(|(key,_)|key);
        rescheduled = request_key.is_some_and(|key|state.schedule_changes.last()
            .is_none_or(|change|change.new_options[key] != current_options[key]));
        let experimenting = rescheduled && options.experiment_start.is_some();
        if !rescheduled {
            options.validate_document_cap_resume(&state.recorded_options)?;
            recovery_policy_changed=state.enable_nonfinite_gradient_recovery(&current_options)?;
            checked_diagnostics_changed=state.disable_checked_diagnostics(&current_options)?;
            evaluation_interval_changed=state.extend_evaluation_interval(&current_options)?;
        }
        if state.token_budget_schedule == options.trial && !rescheduled {
            return Err("resume schedule termination policy differs from checkpoint".into());
        }
        let mut comparable_guidance = options.guidance.clone();
        if rescheduled {
            // Explicitly recorded restarts may change only the visible CPU projection work limits.
            comparable_guidance.max_component_slots = bundle.config.guidance.max_component_slots;
            comparable_guidance.max_assignments = bundle.config.guidance.max_assignments;
            comparable_guidance.max_total_assignments = bundle.config.guidance.max_total_assignments;
        }
        if serde_json::to_value(&bundle.config.guidance).map_err(|e|e.to_string())?
            != serde_json::to_value(&comparable_guidance).map_err(|e|e.to_string())? {
            return Err("resume guidance options differ from checkpoint".into());
        }
        options.validate_validation_resume(&state,experimenting)?;
        if (!experimenting && state.selection_mode != options.selection_mode)
            || bundle.config.train.pointer_loss_weight != options.pointer_loss_weight
            || bundle.config.train.mention_boundary_loss_weight!=options.mention_boundary_loss_weight
            || bundle.config.train.energy_rank_weight != options.energy_rank_weight
            || bundle.config.train.energy_rank_margin != options.energy_rank_margin {
            return Err("resume feature-training or validation options differ from checkpoint".into());
        }
        if !experimenting && serde_json::to_value(&bundle.config.denoiser.source_queries).map_err(|error|error.to_string())?
            !=serde_json::to_value(&options.source_queries).map_err(|error|error.to_string())? {
            return Err("source query formula changed without experiment_start".into());
        }
        if !experimenting && state.recorded_options.get("encoder_learning_rate").and_then(Value::as_f64)
            .is_some_and(|rate|rate!=options.encoder_learning_rate) {
            return Err("encoder learning rate changed without experiment_start".into());
        }
        if state.phase1_steps != options.phase1_steps || state.rng_seed != options.seed
            || bundle.config.encoder.precision != options.precision
            || bundle.config.train.optimizer.learning_rate != options.learning_rate
            || bundle.config.train.optimizer.warmup_steps != options.warmup_steps {
            return Err("resume options differ from saved phase-1 history, RNG or optimizer".into());
        }
        if rescheduled {
            let old_options = if state.recorded_options.is_null() {
                let path = latest.parent().ok_or("checkpoint parent missing")?.join("metrics.jsonl");
                std::fs::read_to_string(path).map_err(|e|e.to_string())?.lines()
                    .filter_map(|line|serde_json::from_str::<Value>(line).ok())
                    .filter(|row|row["kind"] == "start").filter_map(|row|row.get("options").cloned()).last()
                    .ok_or("legacy checkpoint lacks recorded start options")?
            } else { state.recorded_options.clone() };
            apply_phase2_restart(&mut state, &bundle.config, options, old_options)?;
            bundle.config.denoiser.source_queries=options.source_queries.clone();
            bundle.config.train.slot_chunk = options.slot_chunk;
            bundle.config.denoiser.slot_chunk = options.slot_chunk;
            bundle.config.guidance = options.guidance.clone();
            bundle.config.train.mention_boundary_loss_weight=options.mention_boundary_loss_weight;
        } else if (state.schedule_changes.is_empty() && state.total_steps != options.steps)
            || ((!state.schedule_changes.is_empty()||state.indefinite_continuation.is_some()) && state.recorded_options != current_options)
            || state.accumulation != options.accumulation || state.batch_documents != options.batch_documents
            || state.batch_tokens != options.batch_tokens || state.packing != options.packing_limits(&bundle.config)
            || bundle.config.train.slot_chunk != options.slot_chunk {
            return Err("resume options differ from saved schedule, RNG, precision or batch layout".into());
        }
        (bundle.config, bundle.model, bundle.tokenizer_files, bundle.tokenizer, state)
    } else {
        let (files, tokenizer) = TokenizerFiles::read(&options.tokenizer).map_err(|e| e.to_string())?;
        if !options.trial && tokenizer.vocab_size() != 131072 { return Err("production requires the 131072-piece tokenizer; fixture models only allowed for explicitly marked trials".into()); }
        let labels = Loader::discover(&loader_config)?;
        let ontology = OntologyConfig::new(labels, "NO_RELATION".into()).with_version("prepared-native-v1".into());
        let text = TextConfig::new(files.model_file_name(), tokenizer.model_sha256_hex(), tokenizer.vocab_size());
        let mut config = RelationExtractorConfig::for_tokenizer(text, ontology);
        config.encoder = config.encoder.with_precision(options.precision);
        config.pairs = config.pairs.with_precision(options.precision);
        config.baseline = config.baseline.with_precision(options.precision);
        config.denoiser = config.denoiser.with_precision(options.precision);
        config.train.slot_chunk = options.slot_chunk;
        config.denoiser.slot_chunk = options.slot_chunk;
        config.train.optimizer.learning_rate = options.learning_rate;
        config.train.optimizer.warmup_steps = options.warmup_steps;
        config.train.pointer_loss_weight = options.pointer_loss_weight;
        config.train.mention_boundary_loss_weight=options.mention_boundary_loss_weight;
        config.denoiser.source_queries=options.source_queries.clone();
        config.train.energy_rank_weight = options.energy_rank_weight;
        config.train.energy_rank_margin = options.energy_rank_margin;
        config.guidance = options.guidance.clone();
        config.train.max_document_tokens = encoder_limit;
        config.train.packed_row_tokens = encoder_limit;
        config.train.model_seed = options.seed;
        config.train.sampling_seed = options.seed;
        config.train.precision = format!("{:?}; FP32 master parameters, AdamW state and sensitive reductions", options.precision);
        device.seed(options.seed);
        let model = config.init(&device).map_err(|e| e.to_string())?;
        model.visit(&mut InitializeParameters);
        let state=ResumeState {version:5,next_step:0,total_steps:options.steps,phase1_steps:options.phase1_steps,
            phase1_finished_at:None,elapsed_seconds:0.0,consumed_tokens:0,rng_seed:options.seed,accumulation:options.accumulation,
            batch_documents:options.batch_documents,packing:options.packing_limits(&config),packing_policy:PACKING_POLICY.into(),
            best_f1:None,baseline_best_f1:None,selection_phase:None,selection_mode:options.selection_mode,latest_f1:None,loader:Value::Null,
            validation_identity:String::new(),validation_per_shard:options.validation_per_shard,token_budget_schedule:!options.trial,
            nonfinite_gradient_retries:0,nonfinite_gradient_failures:0,nonfinite_gradient_batch:None,
            nonfinite_gradient_recovery_changes:vec![],
            excluded_nonfinite_batches:vec![],
            indefinite_continuation:None,
            batch_tokens:options.batch_tokens,schedule_changes:vec![],recorded_options:serde_json::to_value(options).map_err(|error|error.to_string())?};
        (config, model, files, tokenizer, state)
    };
    profile::finish(model_profile,|buffers|buffers.parameters(&model));
    config.validate().map_err(|e| e.to_string())?;
    if !options.trial&&!config.is_a5() {
        return Err("production training requires the native v6 A5 Codpula architecture; diagnostic layouts are trial-only".into());
    }
    state.validate_a5_learning_rate(&config)?;
    state.validate_indefinite_learning_rate(&config)?;
    if !state.schedule_changes.is_empty() {
        let saved_loader: LoaderState = serde_json::from_value(state.loader.clone()).map_err(|e|e.to_string())?;
        loader_config.phase2_consolidation_tokens = saved_loader.config.phase2_consolidation_tokens;
    }
    let limits = options.packing_limits(&config);
    let loader_profile=profile::begin("startup_loader_and_validation",profile::Context::default());
    let mut loader = if state.loader.is_null() { Loader::new(loader_config.clone(), &config.ontology)? } else {
        Loader::restore(loader_config.clone(), &config.ontology, serde_json::from_value::<LoaderState>(state.loader.clone()).map_err(|e| e.to_string())?)?
    };
    let allocation_recovery = super::production_recovery::AllocationRecovery::install(
        options.output.join(super::production_recovery::JOURNAL_FILE), loader.allocation_recovery().clone());
    let validation_set = fixed_validation(&loader_config, &config.ontology, options.validation_per_shard)?;
    let validation_skips = validation_set.skipped;
    let (mut heldout, mut checked): (Vec<_>, Vec<_>) = validation_set.examples.into_iter().partition(|example| example.record.split == "validation");
    if heldout.is_empty() { return Err("no native validation documents".into()); }
    let order = |example: &ProductionExample| (example.tokenized.len() / 32, example.candidate_pairs.len() / 32);
    heldout.sort_by_key(order);
    checked.sort_by_key(order);
    let identity=fixed_validation_identity(&heldout,&checked)?;
    if !state.validation_identity.is_empty() && state.validation_identity != identity { return Err("fixed validation subset changed since checkpoint".into()); }
    state.validation_identity = identity;
    let pad = tokenizer.special_id("<pad>").ok_or("tokenizer has no <pad> token")?;
    profile::finish_host(loader_profile);
    let restore_profile=profile::begin("startup_optimizer_restore",profile::Context::default());
    let mut optimizer = production_optimizer(&config.train.optimizer);
    if latest.exists() {
        optimizer=optimizer.load(latest.join(OPTIMIZER_FILE)).map_err(|error|format!("optimizer load: {error:?}"))?;
    }
    profile::finish_host(restore_profile);
    let mut pair_training_phase=if state.phase1_finished_at.is_none() {1} else {2};
    model.pairs=pair_parameters_for_phase(model.pairs,pair_training_phase);
    if options.output.join("best").exists() {
        let saved = read_resume(&options.output.join("best")).map_err(|e| e.to_string())?;
        restore_best_selection(&mut state,&saved)?;
    }
    std::fs::create_dir_all(&options.output).map_err(|e| e.to_string())?;
    let run=std::fs::canonicalize(&options.output).map_err(|error|error.to_string())?;
    let mut metrics = OpenOptions::new().create(true).append(true).open(options.output.join("metrics.jsonl")).map_err(|e| e.to_string())?;
    log(&mut metrics,json!({"kind":"start","resume_step":state.next_step,"precision":config.train.precision,"options":options,"validation_identity":state.validation_identity,"validation_skipped":validation_skips,"native_validation_documents":heldout.len(),"checked_diagnostic_documents":checked.len(),
        "termination_policy":if options.train_indefinitely {"indefinite_manual_stop_or_safety_error"} else {"finite"},
        "planned_endpoint":if options.train_indefinitely {Value::Null} else {json!({"steps":state.total_steps,"phase2_tokens":loader_config.phase2_consolidation_tokens})},
        "indefinite_continuation":state.indefinite_continuation,
        "packing_policy":PACKING_POLICY,"phase2_execution":{"batch_power_of_two":true,"document_power_of_two":true,"token_multiple":256,
            "query_minimum":64,"query_power_of_two":true,"query_axis_scope":if config.is_a5() {"source_rounds_1_3"} else {"all_refinement_rounds"},
            "pair_execution":if config.is_a5() {"one_chain_per_nonempty_source_row"} else {"physical_mode"},
            "pair_slot_granule":config.is_a5().then_some(dre_relations::PAIR_SLOT_GRANULE),
            "byte_class_minimum":32,"byte_class_power_of_two":true,"maximum_mode_chains":(!config.is_a5()).then_some(2),
            "loss_reduction":"per_document","loss_execution":if config.is_a5() {"source_physical_batch_pairs_per_source_row"} else {"physical_mode"},
            "boundary_records_per_chunk":SOURCE_BOUNDARY_LOSS_CHUNK,"query_counts":"actual_document_tokens","pair_parameters":"frozen_with_input_gradients"}}))?;
    if recovery_policy_changed {
        log(&mut metrics,json!({"kind":"nonfinite_gradient_recovery_enabled",
            "change":state.nonfinite_gradient_recovery_changes.last(),"step":state.next_step,
            "optimizer":"preserved","loader":"preserved","learning_rate":"preserved"}))?;
    }
    if checked_diagnostics_changed {
        log(&mut metrics,json!({"kind":"checked_diagnostics_disabled","step":state.next_step,
            "previous_enabled":true,"enabled":false,"checked_diagnostic_documents":checked.len(),
            "native_validation_documents":heldout.len(),"validation_identity":state.validation_identity,
            "selection_mode":state.selection_mode,"optimizer":"preserved","loader":"preserved","learning_rate":"preserved"}))?;
    }
    if evaluation_interval_changed {
        log(&mut metrics,json!({"kind":"evaluation_interval_changed","step":state.next_step,
            "previous_interval":50,"interval":options.eval_interval,"cadence":"global_optimizer_step_modulus",
            "validation_identity":state.validation_identity,"native_validation_documents":heldout.len(),
            "checked_diagnostics":options.checked_diagnostics,"selection_mode":state.selection_mode,
            "optimizer":"preserved","loader":"preserved","learning_rate":"preserved"}))?;
    }
    if converted_indefinite||rescheduled||recovery_policy_changed||checked_diagnostics_changed||evaluation_interval_changed
        ||physical_document_cap_changed.is_some() {
        if converted_indefinite {log(&mut metrics,json!({"kind":"indefinite_continuation","change":state.indefinite_continuation}))?;}
        if rescheduled {log(&mut metrics,json!({"kind":"schedule_change","change":state.schedule_changes.last()}))?;}
        let checkpoint_profile=profile::begin("startup_checkpoint",profile::Context::default());
        save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state,None).map_err(|e|e.to_string())?;
        profile::finish_host(checkpoint_profile);
        if let Some((old_cap,new_cap))=physical_document_cap_changed {
            log(&mut metrics,json!({"kind":"physical_document_cap_changed","step":state.next_step,
                "old_cap":old_cap,"new_cap":new_cap}))?;
        }
    }
    let run_started = Instant::now();
    let previous_elapsed = state.elapsed_seconds;
    let mut last_checkpoint = Instant::now();
    let mut checkpoint_step = state.next_step;
    let mut last_gpu = Instant::now();
    let mut telemetry = gpu_metrics();
    let no_tables = HashSet::new();
    // Every validation route shares the same narrow, durable failure capture.
    macro_rules! validation_with_failure_capture {
        ($examples:expr,$phase:expr) => {validation_with_failure_capture!($examples,$phase,false)};
        ($examples:expr,$phase:expr,checked) => {validation_with_failure_capture!($examples,$phase,true)};
        ($examples:expr,$phase:expr,$diagnostics:expr) => {
            validation(&model.valid(),&config,$examples,$phase,&limits,pad,&plain,&tokenizer_files,state.selection_mode,$diagnostics)
                .map_err(|error|gradient_diagnostics::capture_invalid_probability(error,|reason| {
                    state.loader=loader_snapshot(&loader,&bundled_tokenizer)?;
                    state.elapsed_seconds=previous_elapsed+run_started.elapsed().as_secs_f64();
                    let root=gradient_diagnostics::invalid_probability_snapshot_root(&options.output,state.next_step);
                    save_production_bundle(&root,"latest",&model,&config,&tokenizer_files,&optimizer,&state,None)
                        .map_err(|error|error.to_string())?;
                    save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state,None)
                        .map_err(|error|error.to_string())?;
                    let snapshot=root.join("latest");
                    log(&mut metrics,json!({"kind":"invalid_probability_output","step":state.next_step,
                        "error":reason,"checkpoint":snapshot,"native_latest":options.output.join("latest"),
                        "loader_position":"current post-step","optimizer":"current exact evaluation state",
                        "validation_document_workers":crate::eval::production_validation::validation_document_workers().ok(),
                        "nonfinite_gradient_retries":state.nonfinite_gradient_retries,
                        "nonfinite_gradient_failures":state.nonfinite_gradient_failures,"action":"stop without replay"}))?;
                    Ok(snapshot)
                }))
        };
    }
    if !latest.exists() && !options.throughput_only {
        plain.seed(seed(state.rng_seed, 0, usize::MAX));
        let evaluated = Instant::now();
        let report = validation_with_failure_capture!(&heldout,1)?;
        let f1 = report["f1"].as_f64().expect("validation F1");
        state.record_selection(1,f1);
        state.loader = loader_snapshot(&loader, &bundled_tokenizer)?;
        state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
        log(&mut metrics, json!({"kind":"eval","step":0,"phase":1,"seconds":evaluated.elapsed().as_secs_f64(),"metrics":report,"f1":f1,
            "model_identity":config.model,"output_policy":config.learned_output_policy,"run":run,
            "nonfinite_gradient_retries":state.nonfinite_gradient_retries,"nonfinite_gradient_failures":state.nonfinite_gradient_failures}))?;
        save_production_bundle(&options.output, "latest", &model, &config, &tokenizer_files, &optimizer, &state, None).map_err(|e| e.to_string())?;
        log(&mut metrics, json!({"kind":"checkpoint","bundle":"latest","step":0}))?;
        last_checkpoint = Instant::now();
    }
    let mut exhausted = false;
    let mut gradient_diagnostics = gradient_diagnostics::GradientDiagnostics::new(&options.output,state.next_step)?;
    profile::finish_host(startup_profile);
    while options.loop_budget_allows(&state) && !STOP.load(Ordering::Relaxed) {
        let step = state.next_step;
        if options.trial && step >= state.phase1_steps && state.phase1_finished_at.is_none() {
            state.phase1_finished_at = Some(step);
        }
        let phase = if state.phase1_finished_at.is_none() {1} else {2};
        if options.train_indefinitely&&phase==2&&state.indefinite_continuation.is_none() {
            state.capture_indefinite_learning_rate(&config,options.output.join("latest").display().to_string(),
                "phase-2 indefinite policy selected at run creation".into(),serde_json::to_value(options).map_err(|error|error.to_string())?)?;
            state.loader=loader_snapshot(&loader,&bundled_tokenizer)?;
            state.elapsed_seconds=previous_elapsed+run_started.elapsed().as_secs_f64();
            save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state,None)
                .map_err(|error|error.to_string())?;
            log(&mut metrics,json!({"kind":"indefinite_continuation","change":state.indefinite_continuation}))?;
        }
        if phase!=pair_training_phase {
            model.pairs=pair_parameters_for_phase(model.pairs,phase);
            pair_training_phase=phase;
        }
        let started = Instant::now();
        let step_context=profile::Context {step:Some(step),..Default::default()};
        let step_profile=profile::begin("update",step_context);
        let load_profile=profile::begin("loader",step_context);
        let load_started = Instant::now();
        let mut diagnostic_loader_before = (phase==2||options.retry_nonfinite_gradient_once).then(||loader.snapshot());
        let mut examples = Vec::with_capacity(options.batch_documents * options.accumulation);
        let mut logical_batches = 0usize;
        for _ in 0..options.accumulation {
            let logical = loader.next_batch(phase)?;
            if logical.is_empty() { exhausted = true; break; }
            examples.extend(logical);
            logical_batches += 1;
        }
        let loader_wait_seconds = load_started.elapsed().as_secs_f64();
        profile::finish_host(load_profile);
        if examples.is_empty() {
            if phase == 1 {
                state.phase1_finished_at = Some(step);
                model.pairs=pair_parameters_for_phase(model.pairs,2);
                pair_training_phase=2;
                state.loader = loader_snapshot(&loader, &bundled_tokenizer)?;
                state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
                save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state,None).map_err(|e| e.to_string())?;
                log(&mut metrics,json!({"kind":"phase_transition","step":step,"phase":2,"reason":"phase1_data_budget_exhausted"}))?;
                exhausted = false;
                continue;
            }
            break;
        }
        let logical_batch_identity = super::production_recovery::batch_identity(&examples);
        if state.excluded_nonfinite_batches.iter().any(|batch|batch.step==step) {
            let excluded_tokens=examples.iter().map(|example|example.tokenized.len()).sum::<usize>();
            state.exclude_gradient_batch(&logical_batch_identity,excluded_tokens)?;
            state.elapsed_seconds=previous_elapsed+run_started.elapsed().as_secs_f64();
            log(&mut metrics,json!({"kind":"nonfinite_batch_excluded","step":step,
                "batch_hash":logical_batch_identity,"tokens":excluded_tokens,"consumed_tokens":state.consumed_tokens,
                "next_step":state.next_step,"optimizer_update":"not run","weights":"unchanged"}))?;
            profile::finish_host(step_profile);
            state.loader=loader_snapshot(&loader,&bundled_tokenizer)?;
            save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state,None)
                .map_err(|error|error.to_string())?;
            last_checkpoint=Instant::now();
            checkpoint_step=state.next_step;
            log(&mut metrics,json!({"kind":"checkpoint","bundle":"latest","step":state.next_step}))?;
            continue;
        }
        let planning_profile=profile::begin("physical_planning",step_context);
        let planned=if phase==2 {phase2_plans(&examples,&config,&limits,step,state.rng_seed)?}
            else {physical_plans(&examples,&limits)?};
        let recovered=allocation_recovery.batch_limit(&logical_batch_identity);
        let mut plans = super::production_recovery::constrain_plans(planned.clone(), &examples, &limits,
            recovered.as_ref(),
            if phase==2 {options.max_documents_per_microbatch}else{None},|index|if phase==2 {
                phase2_slot_count(&examples[index],&config,step,state.rng_seed)
            } else {examples[index].candidate_pairs.len()},if phase==2 {plan_query_microbatches} else {plan_microbatches})?;
        if let Some(recovered) = recovered {
            log(&mut metrics,json!({"kind":"oom_recovery_replay","step":step,"batch_hash":logical_batch_identity,
                "max_documents_per_microbatch":recovered.max_documents,"physical_microbatches":plans.len(),"reason":recovered.reason}))?;
        }
        profile::finish_host(planning_profile);
        let mut loss_value=0.0;
        let mut baseline_value=0.0;
        let mut evidence_value=0.0;
        let mut pointer_value=0.0;
        let mut mention_value=0.0;
        let mut mention_head_losses=[0.0f64;2];let mut mention_head_counts=[0usize;2];
        let mut action_losses=[0.0f64;2];let mut refinement_compute=0.0f64;
        let mut action_return_components=Vec::new();let mut action_return_observations=Vec::new();
        let mut unavailable_gold_causes=[0usize;3];
        let mut selection_gradients=[false;3];
        let mut predicted_bank_counts=[0usize;8];
        let mut energy_value=0.0;
        let mut joint_nll_value=0.0;let mut joint_known_queries=0usize;
        let mut joint_round_values=[0.0;JOINT_METRIC_VALUES];
        let mut learned_losses=[0.0f64;4];let mut head_known=[0usize;4];let mut head_positive=[0usize;4];
        let mut fact_soft_f1_value=0.0f64;
        let mut head_gradients=[false;4];
        let mut tokens=0usize;
        let mut slots=0usize;
        let mut query_counts=[0usize;6];
        let mut shapes=Vec::with_capacity(plans.len());
        let baseline_masses=if phase==1 {examples.iter().map(|example|supervision_mass(&example.candidate_pairs,
            &example.gold,config.no_relation_label(),config.train.denoiser.no_relation_weight)).collect::<Vec<_>>()} else {Vec::new()};
        let baseline_mass=baseline_masses.iter().sum::<f64>();
        state.validate_gradient_batch(&logical_batch_identity,options.retry_nonfinite_gradient_once)?;
        if state.nonfinite_gradient_batch.is_some() {
            let identity=gradient_diagnostics::plan_identity(&gradient_diagnostics::physical_plans(&plans,state.rng_seed,step))?;
            state.bind_gradient_plans(&identity)?;
        }
        let mut retrying=state.nonfinite_gradient_batch.is_some();
        let mut reset_attempt=false;
        let (grads,norm,optimizer_started,optimizer_profile)=loop {
        if reset_attempt {
            loss_value=0.0;baseline_value=0.0;evidence_value=0.0;pointer_value=0.0;mention_value=0.0;energy_value=0.0;
            mention_head_losses=[0.0;2];mention_head_counts=[0;2];
            action_losses=[0.0;2];refinement_compute=0.0;selection_gradients=[false;3];
            action_return_components.clear();action_return_observations.clear();unavailable_gold_causes=[0;3];
            predicted_bank_counts=[0;8];
            joint_nll_value=0.0;joint_known_queries=0;
            joint_round_values=[0.0;JOINT_METRIC_VALUES];
            learned_losses=[0.0;4];head_known=[0;4];head_positive=[0;4];head_gradients=[false;4];
            fact_soft_f1_value=0.0;
            tokens=0;slots=0;query_counts=[0;6];shapes.clear();
        }
        let allocation_memory_before=super::production_recovery::allocation_memory_usage();
        let attempted=allocation_recovery.attempt(|| {
        let mut accumulator=GradientsAccumulator::<RelationExtractor>::new();
        let mut nonfinite_objective=None;
        for (micro,physical) in plans.iter().enumerate() {
            allocation_recovery.enter(&logical_batch_identity,step,physical,&examples);
            device.seed(seed(state.rng_seed,step,micro));
            let micro_context=profile::Context {step:Some(step),micro:Some(micro),
                rows:Some(physical.placement.len()),tokens:Some(physical.tokens),
                queries:Some(physical.slots_per_row),mode:Some("physical_batch"),..Default::default()};
            let forward_profile=profile::begin("microbatch_forward",micro_context);
            #[cfg(test)]
            let injected=gradient_recovery_tests::injected_objective(&examples,physical,&device);
            #[cfg(not(test))]
            let injected:Option<JointObjective>=None;
            let objective=if let Some(objective)=injected {objective} else if phase==2 {
                phase2_objective(&model,&config,&examples,physical,step,state.rng_seed,state.consumed_tokens,0,pad,examples.len(),&device)?
            } else {
                let batch=make_batch(&examples,&config,physical,pad,&device)?;
                let encoded=encode_observed(&model.encoder,&batch.inputs.input_ids,&batch.inputs.layout,
                    &config,&plain,options.profile_encoder && step==1 && micro==0)?.0;
                let mass=physical.placement.iter().flatten().map(|&index|baseline_masses[index]).sum::<f64>();
                let domains=crate::schema_domain::example_relation_domains(&config,&batch.inputs.plan,&examples,&physical.placement,&device)?;
                let relation=relation_loss(domains.mask_logits(model.baseline_logits(&encoded,&batch.inputs.layout,&batch.inputs.slots,config.train.slot_chunk)),
                    &batch.targets.tensors(&device),1.0)*(mass/baseline_mass.max(f64::MIN_POSITIVE));
                let mut objective=JointObjective::zero(&device,batch.tokens);
                objective.total=relation.clone();objective.baseline=relation;
                objective.slots=batch.inputs.plan.slot_count();objective.supervised=usize::from(mass>0.0);
                objective.provided_documents=physical.placement.iter().flatten().count();objective
            };
            profile::finish(forward_profile,|buffers|buffers.push(objective.total.clone()));
            if phase==2 {
                action_return_observations.push(json!({"microbatch":micro,"returns":gradient_diagnostics::return_observations(&objective)}));
                action_return_components.extend(objective.refinement_returns.iter().cloned());
            }
            let readback_profile=profile::begin("loss_readback",micro_context);
            let values=host(Tensor::cat(vec![objective.total.clone().inner(),objective.baseline.inner(),
                objective.evidence.inner(),objective.pointer.inner(),objective.mention.inner(),objective.energy.inner(),
                objective.boundary_pair.inner(),objective.fact_output.inner(),objective.duplicate_fact.inner(),objective.same_entity.inner(),
                objective.joint_nll.inner(),objective.refinement_action.inner(),objective.refinement_baseline.inner(),
                objective.fact_output_soft_f1.inner(),objective.mention_head_bce.inner(),objective.mention_head_byte.inner(),
                objective.joint_round_metrics.inner().reshape([JOINT_METRIC_VALUES])],0));
            profile::finish_host(readback_profile);
            if values.iter().any(|value|!value.is_finite()) {
                if phase==1&&!options.retry_nonfinite_gradient_once {
                    return Err(format!("non-finite joint objective at {step}/{micro}: {values:?}"));
                }
                nonfinite_objective=Some((micro,values));
                break;
            }
            if objective.supervised>0 {
                let backward_profile=profile::begin("backward_all_including_encoder",micro_context);
                let grads=GradientsParams::from_grads(objective.total.backward(),&model);
                if phase==2 {
                    for (seen,present) in head_gradients.iter_mut().zip(learned_head_gradient_presence(&model,&grads)) {*seen|=present;}
                    for (seen,present) in selection_gradients.iter_mut().zip([
                        module_gradient_presence(&model.mention_selection,&grads),
                        module_gradient_presence(&model.output_selection,&grads),
                        module_gradient_presence(&model.denoiser.refinement_actions,&grads)]) {*seen|=present;}
                }
                profile::finish(backward_profile,|buffers|buffers.gradients(&model,&grads));
                let accumulation_profile=profile::begin("gradient_accumulation_and_recovery_check",micro_context);
                super::production_recovery::assert_gradient_shapes(&model,&grads);
                accumulator.accumulate(&model,grads);
                let accumulated=accumulator.grads();
                allocation_recovery.finish_microbatch(&model,&accumulated);
                accumulator.accumulate(&model,accumulated);
                profile::finish_host(accumulation_profile);
            }
            loss_value+=f64::from(values[0]);baseline_value+=f64::from(values[1]);
            evidence_value+=f64::from(values[2]);pointer_value+=f64::from(values[3]);
            mention_value+=f64::from(values[4]);energy_value+=f64::from(values[5]);
            joint_nll_value+=f64::from(values[10]);joint_known_queries+=objective.joint_known_queries;
            for (sum,value) in joint_round_values.iter_mut().zip(&values[16..]) {*sum+=f64::from(*value);}
            action_losses[0]+=f64::from(values[11]);action_losses[1]+=f64::from(values[12]);
            refinement_compute+=objective.refinement_compute;
            let head_start=1+gradient_diagnostics::COMPONENTS.len();
            fact_soft_f1_value+=f64::from(values[head_start]);
            for index in 0..2 {mention_head_losses[index]+=f64::from(values[head_start+1+index]);}
            mention_head_counts[0]+=objective.mention_head_positive;mention_head_counts[1]+=objective.mention_head_negative;
            for (sum,count) in predicted_bank_counts.iter_mut().zip(objective.predicted_bank_counts) {*sum+=count;}
            for index in 0..4 {
                learned_losses[index]+=f64::from(values[6+index]);
                head_known[index]+=objective.head_known[index];head_positive[index]+=objective.head_positive[index];
            }
            tokens+=objective.tokens;slots+=objective.slots;
            for (total,count) in query_counts.iter_mut().zip([objective.matched,objective.overflow,objective.unavailable,
                objective.proposed_documents,objective.provided_documents,objective.unavailable_mentions]) {*total+=count;}
            for (sum,value) in unavailable_gold_causes.iter_mut().zip([objective.unavailable_span_gold,
                objective.unavailable_predicted_bank_gold,objective.unavailable_provided_bank_gold]){*sum+=value;}
            let real_documents=physical.placement.iter().map(Vec::len).sum::<usize>();
            shapes.push(json!({"rows":physical.placement.len(),"real_rows":physical.placement.iter().filter(|row|!row.is_empty()).count(),
                "real_documents":real_documents,"execution_documents":if phase==2 {real_documents.next_power_of_two()} else {real_documents},
                "tokens_per_row":physical.tokens,"planned_slots_per_row":physical.slots_per_row,"real_slots":objective.slots,
                "oversized_document":physical.oversized_document,"nonpadding_tokens":objective.tokens}));
        }
        Ok((accumulator,nonfinite_objective))
        })?;
        let (mut accumulator,nonfinite_objective)=match attempted {
            super::production_recovery::AllocationAttempt::Complete(value)=>value,
            super::production_recovery::AllocationAttempt::Replan(mut event)=>{
                allocation_recovery.release_failed_attempt(&device)?;
                event["cuda_memory_before_attempt"]=json!(allocation_memory_before);
                event["cuda_memory_after_cleanup"]=json!(super::production_recovery::allocation_memory_usage());
                let journal=allocation_recovery.journal();
                if let Some(before)=&mut diagnostic_loader_before {before.allocation_recovery.merge(journal.clone())?;}
                loader.merge_allocation_recovery(journal)?;
                let recovered=allocation_recovery.batch_limit(&logical_batch_identity)
                    .expect("splittable refusal records a microbatch document limit");
                plans=super::production_recovery::constrain_plans(planned.clone(),&examples,&limits,
                    Some(&recovered),if phase==2 {options.max_documents_per_microbatch}else{None},|index|if phase==2 {
                        phase2_slot_count(&examples[index],&config,step,state.rng_seed)
                    } else {examples[index].candidate_pairs.len()},if phase==2 {plan_query_microbatches}else{plan_microbatches})?;
                if state.nonfinite_gradient_batch.is_some() {
                    let identity=gradient_diagnostics::plan_identity(&gradient_diagnostics::physical_plans(&plans,state.rng_seed,step))?;
                    state.bind_gradient_plans(&identity)?;
                }
                event["physical_microbatches"]=json!(plans.len());
                event["optimizer_update"]=json!("not run; all attempt gradients discarded");
                event["compiled_kernels"]=json!("retained");
                log(&mut metrics,event)?;
                reset_attempt=true;
                continue;
            },
        };
        let optimizer_started = Instant::now();
        let optimizer_profile = dre_core::profile::component("optimizer_clip_update", || plain.clone());
        let (grads,norm)=if nonfinite_objective.is_some() {(accumulator.grads(),None)}else {
            let clipping_profile=profile::begin("gradient_clip",step_context);
            let (grads,_,norm)=clip_and_split(&model,accumulator.grads(),&no_tables,config.train.optimizer.gradient_clip_norm);
            profile::finish(clipping_profile,|buffers|buffers.gradients(&model,&grads));
            (grads,Some(norm))
        };
        if norm.is_none_or(|norm|!norm.is_finite()) {
            if phase==2||nonfinite_objective.is_some() {
                let quantity=if nonfinite_objective.is_some() {NonfiniteQuantity::Objective}else{NonfiniteQuantity::Gradient};
                let reason=match &nonfinite_objective {
                    Some((micro,values))=>format!("non-finite joint objective at {step}/{micro}: {values:?}"),
                    None=>format!("non-finite gradient norm at step {step}"),
                };
                let diagnostic_started=Instant::now();
                let retry=state.record_nonfinite_batch(&logical_batch_identity,options.retry_nonfinite_gradient_once,quantity)?;
                let failure_capture=(||->Result<PathBuf,String> {
                log(&mut metrics,json!({"kind":"nonfinite_gradient_detected","step":step,"failed_update":step+1,
                    "batch_hash":logical_batch_identity,"quantity":quantity,"reason":reason,
                    "raw_gradient_norm":norm.map(gradient_diagnostics::diagnostic_number),
                    "weighted_losses":gradient_diagnostics::loss_values(loss_value,[baseline_value,evidence_value,
                        pointer_value,mention_value,energy_value,learned_losses[0],learned_losses[1],
                        learned_losses[2],learned_losses[3],joint_nll_value,action_losses[0],action_losses[1]]),
                    "nonfinite_gradient_retries":state.nonfinite_gradient_retries,
                    "nonfinite_gradient_failures":state.nonfinite_gradient_failures,"retry_scheduled":retry,
                    "optimizer_update":"aborted before optimizer.step"}))?;
                let physical_plans=gradient_diagnostics::physical_plans(&plans,state.rng_seed,step);
                state.bind_gradient_plans(&gradient_diagnostics::plan_identity(&physical_plans)?)?;
                let root=gradient_diagnostics.failure_snapshot_root(step);
                let mut captured=state.clone();
                captured.loader=serde_json::to_value(diagnostic_loader_before.as_ref().expect("pre-batch loader"))
                    .map_err(|error|error.to_string())?;
                captured.elapsed_seconds=previous_elapsed+run_started.elapsed().as_secs_f64();
                save_production_bundle(&root,"latest",&model,&config,&tokenizer_files,&optimizer,&captured,None)
                    .map_err(|error|format!("{reason}; pre-step capture failed: {error}"))?;
                let snapshot=root.join("latest");
                if options.retry_nonfinite_gradient_once {
                    // Keep the pre-step weights/Adam and pre-batch cursor durable before retry work.
                    save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&captured,None)
                        .map_err(|error|format!("nonfinite-gradient recovery checkpoint failed: {error}"))?;
                    last_checkpoint=Instant::now();checkpoint_step=step;
                }
                log(&mut metrics,json!({"kind":"nonfinite_gradient","step":step,"failed_update":step+1,
                    "batch_hash":logical_batch_identity,"quantity":quantity,"reason":reason,
                    "raw_gradient_norm":norm.map(gradient_diagnostics::diagnostic_number),
                    "pre_step_checkpoint":snapshot,"checkpoint_role":"pre-step model/optimizer and pre-batch loader",
                    "physical_plans":physical_plans,"documents":examples.len(),
                    "optimizer_update":"aborted before optimizer.step"}))?;
                if quantity==NonfiniteQuantity::Gradient {
                    let parameters=gradient_diagnostics::nonfinite_parameters(&model,&grads)
                        .map_err(|error|format!("{reason}; replay {}; parameter diagnosis failed: {error}",snapshot.display()))?;
                    log(&mut metrics,json!({"kind":"nonfinite_gradient_parameters","step":step,"quantity":quantity,
                        "batch_hash":logical_batch_identity,"parameters":parameters}))?;
                }
                if options.retry_nonfinite_gradient_once {
                    log(&mut metrics,json!({"kind":if retry {"nonfinite_gradient_retry"}else{"nonfinite_gradient_retry_exhausted"},
                        "step":step,"failed_update":step+1,"batch_hash":logical_batch_identity,"quantity":quantity,
                        "pre_step_checkpoint":snapshot,"nonfinite_gradient_retries":state.nonfinite_gradient_retries,
                        "native_latest":options.output.join("latest"),
                        "nonfinite_gradient_failures":state.nonfinite_gradient_failures,
                        "pending_batch":state.nonfinite_gradient_batch,"optimizer_update":"not run",
                        "component_diagnostics":if quantity==NonfiniteQuantity::Objective {"not run for a nonfinite objective"}
                            else if retry {"deferred until the single exact-batch retry fails"}else{"running after fatal capture"}}))?;
                    if retry {return Ok(snapshot);}
                }
                if quantity==NonfiniteQuantity::Gradient {
                    let components=gradient_diagnostics::component_norms(&model,&config,&examples,&plans,&state,pad,
                        &allocation_recovery,&device,&mut metrics)
                        .map_err(|error|format!("{reason}; replay {}; component diagnosis failed: {error}",snapshot.display()))?;
                    log(&mut metrics,json!({"kind":"nonfinite_gradient_components","step":step,"quantity":quantity,
                        "batch_hash":logical_batch_identity,"components":components,
                        "seconds":diagnostic_started.elapsed().as_secs_f64(),"optimizer_update":"not run; diagnostic gradients discarded"}))?;
                }
                if options.retry_nonfinite_gradient_once {Ok(snapshot)}else {
                    Err(format!("{reason}; pre-step replay: {}",snapshot.display()))
                }
                })();
                if options.retry_nonfinite_gradient_once {
                    let snapshot=failure_capture.map_err(|error|format!("{} recovery capture could not complete: {error}",
                        super::production_checkpoint::NONFINITE_GRADIENT_RETRY_EXHAUSTED))?;
                    if retry {drop(grads);retrying=true;reset_attempt=true;continue;}
                    return Err(format!("{} second nonfinite attempt at step {step}; {reason}; replay {}",
                        super::production_checkpoint::NONFINITE_GRADIENT_RETRY_EXHAUSTED,snapshot.display()));
                }
                return failure_capture.map(|_|());
            }
            return Err(format!("non-finite gradient norm at step {step}"));
        }
        break (grads,norm.expect("finite gradient norm"),optimizer_started,optimizer_profile);
        };
        if phase==2 {
            if let Some(median)=gradient_diagnostics.baseline(norm) {
                let diagnostic_started=Instant::now();
                let snapshot=if let Some(root)=gradient_diagnostics.snapshot_root() {
                    let mut captured=state.clone();
                    captured.loader=serde_json::to_value(diagnostic_loader_before.as_ref().expect("phase2 pre-batch loader"))
                        .map_err(|e|e.to_string())?;
                    captured.elapsed_seconds=previous_elapsed+run_started.elapsed().as_secs_f64();
                    save_production_bundle(&root,"latest",&model,&config,&tokenizer_files,&optimizer,&captured,None)
                        .map_err(|e|e.to_string())?;
                    Some(root.join("latest"))
                } else {None};
                log(&mut metrics,json!({"kind":"gradient_spike","step":step,"batch_hash":logical_batch_identity,
                    "raw_gradient_norm":norm,"running_median":median,"multiplier":50,
                    "pre_step_checkpoint":snapshot,"snapshot_limit":2}))?;
                let components=gradient_diagnostics::component_norms(&model,&config,&examples,&plans,&state,pad,
                    &allocation_recovery,&device,&mut metrics)?;
                log(&mut metrics,json!({"kind":"gradient_spike_components","step":step,"batch_hash":logical_batch_identity,
                    "raw_gradient_norm":norm,"components":components,"seconds":diagnostic_started.elapsed().as_secs_f64(),
                    "optimizer_update":"original clipped gradients; diagnostic gradients discarded"}))?;
            }
            gradient_diagnostics.record(norm);
        }
        let lr = state.update_learning_rate(&config.train.optimizer,step,tokens);
        let rate=if config.is_a5() {state.a5_module_learning_rate(lr)}
            else if phase==2 {super::production_import::module_learning_rate(lr,options.encoder_learning_rate,config.train.optimizer.learning_rate)}
            else {lr.into()};
        let initialized_learning_rate=config.is_a5().then(||rate.lr_from_param(
            model.mention_head.as_ref().expect("A5 mention head").output.weight.id,Some("mention_head.output.weight")));
        let update_profile=profile::begin("optimizer_update",step_context);
        model = optimizer.step(rate,model,grads);
        allocation_recovery.finish_optimizer(&model);
        state.clear_gradient_batch();
        profile::finish_host(update_profile);
        drop(optimizer_profile);
        let optimizer_seconds = optimizer_started.elapsed().as_secs_f64();
        state.next_step += 1;
        state.consumed_tokens += tokens as u64;
        state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
        let seconds = started.elapsed().as_secs_f64();
        profile::finish_host(step_profile);
        if last_gpu.elapsed().as_secs() >= 30 { telemetry = gpu_metrics(); last_gpu = Instant::now(); }
        telemetry["mem_available_bytes"] = json!(memory_available());
        update_cuda_memory_metrics(&mut telemetry);
        let learned_head_supervision=json!({
            "boundary_pair":{"known":head_known[0],"positive":head_positive[0],"has_gradient_tensor":head_gradients[0]},
            "fact_output":fact_output_supervision(head_known[1],head_positive[1],head_gradients[1]),
            "duplicate_fact":{"known":head_known[2],"positive":head_positive[2],"has_gradient_tensor":head_gradients[2]},
            "same_entity":{"known":head_known[3],"positive":head_positive[3],"has_gradient_tensor":head_gradients[3]}});
        let mut step_metrics=json!({"kind":"step","step":state.next_step,"phase":phase,"loss":loss_value,
            "nonfinite_gradient_retries":state.nonfinite_gradient_retries,
            "nonfinite_gradient_failures":state.nonfinite_gradient_failures,"retried_nonfinite_gradient":retrying,
            "baseline_loss":baseline_value,"evidence_loss":evidence_value,"pointer_loss_contribution":pointer_value,
            "mention_loss_contribution":mention_value,"energy_loss_contribution":energy_value,"gradient_norm":norm,
            "joint_nll":joint_nll_value,"joint_known_queries":joint_known_queries,
            "joint_rounds":joint_round_report(&joint_round_values),
            "boundary_pair_loss":learned_losses[0],"fact_output_loss":learned_losses[1],
            "duplicate_fact_loss":learned_losses[2],"same_entity_loss":learned_losses[3],
            "learned_head_supervision":learned_head_supervision,
            "learned_head_reduction":if config.is_a5() {"sum of source-valid document means divided by logical documents; actual learned phase windows; Fact BCE plus per-document soft-F1; unknown targets zero"} else {"known weighted means; Fact BCE plus physical-mode soft-F1; unit head weights times real_mode_documents/logical_documents"},
            "learning_rate":lr,"encoder_learning_rate":if config.is_a5(){lr}else if phase==2 {lr*options.encoder_learning_rate/config.train.optimizer.learning_rate} else {lr},
            "tokens":tokens,"tokens_per_second":tokens as f64/seconds,"consumed_tokens":state.consumed_tokens,
            "seconds":seconds,"elapsed_seconds":state.elapsed_seconds,"f1":state.latest_f1,"gpu":telemetry,
            "memory":memory_snapshot(),"minimum_available_bytes":memory_guard.minimum_available_bytes(),
            "slots":slots,"logical_batches":logical_batches,"logical_batch_identity":logical_batch_identity,
            "physical_microbatches":plans.len(),"physical_shapes":shapes,"loader_wait_seconds":loader_wait_seconds,
            "optimizer_and_pending_backward_seconds":optimizer_seconds,"data_mix":loader.realized_mix()});
        step_metrics["refinement_action_loss"]=json!(action_losses[0]);
        step_metrics["refinement_baseline_loss"]=json!(action_losses[1]);
        step_metrics["refinement_compute"]=json!(refinement_compute);
        step_metrics["refinement_reward_components"]=json!(action_return_observations);
        step_metrics["refinement_reward_statistics"]=gradient_diagnostics::return_statistics(&action_return_components);
        step_metrics["selection_has_gradient"]=json!({"mention":selection_gradients[0],"output":selection_gradients[1],"refinement":selection_gradients[2]});
        step_metrics["native_validation_documents"]=json!(heldout.len());
        step_metrics["validation_per_shard"]=json!(state.validation_per_shard);
        step_metrics["validation_identity"]=json!(state.validation_identity);
        if config.is_a5() {
            step_metrics["initialized_parameter_learning_rate"]=json!(initialized_learning_rate);
            step_metrics["mention_head_bce"]=json!(mention_head_losses[0]);
            step_metrics["mention_head_byte"]=json!(mention_head_losses[1]);
            step_metrics["mention_head_positive_intervals"]=json!(mention_head_counts[0]);
            step_metrics["mention_head_negative_intervals"]=json!(mention_head_counts[1]);
            step_metrics["predicted_bank"]=json!({"head_only":predicted_bank_counts[0],"retained_only":predicted_bank_counts[1],
                "overlap":predicted_bank_counts[2],"union":predicted_bank_counts[3],"linked_entities":predicted_bank_counts[4],
                "kept_union":predicted_bank_counts[3]-predicted_bank_counts[7],"kept_linked_entities":predicted_bank_counts[4]-predicted_bank_counts[6],
                "capped_documents":predicted_bank_counts[5],"dropped_entities":predicted_bank_counts[6],"dropped_mentions":predicted_bank_counts[7]});
            step_metrics["bank_training_mix"]=json!({"policy":crate::config::BANK_TRAINING_MIX_POLICY,
                "declared_gold_to_predicted":[1,1],"gold_documents":query_counts[4],"predicted_documents":query_counts[3],
                "continuation_tokens":state.consumed_tokens.saturating_sub(tokens as u64).saturating_sub(config.mentions_first.continuation_start_tokens)});
        }
        step_metrics["joint_reduction"]=json!({"span_assignment_call":1,"weighting_policy":config.train.joint_weighting_policy,
            "known_queries":"eligible full/partial events; supplied endpoints condition the loss; unknown fields marginalized",
            "loss":"within-document and phase normalized class weights; equal call weights; sum / (10 * logical_documents) for A5"});
        step_metrics["fact_output_soft_f1_loss"]=json!(fact_soft_f1_value);
        log(&mut metrics,step_metrics)?;
        if phase==2 {
            log(&mut metrics,json!({"kind":"source_query_training","step":state.next_step,
                "matched":query_counts[0],"overflow_gold":query_counts[1],
                "unavailable_span_gold":unavailable_gold_causes[0],
                "unavailable_predicted_bank_gold":unavailable_gold_causes[1],
                "unavailable_provided_bank_gold":unavailable_gold_causes[2],
                "proposed_documents":query_counts[3],"provided_documents":query_counts[4],
                "unavailable_mention_boundaries":query_counts[5],
                "query_formula":options.source_queries}))?;
        }
        if memory_guard.checkpoint_requested() || memory_available().is_some_and(|available| available < options.memory_headroom_bytes.saturating_add(CHECKPOINT_MARGIN_BYTES)) {
            STOP.store(true,Ordering::Relaxed);
            state.loader = loader_snapshot(&loader,&bundled_tokenizer)?;
            save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state,None).map_err(|error| error.to_string())?;
            return Err("memory guard requested a checkpoint and stop before reserve pressure".into());
        }
        let last = options.trial && state.next_step == state.total_steps;
        let phase_end = options.trial && state.next_step == state.phase1_steps;
        if !options.throughput_only && (last || phase_end || state.next_step % options.eval_interval == 0) {
            plain.seed(seed(state.rng_seed,state.next_step,usize::MAX));
            let started = Instant::now();
            let report = validation_with_failure_capture!(&heldout,phase)?;
            let f1 = report["f1"].as_f64().expect("validation F1");
            state.latest_f1 = Some(f1);
            update_cuda_memory_metrics(&mut telemetry);
            log(&mut metrics,json!({"kind":"eval","step":state.next_step,"phase":phase,"seconds":started.elapsed().as_secs_f64(),"metrics":report,"f1":f1,"gpu":telemetry,"memory":memory_snapshot(),"minimum_available_bytes":memory_guard.minimum_available_bytes(),
                "model_identity":config.model,"output_policy":config.learned_output_policy,"run":run,
                "native_validation_documents":heldout.len(),"validation_per_shard":state.validation_per_shard,"validation_identity":state.validation_identity,
                "nonfinite_gradient_retries":state.nonfinite_gradient_retries,"nonfinite_gradient_failures":state.nonfinite_gradient_failures}))?;
            if state.record_selection(phase,f1) {
                state.loader = loader_snapshot(&loader, &bundled_tokenizer)?;
                state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
                save_production_bundle(&options.output,"best",&model,&config,&tokenizer_files,&optimizer,&state,None).map_err(|error|error.to_string())?;
                update_cuda_memory_metrics(&mut telemetry);
                log(&mut metrics,json!({"kind":"checkpoint","bundle":"best","step":state.next_step,"f1":f1,"calibration":"none","confidence_policy":"raw_fact_sigmoid","gpu":telemetry,"memory":memory_snapshot(),"minimum_available_bytes":memory_guard.minimum_available_bytes(),
                    "native_validation_documents":heldout.len(),"validation_per_shard":state.validation_per_shard,"validation_identity":state.validation_identity}))?;
                if options.run_checked_diagnostics(checked.len()) {
                    let started = Instant::now();
                    let report = validation_with_failure_capture!(&checked,phase,checked)?;
                    log(&mut metrics, json!({"kind":"diagnostics","step":state.next_step,"phase":phase,"seconds":started.elapsed().as_secs_f64(),"metrics":report,"selection":false,"reason":"new_native_validation_best",
                        "native_validation_documents":heldout.len(),"checked_diagnostic_documents":checked.len(),"validation_per_shard":state.validation_per_shard,"validation_identity":state.validation_identity,
                        "nonfinite_gradient_retries":state.nonfinite_gradient_retries,"nonfinite_gradient_failures":state.nonfinite_gradient_failures}))?;
                }
            }
        }
        if last || phase_end || options.checkpoint_due(state.next_step-checkpoint_step,last_checkpoint.elapsed().as_secs_f64()) {
            state.loader = loader_snapshot(&loader, &bundled_tokenizer)?;
            state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
            save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state,None).map_err(|e| e.to_string())?;
            last_checkpoint = Instant::now();
            checkpoint_step = state.next_step;
            log(&mut metrics,json!({"kind":"checkpoint","bundle":"latest","step":state.next_step}))?;
        }
    }
    state.loader = loader_snapshot(&loader, &bundled_tokenizer)?;
    state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
    let phase2 = state.phase() == 2;
    plain.seed(seed(state.rng_seed,state.next_step,usize::MAX));
    if !options.train_indefinitely && !options.trial && exhausted && phase2 && !STOP.load(Ordering::Relaxed) && !memory_guard.checkpoint_requested() {
        let started = Instant::now();
        let report = validation_with_failure_capture!(&heldout,2)?;
        let f1 = report["f1"].as_f64().expect("validation F1");
        state.latest_f1 = Some(f1);
        log(&mut metrics,json!({"kind":"eval","step":state.next_step,"phase":2,"seconds":started.elapsed().as_secs_f64(),"metrics":report,"f1":f1,"reason":"final_token_budget_exhausted",
            "model_identity":config.model,"output_policy":config.learned_output_policy,"run":run,
            "native_validation_documents":heldout.len(),"validation_per_shard":state.validation_per_shard,"validation_identity":state.validation_identity,
            "nonfinite_gradient_retries":state.nonfinite_gradient_retries,"nonfinite_gradient_failures":state.nonfinite_gradient_failures}))?;
        if state.record_selection(2,f1) {
            state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
            save_production_bundle(&options.output,"best",&model,&config,&tokenizer_files,&optimizer,&state,None).map_err(|error|error.to_string())?;
            log(&mut metrics,json!({"kind":"checkpoint","bundle":"best","step":state.next_step,"f1":f1,"calibration":"none","confidence_policy":"raw_fact_sigmoid",
                "native_validation_documents":heldout.len(),"validation_per_shard":state.validation_per_shard,"validation_identity":state.validation_identity}))?;
            if options.run_checked_diagnostics(checked.len()) {
                let started = Instant::now();
                let report = validation_with_failure_capture!(&checked,2,checked)?;
                log(&mut metrics,json!({"kind":"diagnostics","step":state.next_step,"phase":2,"seconds":started.elapsed().as_secs_f64(),"metrics":report,"selection":false,"reason":"new_native_validation_best",
                    "native_validation_documents":heldout.len(),"checked_diagnostic_documents":checked.len(),"validation_per_shard":state.validation_per_shard,"validation_identity":state.validation_identity,
                    "nonfinite_gradient_retries":state.nonfinite_gradient_retries,"nonfinite_gradient_failures":state.nonfinite_gradient_failures}))?;
            }
        }
    }
    state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
    save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state,None).map_err(|error|error.to_string())?;
    log(&mut metrics,json!({"kind":if STOP.load(Ordering::Relaxed) {"stopped"} else if options.train_indefinitely&&exhausted {"error"} else {"complete"},"step":state.next_step,
        "termination_policy":if options.train_indefinitely {"indefinite_manual_stop_or_safety_error"} else {"finite"},
        "planned_steps":(!options.train_indefinitely).then_some(state.total_steps),"elapsed_seconds":state.elapsed_seconds,"tokens":state.consumed_tokens,"best_f1":state.best_f1,"baseline_best_f1":state.baseline_best_f1,"selection_phase":state.selection_phase,"selection_mode":state.selection_mode,"data_budget_exhausted":exhausted,"gpu":gpu_metrics(),"memory":memory_snapshot(),"minimum_available_bytes":memory_guard.minimum_available_bytes(),
        "native_validation_documents":heldout.len(),"validation_per_shard":state.validation_per_shard,"validation_identity":state.validation_identity}))?;
    if memory_guard.checkpoint_requested() { return Err("memory guard requested graceful checkpoint exit".into()); }
    if options.train_indefinitely&&exhausted&&!STOP.load(Ordering::Relaxed) {
        return Err("indefinite phase-2 input stream exhausted without usable training data; checkpoint saved".into());
    }
    Ok(())
}

#[cfg(test)]
#[path="production_gradient_recovery_tests.rs"]
mod gradient_recovery_tests;

#[cfg(test)]
mod tests {
    use super::{label_set_counts, supervision_mass};
    use dre_relations::GoldRelation;
    #[test]
    fn removed_action_exploration_options_are_rejected_cpu() {
        for name in ["refinement_exploration_probability","refinement_exploration_seed"] {
            let mut recorded=serde_json::to_value(super::ProductionOptions::default()).unwrap();
            recorded[name]=serde_json::json!(0);
            assert!(serde_json::from_value::<super::ProductionOptions>(recorded).is_err());
        }
    }
    #[test]
    fn production_cannot_disable_validation_for_throughput() {
        let options = super::ProductionOptions {throughput_only:true,trial:false,..Default::default()};
        assert_eq!(super::production_train(&options).unwrap_err(),"throughput_only is restricted to explicitly marked trials");
    }
    #[test]
    fn categorical_predictions_score_every_gold_relation() {
        assert_eq!(label_set_counts(2, &[2, 3], 0), [1, 0, 1]);
        assert_eq!(label_set_counts(4, &[2, 3], 0), [0, 1, 2]);
        assert_eq!(label_set_counts(0, &[2, 3], 0), [0, 0, 2]);
        assert_eq!(label_set_counts(0, &[0], 0), [0, 0, 0]);
        assert_eq!(label_set_counts(2, &[0], 0), [0, 1, 0]);
    }

    #[test]
    fn baseline_relation_denominator_is_invariant_to_physical_groups() {
        let candidates = [(0,1),(1,0),(0,2)];
        let gold = [
            GoldRelation {row:0,document:0,subject:0,object:1,label:2,evidence:Some(dre_relations::TokenSpan::new(1,3))},
            GoldRelation {row:0,document:0,subject:0,object:1,label:3,evidence:Some(dre_relations::TokenSpan::new(4,5))},
            GoldRelation {row:0,document:0,subject:1,object:0,label:0,evidence:None},
        ];
        let mass = supervision_mass(&candidates,&gold,0,0.25);
        assert_eq!(mass,1.5);
        let first = supervision_mass(&candidates[..1],&gold,0,0.25);
        let second = supervision_mass(&candidates[1..],&gold,0,0.25);
        assert_eq!(first+second,mass);
    }
}

#[cfg(test)]
#[path = "production_loop_regressions.rs"]
mod review_regressions;

#[cfg(test)]
#[path = "production_pair_freeze_tests.rs"]
mod pair_freeze_tests;

#[cfg(test)]
#[path = "production_diagnosis.rs"]
mod diagnosis;

#[path = "production_gradient_diagnostics.rs"]
mod gradient_diagnostics;

#[path = "production_query.rs"]
mod source_training;
pub(crate) use source_training::{JointObjective,phase2_objective,phase2_plans};
use source_training::{phase2_slot_count,JOINT_METRIC_VALUES,joint_round_report};

#[path = "production_profile.rs"]
mod profile;

#[cfg(all(test,feature="cuda"))]
#[path="production_policy_smoke.rs"]
mod policy_smoke;

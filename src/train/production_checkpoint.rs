//! Resumable production bundles. Linux rename-exchange keeps the previous bundle visible until commit.
use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use std::sync::LazyLock;

use burn::lr_scheduler::module_lr_scheduler::{ModuleLearningRate,ModuleLrScheduler};
use burn::module::ParamGroup;
use burn::optim::{AdamW, AdamWConfig, ModuleOptimizer, Optimizer};
use burn::tensor::{Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::{RelationExtractor, RelationExtractorConfig};
use super::checkpoint_bundle::{BundleError, BundleState, FileChecksum, TokenizerFiles, MANIFEST_FILE, checksum, save_bundle};

pub const RESUME_FILE: &str = "resume.json";
pub const OPTIMIZER_FILE: &str = "optimizer.bpk";
pub const NONFINITE_GRADIENT_RETRY_EXHAUSTED:&str="nonfinite gradient retry exhausted:";
pub const INVALID_PROBABILITY_OUTPUT:&str="invalid probability output:";

/// The table rule scales the already-selected module rate, rather than replacing its scheduler.
/// Its state is ordinary AdamW state, so IDs, moments and per-parameter times survive import/resume.
#[derive(Clone)]
struct LngramTableAdamW(AdamW);

impl Optimizer for LngramTableAdamW {
    type State<const D: usize> = <AdamW as Optimizer>::State<D>;

    fn step<const D: usize>(&self, lr: f64, tensor: Tensor<D>, grad: Tensor<D>,
        state: Option<Self::State<D>>) -> (Tensor<D>, Option<Self::State<D>>) {
        self.0.step(lr * crate::config::LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER, tensor, grad, state)
    }

    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> {
        AdamW::to_device(state, device)
    }
}

/// Construct the saved optimizer profile before loading its state.
///
/// Burn's `with_group` discards matching state when called after load. Installing this group first
/// preserves the existing AdamW record, including explicit imports from the common-decay profile.
/// Ordinary resumes use the saved flag, including false, rather than constructor defaults.
pub fn production_optimizer(config: &crate::config::OptimizerConfig) -> ModuleOptimizer {
    let adam = AdamWConfig::new().with_beta_1(config.beta_1 as f32).with_beta_2(config.beta_2 as f32)
        .with_epsilon(config.epsilon as f32).with_weight_decay(config.weight_decay as f32);
    let optimizer = adam.init();
    if !config.lngram_tables_reference_rule { return optimizer; }
    static TABLES: LazyLock<ParamGroup> = LazyLock::new(|| ParamGroup::from_regex(
        r"^encoder\.backbone\.stages\.[0-9]+\.operator\.Lngram\.tables\.[0-9]+\.weight$"
    ).expect("Lngram table parameter paths"));
    optimizer.with_group((*TABLES).clone(),
        LngramTableAdamW(adam.with_weight_decay(crate::config::LNGRAM_TABLE_WEIGHT_DECAY as f32).build()), None)
}

/// The RNG stream is indexed by (seed, logical step, microbatch), not by process lifetime.
/// Exclusions consume a logical step without an optimizer update, preserving every later per-batch seed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResumeState {
    pub version: u32,
    pub next_step: usize,
    pub total_steps: usize,
    pub phase1_steps: usize,
    /// Actual token-budget phase boundary; estimates do not freeze the encoder early.
    pub phase1_finished_at: Option<usize>,
    pub elapsed_seconds: f64,
    pub consumed_tokens: u64,
    pub rng_seed: u64,
    pub accumulation: usize,
    pub batch_documents: usize,
    pub packing: super::production_packing::MicrobatchLimits,
    pub packing_policy: String,
    /// Only extraction-path phase-2 evaluations compete for deployable best.
    pub best_f1: Option<f64>,
    pub baseline_best_f1: Option<f64>,
    pub selection_phase: Option<u8>,
    pub selection_mode: crate::extract::ExtractionMode,
    pub latest_f1: Option<f64>,
    pub loader: serde_json::Value,
    pub validation_identity: String,
    pub validation_per_shard: usize,
    pub token_budget_schedule: bool,
    #[serde(default)]
    pub batch_tokens: usize,
    /// Append-only deliberate schedule changes; phase-1 counters/history remain untouched.
    #[serde(default)]
    pub schedule_changes: Vec<ScheduleChange>,
    #[serde(default)]
    pub recorded_options: serde_json::Value,
    #[serde(default)]
    pub nonfinite_gradient_retries:u64,
    #[serde(default)]
    pub nonfinite_gradient_failures:u64,
    #[serde(default)]
    pub nonfinite_gradient_batch:Option<NonfiniteGradientBatch>,
    /// Logical batches consumed without a model/optimizer update; retained across every resume.
    #[serde(default)]
    pub excluded_nonfinite_batches:Vec<ExcludedNonfiniteBatch>,
    #[serde(default)]
    pub nonfinite_gradient_recovery_changes:Vec<NonfiniteGradientRecoveryChange>,
    /// Constant phase-2 policy, captured once; historical finite schedules remain provenance.
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub indefinite_continuation:Option<IndefiniteContinuation>,
}

#[derive(Debug,Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NonfiniteGradientBatch {
    pub step:usize,pub batch_hash:String,pub failed_attempts:u8,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub plan_identity:Option<String>,
    #[serde(default,skip_serializing_if="NonfiniteQuantity::is_gradient")]
    pub quantity:NonfiniteQuantity,
}

#[derive(Debug,Clone,Copy,Default,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum NonfiniteQuantity {
    #[default]
    Gradient,
    Objective,
}

impl NonfiniteQuantity {
    fn is_gradient(&self)->bool {*self==Self::Gradient}
}

#[derive(Debug,Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExcludedNonfiniteBatch {
    pub step:usize,pub batch_hash:String,pub reason:String,
}

#[derive(Debug,Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NonfiniteGradientRecoveryChange {
    pub step:usize,pub previous_enabled:bool,pub enabled:bool,pub approval:String,
}

#[derive(Debug,Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndefiniteContinuation {
    pub step:usize,
    pub consumed_tokens:u64,
    pub checkpoint:String,
    pub reason:String,
    pub old_options:serde_json::Value,
    pub new_options:serde_json::Value,
    pub learning_rate:f64,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub a5_initialized_rate_ratio:Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduleChange {
    pub step: usize,
    pub phase1_finished_at: usize,
    pub reason: String,
    pub checkpoint: String,
    pub old_options: serde_json::Value,
    pub new_options: serde_json::Value,
    pub remaining_tokens: u64,
    pub phase2_steps: usize,
    pub initial_learning_rate: f64,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub token_learning_rate: Option<TokenLearningRateSchedule>,
    /// Relocation-only boundary: the preceding LR segment retains its original token index.
    #[serde(default,skip_serializing_if="std::ops::Not::not")]
    pub continue_learning_rate: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenLearningRateSchedule {
    pub start_consumed_tokens: u64,
    pub peak_learning_rate: f64,
    pub warmup_tokens: u64,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub a5_parameter_groups:Option<A5ParameterGroups>,
}

pub const A5_CONTINUATION_TOKENS:u64=20_000_000;
pub const A5_WARMUP_TOKENS:u64=500_000;
const A5_PARAMETER_GROUPS:&str="a5_new_encoder_blocks_and_mention_head_v1";
const A5_RATE_TOKEN_INDEX:&str="source_tokens_through_current_update_v1";

/// The single extended denoiser round table retains its original tensor group and optimizer state.
#[derive(Debug,Clone,Serialize,Deserialize,PartialEq)]
#[serde(deny_unknown_fields)]
pub struct A5ParameterGroups {
    pub policy:String,
    pub initialized_peak_learning_rate:f64,
    pub final_learning_rate_fraction:f64,
    pub token_index:String,
}

impl A5ParameterGroups {
    fn fixed()->Self {
        Self {policy:A5_PARAMETER_GROUPS.into(),initialized_peak_learning_rate:1e-4,
            final_learning_rate_fraction:0.1,token_index:A5_RATE_TOKEN_INDEX.into()}
    }
}

impl ResumeState {
    pub fn capture_indefinite_learning_rate(&mut self,config:&RelationExtractorConfig,checkpoint:String,
        reason:String,new_options:serde_json::Value)->Result<(),String> {
        if self.indefinite_continuation.is_some() {return Err("indefinite learning rate is already recorded".into());}
        self.validate_a5_learning_rate(config)?;
        let learning_rate=self.learning_rate(&config.train.optimizer,self.next_step);
        if !learning_rate.is_finite()||learning_rate<=0.0 {
            return Err("indefinite continuation requires a finite positive effective learning rate".into());
        }
        let a5_initialized_rate_ratio=if config.is_a5() {
            let schedule=self.schedule_changes.iter().rev().find(|change|!change.continue_learning_rate)
                .and_then(|change|change.token_learning_rate.as_ref()).expect("validated A5 schedule");
            Some(schedule.a5_parameter_groups.as_ref().expect("validated A5 groups").initialized_peak_learning_rate
                /schedule.peak_learning_rate)
        } else {None};
        self.indefinite_continuation=Some(IndefiniteContinuation {step:self.next_step,consumed_tokens:self.consumed_tokens,
            checkpoint,reason,old_options:self.recorded_options.clone(),new_options:new_options.clone(),
            learning_rate,a5_initialized_rate_ratio});
        self.recorded_options=new_options;
        Ok(())
    }

    pub fn validate_indefinite_learning_rate(&self,config:&RelationExtractorConfig)->Result<(),String> {
        let Some(policy)=&self.indefinite_continuation else {return Ok(());};
        if !policy.learning_rate.is_finite()||policy.learning_rate<=0.0
            ||policy.step>self.next_step||policy.consumed_tokens>self.consumed_tokens {
            return Err("invalid recorded indefinite learning-rate policy".into());
        }
        let expected=if config.is_a5() {
            self.validate_a5_learning_rate(config)?;
            let schedule=self.schedule_changes.iter().rev().find(|change|!change.continue_learning_rate)
                .and_then(|change|change.token_learning_rate.as_ref()).expect("validated A5 schedule");
            Some(schedule.a5_parameter_groups.as_ref().expect("validated A5 groups").initialized_peak_learning_rate
                /schedule.peak_learning_rate)
        } else {None};
        if policy.a5_initialized_rate_ratio!=expected {
            return Err("indefinite continuation changed the initialized/imported parameter-group ratio".into());
        }
        Ok(())
    }

    /// Append the A5 continuation segment without changing any old schedule entry or source counter.
    pub fn start_a5_learning_rate(&mut self,config:&RelationExtractorConfig,source:&Path)->Result<(),String> {
        let phase1_finished_at=self.phase1_finished_at.filter(|_|self.phase()==2)
            .ok_or("A5 learning rates require phase 2 with a recorded actual phase-1 finish")?;
        if !config.is_a5()||config.mentions_first.continuation_start_tokens!=self.consumed_tokens {
            return Err("A5 learning rates must start at the imported source-token position".into());
        }
        if self.schedule_changes.iter().any(|change|change.token_learning_rate.as_ref()
            .is_some_and(|schedule|schedule.a5_parameter_groups.is_some())) {
            return Err("A5 continuation learning rates are already recorded".into());
        }
        self.schedule_changes.push(ScheduleChange {step:self.next_step,
            phase1_finished_at,
            reason:"A5 mentions-first continuation learning rates".into(),checkpoint:source.display().to_string(),
            old_options:self.recorded_options.clone(),new_options:self.recorded_options.clone(),
            remaining_tokens:A5_CONTINUATION_TOKENS,
            phase2_steps:usize::try_from(A5_CONTINUATION_TOKENS).expect("A5 token count fits usize").div_ceil(self.batch_tokens.max(1)),
            initial_learning_rate:0.0,continue_learning_rate:false,
            token_learning_rate:Some(TokenLearningRateSchedule {start_consumed_tokens:self.consumed_tokens,
                peak_learning_rate:1e-5,warmup_tokens:A5_WARMUP_TOKENS,a5_parameter_groups:Some(A5ParameterGroups::fixed())})});
        self.validate_a5_learning_rate(config)
    }

    pub fn validate_a5_learning_rate(&self,config:&RelationExtractorConfig)->Result<(),String> {
        if !config.is_a5() {return Ok(());}
        let change=self.schedule_changes.iter().rev().find(|change|!change.continue_learning_rate)
            .ok_or("A5 checkpoint has no continuation learning-rate schedule")?;
        let schedule=change.token_learning_rate.as_ref().ok_or("A5 continuation requires a token-indexed learning-rate schedule")?;
        if schedule.start_consumed_tokens!=config.mentions_first.continuation_start_tokens||schedule.peak_learning_rate!=1e-5
            ||schedule.warmup_tokens!=A5_WARMUP_TOKENS||change.remaining_tokens!=A5_CONTINUATION_TOKENS
            ||change.initial_learning_rate!=0.0||schedule.a5_parameter_groups.as_ref()!=Some(&A5ParameterGroups::fixed()) {
            return Err("A5 checkpoint learning-rate schedule differs from its recorded continuation policy".into());
        }
        Ok(())
    }

    /// Include the successful batch's source tokens in A5 warmup so its first update is nonzero.
    /// Retries use the same batch token count; exclusions never call this optimizer policy.
    pub fn update_learning_rate(&self,optimizer:&crate::config::OptimizerConfig,step:usize,batch_tokens:usize)->f64 {
        let a5=self.schedule_changes.iter().rev().find(|change|!change.continue_learning_rate)
            .and_then(|change|change.token_learning_rate.as_ref()).is_some_and(|schedule|schedule.a5_parameter_groups.is_some());
        self.learning_rate_at_tokens(optimizer,step,self.consumed_tokens.saturating_add(if a5 {batch_tokens as u64}else{0}))
    }

    pub fn a5_module_learning_rate(&self,imported_learning_rate:f64)->ModuleLearningRate {
        let schedule=self.schedule_changes.iter().rev().find(|change|!change.continue_learning_rate)
            .and_then(|change|change.token_learning_rate.as_ref()).expect("validated A5 token schedule");
        let groups=schedule.a5_parameter_groups.as_ref().expect("validated A5 parameter groups");
        static INITIALIZED:LazyLock<ParamGroup>=LazyLock::new(|| {
            let blocks=dre_encoder::A5_NEW_BLOCKS.map(|index|index.to_string()).join("|");
            ParamGroup::from_regex(format!(r"^(mention_head\.|mention_selection\.|output_selection\.|denoiser\.refinement_actions\.|denoiser\.joint_circuit\.(transition_logits$|gates\.1\.)|encoder\.backbone\.stages\.({blocks})\.|encoder\.backbone\.stages\.[0-9]+\.operator\.KronHolaBidir\.)"))
                .expect("A5 and replacement parameter paths")
        });
        let ratio=self.indefinite_continuation.as_ref().and_then(|policy|policy.a5_initialized_rate_ratio)
            .unwrap_or(groups.initialized_peak_learning_rate/schedule.peak_learning_rate);
        ModuleLrScheduler::new(imported_learning_rate).with_group((*INITIALIZED).clone(),
            imported_learning_rate*ratio).step()
    }

    /// An ordinary native resume may enable this policy only when every other recorded option matches.
    pub fn enable_nonfinite_gradient_recovery(&mut self,current:&serde_json::Value)->Result<bool,String> {
        fn enabled(options:&serde_json::Value)->Result<bool,String> {
            match options.get("retry_nonfinite_gradient_once") {
                None=>Ok(false),Some(serde_json::Value::Bool(value))=>Ok(*value),
                Some(_)=>Err("recorded retry_nonfinite_gradient_once must be boolean".into()),
            }
        }
        let previous=enabled(&self.recorded_options)?;let next=enabled(current)?;
        if previous==next {return Ok(false);}
        if previous||!next {return Err("ordinary resume may only enable the approved single nonfinite-gradient retry".into());}
        let old=self.recorded_options.as_object().ok_or("checkpoint lacks recorded production options")?;
        let new=current.as_object().ok_or("current production options are not an object")?;
        let key="retry_nonfinite_gradient_once";
        if old.len()-usize::from(old.contains_key(key))!=new.len()-usize::from(new.contains_key(key))
            ||old.iter().any(|(name,value)|name!=key&&new.get(name)!=Some(value)) {
            return Err("nonfinite-gradient recovery authorization requires a flag-only option change".into());
        }
        self.nonfinite_gradient_recovery_changes.push(NonfiniteGradientRecoveryChange {step:self.next_step,
            previous_enabled:false,enabled:true,approval:"Main-approved single recomputation of the same batch, plans and seeds; second nonfinite attempt stops".into()});
        self.recorded_options=current.clone();
        Ok(true)
    }

    /// A checked side report may be disabled on ordinary resume only by changing this flag alone.
    /// Native validation, selection and all training state remain unchanged.
    pub fn disable_checked_diagnostics(&mut self,current:&serde_json::Value)->Result<bool,String> {
        fn enabled(options:&serde_json::Value)->Result<bool,String> {
            match options.get("checked_diagnostics") {
                None=>Ok(true),Some(serde_json::Value::Bool(value))=>Ok(*value),
                Some(_)=>Err("recorded checked_diagnostics must be boolean".into()),
            }
        }
        let previous=enabled(&self.recorded_options)?;let next=enabled(current)?;
        if previous==next {return Ok(false);}
        if !previous||next {return Err("ordinary resume may only disable checked diagnostics".into());}
        let old=self.recorded_options.as_object().ok_or("checkpoint lacks recorded production options")?;
        let new=current.as_object().ok_or("current production options are not an object")?;
        let key="checked_diagnostics";
        if old.len()-usize::from(old.contains_key(key))!=new.len()-usize::from(new.contains_key(key))
            ||old.iter().any(|(name,value)|name!=key&&new.get(name)!=Some(value)) {
            return Err("disabling checked diagnostics requires a flag-only option change".into());
        }
        self.recorded_options=current.clone();
        Ok(true)
    }

    /// The approved ordinary-resume cadence change is 50 to 150 global optimizer steps only.
    pub fn extend_evaluation_interval(&mut self,current:&serde_json::Value)->Result<bool,String> {
        fn interval(options:&serde_json::Value)->Result<u64,String> {
            options.get("eval_interval").and_then(serde_json::Value::as_u64).filter(|&value|value>0)
                .ok_or_else(||"recorded eval_interval must be a positive integer".into())
        }
        let previous=interval(&self.recorded_options)?;let next=interval(current)?;
        if previous==next {return Ok(false);}
        if previous!=50||next!=150 {
            return Err("ordinary resume may only extend eval_interval from 50 to 150".into());
        }
        let old=self.recorded_options.as_object().ok_or("checkpoint lacks recorded production options")?;
        let new=current.as_object().ok_or("current production options are not an object")?;
        let key="eval_interval";
        if old.len()!=new.len()||old.iter().any(|(name,value)|name!=key&&new.get(name)!=Some(value)) {
            return Err("extending eval_interval requires an option-only change".into());
        }
        self.recorded_options=current.clone();
        Ok(true)
    }

    pub fn validate_gradient_batch(&self,batch_hash:&str,retry_enabled:bool)->Result<(),String> {
        self.is_excluded_gradient_batch(batch_hash)?;
        if let Some(pending)=&self.nonfinite_gradient_batch {
            if !retry_enabled||pending.step!=self.next_step||pending.batch_hash!=batch_hash
                ||pending.failed_attempts!=1 {
                return Err(format!("{NONFINITE_GRADIENT_RETRY_EXHAUSTED} pending failure state cannot start another attempt"));
            }
        }
        Ok(())
    }

    fn is_excluded_gradient_batch(&self,batch_hash:&str)->Result<bool,String> {
        let mut excluded=false;
        for batch in self.excluded_nonfinite_batches.iter().filter(|batch|batch.step==self.next_step) {
            if batch.batch_hash!=batch_hash {
                return Err(format!("{NONFINITE_GRADIENT_RETRY_EXHAUSTED} excluded batch mismatch at step {}: expected {}, drew {batch_hash}",
                    self.next_step,batch.batch_hash));
            }
            excluded=true;
        }
        Ok(excluded)
    }

    /// Keep the logical step, step-indexed RNG/LR and token endpoint on the original timeline.
    /// The caller has already drawn the batch, advancing the loader exactly once, but must not train it.
    pub fn exclude_gradient_batch(&mut self,batch_hash:&str,tokens:usize)->Result<bool,String> {
        if !self.is_excluded_gradient_batch(batch_hash)? {return Ok(false);}
        let next_step=self.next_step.checked_add(1).ok_or("logical step counter overflow")?;
        let consumed_tokens=self.consumed_tokens.checked_add(tokens as u64).ok_or("consumed token counter overflow")?;
        self.next_step=next_step;
        self.consumed_tokens=consumed_tokens;
        self.clear_gradient_batch();
        Ok(true)
    }

    pub fn record_nonfinite_batch(&mut self,batch_hash:&str,retry_enabled:bool,quantity:NonfiniteQuantity)->Result<bool,String> {
        self.validate_gradient_batch(batch_hash,retry_enabled)?;
        self.nonfinite_gradient_failures=self.nonfinite_gradient_failures.checked_add(1).ok_or("gradient failure counter overflow")?;
        if !retry_enabled {return Ok(false);}
        let pending=self.nonfinite_gradient_batch.get_or_insert_with(||NonfiniteGradientBatch {
            step:self.next_step,batch_hash:batch_hash.into(),failed_attempts:0,plan_identity:None,quantity});
        pending.failed_attempts+=1;
        pending.quantity=quantity;
        if pending.failed_attempts==1 {
            self.nonfinite_gradient_retries=self.nonfinite_gradient_retries.checked_add(1).ok_or("gradient retry counter overflow")?;
            Ok(true)
        } else {Ok(false)}
    }

    pub fn clear_gradient_batch(&mut self) {self.nonfinite_gradient_batch=None;}

    pub fn bind_gradient_plans(&mut self,identity:&str)->Result<(),String> {
        if let Some(pending)=&mut self.nonfinite_gradient_batch {
            match &pending.plan_identity {
                Some(expected) if expected!=identity=>return Err(format!(
                    "{NONFINITE_GRADIENT_RETRY_EXHAUSTED} physical plans or seeds changed after the failed attempt")),
                None=>pending.plan_identity=Some(identity.into()),
                Some(_)=>{},
            }
        }
        Ok(())
    }

    pub fn phase(&self) -> u8 {
        let end = self.phase1_finished_at.unwrap_or(if self.token_budget_schedule {usize::MAX} else {self.phase1_steps});
        if self.next_step <= end {1} else {2}
    }

    pub fn record_selection(&mut self, phase: u8, f1: f64) -> bool {
        self.latest_f1 = Some(f1);
        if phase == 1 {
            if self.baseline_best_f1.is_none_or(|best| f1 > best) {
                self.baseline_best_f1 = Some(f1);
            }
            return false;
        }
        if phase != 2 || self.best_f1.is_some_and(|best| f1 <= best) { return false; }
        self.best_f1 = Some(f1);
        self.selection_phase = Some(2);
        true
    }

    pub fn learning_rate(&self, optimizer: &crate::config::OptimizerConfig, step: usize) -> f64 {
        self.learning_rate_at_tokens(optimizer,step,self.consumed_tokens)
    }

    fn learning_rate_at_tokens(&self,optimizer:&crate::config::OptimizerConfig,step:usize,consumed_tokens:u64)->f64 {
        if let Some(policy)=&self.indefinite_continuation {return policy.learning_rate;}
        match self.schedule_changes.iter().rev().find(|change|!change.continue_learning_rate) {
            Some(change) => {
                if let Some(schedule)=&change.token_learning_rate {
                    let elapsed=consumed_tokens.saturating_sub(schedule.start_consumed_tokens);
                    if elapsed<schedule.warmup_tokens {
                        return change.initial_learning_rate+(schedule.peak_learning_rate-change.initial_learning_rate)
                            * elapsed as f64/schedule.warmup_tokens as f64;
                    }
                    let progress=(elapsed-schedule.warmup_tokens) as f64
                        / change.remaining_tokens.saturating_sub(schedule.warmup_tokens).max(1) as f64;
                    let floor=if let Some(groups)=&schedule.a5_parameter_groups {
                        schedule.peak_learning_rate*groups.final_learning_rate_fraction
                    }else{optimizer.learning_rate*optimizer.final_learning_rate_fraction};
                    return floor+(schedule.peak_learning_rate-floor)*0.5
                        *(1.0+(std::f64::consts::PI*progress.min(1.0)).cos());
                }
                let elapsed = step.saturating_sub(change.step);
                let progress = elapsed as f64 / change.phase2_steps.max(1) as f64;
                let floor = optimizer.learning_rate * optimizer.final_learning_rate_fraction;
                floor + (change.initial_learning_rate - floor) * 0.5
                    * (1.0 + (std::f64::consts::PI * progress.min(1.0)).cos())
            }
            None => optimizer.learning_rate_at(step, self.total_steps),
        }
    }
}


fn error(path: &Path, error: impl std::fmt::Display) -> BundleError {
    BundleError::Io(path.to_owned(), error.to_string())
}

/// Discard only this writer's uncommitted/retired temporary directories after an interrupted commit.
pub fn cleanup_incomplete_bundles(root: &Path) -> Result<(), BundleError> {
    for name in [".latest.tmp", ".best.tmp"] {
        let path = root.join(name);
        if path.exists() { std::fs::remove_dir_all(&path).map_err(|e| error(&path, e))?; }
    }
    Ok(())
}

pub fn read_resume(dir: &Path) -> Result<ResumeState, BundleError> {
    let path = dir.join(RESUME_FILE);
    let state: ResumeState = serde_json::from_slice(&std::fs::read(&path).map_err(|e| error(&path, e))?)
        .map_err(|e| BundleError::Json(path, e.to_string()))?;
    if state.version != 5 {return Err(BundleError::Format(format!("resume version {} (expected 5: EXP-004 source-query training)",state.version)));}
    if state.packing_policy != super::production_packing::PACKING_POLICY {
        return Err(BundleError::Format("checkpoint physical planning/RNG policy differs from this executable".into()));
    }
    Ok(state)
}

unsafe extern "C" {
    fn renameat2(old_dir: i32, old: *const std::ffi::c_char, new_dir: i32, new: *const std::ffi::c_char, flags: u32) -> i32;
}

/// Rename a complete new bundle into place without a missing-latest interval.
fn commit(temp: &Path, target: &Path) -> Result<(), BundleError> {
    if target.exists() {
        let old = CString::new(temp.as_os_str().as_bytes()).map_err(|e| error(temp, e))?;
        let new = CString::new(target.as_os_str().as_bytes()).map_err(|e| error(target, e))?;
        // AT_FDCWD, RENAME_EXCHANGE. Both paths are siblings on the same filesystem.
        let result = unsafe { renameat2(-100, old.as_ptr(), -100, new.as_ptr(), 2) };
        if result != 0 { return Err(error(target, std::io::Error::last_os_error())); }
    } else {
        std::fs::rename(temp, target).map_err(|e| error(target, e))?;
    }
    let parent = target.parent().unwrap_or(Path::new("."));
    File::open(parent).and_then(|f| f.sync_all()).map_err(|e| error(parent, e))?;
    if temp.exists() { std::fs::remove_dir_all(temp).map_err(|e| error(temp, e))?; }
    Ok(())
}

pub fn save_production_bundle(
    root: &Path,
    name: &str,
    model: &RelationExtractor,
    config: &RelationExtractorConfig,
    tokenizer: &TokenizerFiles,
    optimizer: &ModuleOptimizer,
    resume: &ResumeState,
    calibration_rows: Option<&[crate::eval::calibration::CalibrationExample]>,
) -> Result<(), BundleError> {
    assert!(matches!(name, "latest" | "best"));
    if name=="best" && (resume.phase()!=2 || resume.selection_phase!=Some(2) || resume.best_f1.is_none()) {
        return Err(BundleError::Format("deployable best requires a phase-2 extraction-path selection".into()));
    }
    std::fs::create_dir_all(root).map_err(|e| error(root, e))?;
    let temp = root.join(format!(".{name}.tmp"));
    // A failed earlier write never replaced the committed bundle.
    if temp.exists() { std::fs::remove_dir_all(&temp).map_err(|e| error(&temp, e))?; }
    let phase = resume.phase();
    let mut manifest = save_bundle(&temp, model, config, tokenizer, BundleState {
        phase, optimizer_steps: resume.next_step,
    })?;
    let optimizer_path = temp.join(OPTIMIZER_FILE);
    optimizer.save(&optimizer_path).map_err(|e| BundleError::Weights(format!("optimizer: {e:?}")))?;
    let resume_path = temp.join(RESUME_FILE);
    let bytes = serde_json::to_vec_pretty(resume).map_err(|e| BundleError::Json(resume_path.clone(), e.to_string()))?;
    let mut file = File::create(&resume_path).map_err(|e| error(&resume_path, e))?;
    file.write_all(&bytes).map_err(|e| error(&resume_path, e))?;
    manifest.ablation_switches.extend(BTreeMap::from([
        ("rng_stream".into(), "per_optimizer_step_microbatch_host_and_device_seed_v1".into()),
        ("production_data".into(), "prepared_native_ontologies_with_source_specific_negative_semantics".into()),
    ]));
    manifest.ablation_switches.insert("selection_phase".into(),
        resume.selection_phase.map_or_else(||"none".into(),|phase|phase.to_string()));
    manifest.ablation_switches.insert("selection_mode".into(),
        serde_json::to_value(resume.selection_mode).expect("mode serializes").as_str().expect("mode string").into());
    manifest.ablation_switches.insert("selection_metric".into(),"native_validation_extraction_rated_pair_f1".into());
    manifest.ablation_switches.insert("source_query_formula".into(),format!("max({},ceil(tokens*{}/{}))",
        config.denoiser.source_queries.minimum,config.denoiser.source_queries.density_numerator,
        config.denoiser.source_queries.density_denominator));
    for name in [OPTIMIZER_FILE, RESUME_FILE] {
        let path = temp.join(name);
        manifest.files.push(FileChecksum { file: name.into(), sha256: checksum(&path)? });
    }
    let path = temp.join(MANIFEST_FILE);
    std::fs::write(&path, serde_json::to_vec_pretty(&manifest).expect("manifest serializes")).map_err(|e| error(&path, e))?;
    if let Some(rows) = calibration_rows {
        use crate::eval::calibration::{Calibration, CalibrationConfig, write_bundle};
        if phase != 2 { return Err(BundleError::Format("calibration requires phase 2 weights".into())); }
        let hash = manifest.files.iter().find(|file| file.file == super::checkpoint_bundle::WEIGHTS_FILE)
            .expect("weight checksum in bundle").sha256.clone();
        let fitted = Calibration::fit(rows, hash, crate::eval::calibration::posterior_policy_sha256(config), CalibrationConfig::default()).map_err(BundleError::Format)?;
        let report = fitted.report(rows).map_err(BundleError::Format)?;
        write_bundle(&temp, &fitted, &report).map_err(BundleError::Format)?;
    }
    for entry in std::fs::read_dir(&temp).map_err(|e| error(&temp, e))? {
        let path = entry.map_err(|e| error(&temp, e))?.path();
        OpenOptions::new().read(true).open(&path).and_then(|f| f.sync_all()).map_err(|e| error(&path, e))?;
    }
    File::open(&temp).and_then(|f| f.sync_all()).map_err(|e| error(&temp, e))?;
    commit(&temp, &root.join(name))
}

#[cfg(test)]
#[path="production_a5_learning_rate_tests.rs"]
mod a5_learning_rate_tests;

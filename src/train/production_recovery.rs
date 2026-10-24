//! Splittable allocation refusals retry before the optimizer; poisoned CUDA contexts stop immediately.
//! Failed attempts drop all gradients and forward graphs before pool cleanup and device checks.
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use parking_lot::Mutex;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::production_data::ProductionExample;
use super::production_packing::{MicrobatchLimits,PlannedMicrobatch};
use burn::{Tensor, module::{Module, ModuleVisitor, Param}, optim::GradientsParams};

fn assert_gradient_shape<const D:usize>(parameter:&Param<Tensor<D>>,gradient:&Tensor<D>) {
    #[cfg(any(test,debug_assertions))]
    assert_eq!(gradient.dims(),parameter.dims(),
        "parameter gradient shape differs before accumulation or buffer resolution: {:?}",parameter.id);
    #[cfg(not(any(test,debug_assertions)))]
    let _=(parameter,gradient);
}

/// Debug/test host metadata checks only; release training adds no traversal or synchronization.
pub(crate) fn assert_gradient_shapes(model:&impl Module,grads:&GradientsParams) {
    #[cfg(any(test,debug_assertions))]
    {
        struct Shapes<'a>(&'a GradientsParams);
        impl ModuleVisitor for Shapes<'_> {
            fn visit_float<const D:usize>(&mut self,parameter:&Param<Tensor<D>>) {
                if let Some(gradient)=self.0.get::<D>(parameter.id) {
                    assert_gradient_shape(parameter,&gradient);
                }
            }
        }
        model.visit(&mut Shapes(grads));
    }
    #[cfg(not(any(test,debug_assertions)))]
    let _=(model,grads);
}

// Production uses one fused Cube backend (CUDA or Vulkan). Resolve gradient IR without copying
// values to the host, then check the actual output handles: device synchronization alone cannot report
// deferred allocation failures recorded on these buffers.
struct GradientBuffers<'a> { grads:&'a GradientsParams,tensors:Vec<burn::backend::wgpu::CubeTensor> }
impl ModuleVisitor for GradientBuffers<'_> {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        if let Some(gradient)=self.grads.get::<D>(param.id) {
            assert_gradient_shape(param,&gradient);
            let fused=gradient.inner().try_into_primitive::<burn::backend::fusion::Fusion<burn::backend::wgpu::CubeBackend>>()
                .expect("production gradient must use the fused Cube backend");
            let tensor=fused.client.clone().resolve_tensor_float::<burn::backend::wgpu::CubeBackend>(fused);
            self.tensors.push(tensor);
        }
    }
}

struct ParameterBuffers(Vec<burn::backend::wgpu::CubeTensor>);
impl ModuleVisitor for ParameterBuffers {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        let fused=param.val().inner().try_into_primitive::<burn::backend::fusion::Fusion<burn::backend::wgpu::CubeBackend>>()
            .expect("production parameter must use the fused Cube backend");
        self.0.push(fused.client.clone().resolve_tensor_float::<burn::backend::wgpu::CubeBackend>(fused));
    }
    fn visit_int<const D:usize>(&mut self,param:&Param<Tensor<D,burn::tensor::Int>>) {
        let fused=param.val().try_into_primitive::<burn::backend::fusion::Fusion<burn::backend::wgpu::CubeBackend>>()
            .expect("production integer parameter must use the fused Cube backend");
        self.0.push(fused.client.clone().resolve_tensor_int::<burn::backend::wgpu::CubeBackend>(fused));
    }
    fn visit_bool<const D:usize>(&mut self,param:&Param<Tensor<D,burn::tensor::Bool>>) {
        let fused=param.val().try_into_primitive::<burn::backend::fusion::Fusion<burn::backend::wgpu::CubeBackend>>()
            .expect("production boolean parameter must use the fused Cube backend");
        self.0.push(fused.client.clone().resolve_tensor_bool::<burn::backend::wgpu::CubeBackend>(fused));
    }
}

pub const JOURNAL_FILE: &str = "allocation-recovery.json";
pub const RECOVERABLE_EXIT: i32 = 70;
pub const UNRECORDED_EXIT: i32 = 78;
pub const CURRENT_BATCH_FILE:&str="current-batch.json";
pub const FATAL_CUDA_PREFIX:&str="fatal CUDA execution:";

#[derive(Clone,Copy,Serialize)]
pub(crate) struct AllocationMemory {
    committed_bytes:u64,peak_committed_bytes:u64,reserved_bytes:u64,peak_reserved_bytes:u64,
}

/// Host atomic loads only; take the snapshot before every attempt, serialize only after refusal.
pub(crate) fn allocation_memory_usage()->Option<AllocationMemory> {
    #[cfg(feature="cuda")]
    {
        let usage=burn::cubecl::cuda::cuda_memory_usage();
        Some(AllocationMemory {committed_bytes:usage.committed_bytes,peak_committed_bytes:usage.peak_committed_bytes,
            reserved_bytes:usage.reserved_bytes,peak_reserved_bytes:usage.peak_reserved_bytes})
    }
    #[cfg(not(feature="cuda"))]
    {None}
}

#[derive(Serialize)]
struct CurrentBatch<'a> {
    process_id:u32,step:usize,batch_hash:&'a str,documents:usize,
    placement:&'a [Vec<usize>],tokens_per_row:usize,queries_per_row:usize,
}

fn write_current_batch(path:&Path,temp:&Path,record:&CurrentBatch<'_>)->Result<(),String> {
    let bytes=serde_json::to_vec(record).map_err(|error|error.to_string())?;
    fs::write(temp,bytes).map_err(|error|format!("{}: {error}",temp.display()))?;
    fs::rename(temp,path).map_err(|error|format!("{}: {error}",path.display()))
}

/// Host-only evidence: never load, replace or serialize model/optimizer tensors after a CUDA fault.
pub fn record_cuda_failure(output:&Path,reason:&str,failed_process:u32)->Result<PathBuf,String> {
    fs::create_dir_all(output).map_err(|error|error.to_string())?;
    let current=output.join(CURRENT_BATCH_FILE);
    let batch:Option<serde_json::Value>=match File::open(&current) {
        Ok(file)=>Some(serde_json::from_reader(file).map_err(|error|format!("{}: {error}",current.display()))?),
        Err(error) if error.kind()==std::io::ErrorKind::NotFound=>None,
        Err(error)=>return Err(format!("{}: {error}",current.display())),
    };
    let matches=batch.as_ref().is_some_and(|record|record["process_id"].as_u64()==Some(u64::from(failed_process)));
    let event=serde_json::json!({"kind":"fatal_cuda_failure","failed_process_id":failed_process,"reason":reason,
        "batch_identity":batch,"batch_record_matches_failed_process":matches,
        "latest_checkpoint":output.join("latest"),"action":"stop without GPU access or replay"});
    for suffix in 0usize.. {
        let path=output.join(format!("cuda-failure-{failed_process}-{suffix}.json"));
        match fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut file)=>{
                serde_json::to_writer(&mut file,&event).map_err(|error|error.to_string())?;
                file.write_all(b"\n").and_then(|_|file.sync_all()).map_err(|error|error.to_string())?;
                return Ok(path);
            }
            Err(error) if error.kind()==std::io::ErrorKind::AlreadyExists=>continue,
            Err(error)=>return Err(format!("{}: {error}",path.display())),
        }
    }
    unreachable!("a finite directory cannot occupy every failure suffix")
}

static CUDA_FAILURE_OUTPUT:Mutex<Option<PathBuf>>=Mutex::new(None);

/// Install before device creation, so initialization faults also receive the terminal exit status.
pub fn install_cuda_failure_hook(output:&Path) {
    *CUDA_FAILURE_OUTPUT.lock()=Some(output.to_owned());
    std::sync::LazyLock::force(&RECOVERY_HOOK);
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BatchRecovery {
    pub step: usize,
    pub max_documents: usize,
    pub reason: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecoveryJournal {
    pub batches: BTreeMap<String, BatchRecovery>,
    pub skipped_documents: BTreeMap<String, String>,
}

impl RecoveryJournal {
    pub fn read(path: Option<&Path>) -> Result<Self, String> {
        let Some(path) = path else { return Ok(Self::default()); };
        match fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|error| format!("{}: {error}", path.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(format!("{}: {error}", path.display())),
        }
    }

    pub fn merge(&mut self, other: Self) -> Result<(), String> {
        if self.batches.values().any(|entry| entry.max_documents == 0) {
            return Err("allocation recovery document limit must be positive".into());
        }
        for (hash, entry) in other.batches {
            if entry.max_documents == 0 { return Err("allocation recovery document limit must be positive".into()); }
            match self.batches.get_mut(&hash) {
                Some(existing) if existing.max_documents > entry.max_documents => *existing = entry,
                None => { self.batches.insert(hash, entry); }
                _ => {}
            }
        }
        self.skipped_documents.extend(other.skipped_documents);
        Ok(())
    }

    pub fn has_progressed_from(&self, previous: &Self) -> bool {
        self.skipped_documents.keys().any(|hash| !previous.skipped_documents.contains_key(hash))
            || self.batches.iter().any(|(hash, entry)| previous.batches.get(hash)
                .is_none_or(|old| entry.max_documents < old.max_documents))
    }

    fn write(&self, path: &Path) -> Result<(), String> {
        let parent = path.parent().ok_or("allocation recovery journal has no parent")?;
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        let temporary = path.with_extension("json.tmp");
        let mut file = File::create(&temporary).map_err(|error| error.to_string())?;
        file.write_all(&serde_json::to_vec_pretty(self).map_err(|error| error.to_string())?)
            .and_then(|_| file.sync_all()).map_err(|error| error.to_string())?;
        fs::rename(&temporary, path).map_err(|error| error.to_string())?;
        File::open(parent).and_then(|directory| directory.sync_all()).map_err(|error| error.to_string())
    }

    fn record(&mut self, active: &ActiveBatch, reason: &str) -> serde_json::Value {
        if let Some(document) = &active.single_document {
            self.skipped_documents.insert(document.clone(), reason.into());
            serde_json::json!({"kind":"oom_recovery","action":"exclude_irreducible_document_on_replay",
                "step":active.step,"batch_hash":active.hash,"document_hash":document,"reason":reason})
        } else {
            let limit = (active.documents / 2).max(1);
            self.batches.insert(active.hash.clone(), BatchRecovery {step:active.step,max_documents:limit,reason:reason.into()});
            serde_json::json!({"kind":"oom_recovery","action":"split_logical_batch_on_replay",
                "step":active.step,"batch_hash":active.hash,"failed_microbatch_documents":active.documents,
                "max_documents_per_microbatch":limit,"reason":reason})
        }
    }
}

fn hash_example(digest: &mut Sha256, example: &ProductionExample) {
    for value in [&example.record.source, &example.record.language, &example.record.id, &example.record.text] {
        digest.update((value.len() as u64).to_le_bytes());
        digest.update(value.as_bytes());
    }
}

struct HashWriter<'a>(&'a mut Sha256);
impl Write for HashWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
}

pub fn batch_identity(examples: &[ProductionExample]) -> String {
    let mut digest = Sha256::new();
    for example in examples { hash_example(&mut digest, example); }
    dre_text::source::sha256_hex(&digest.finalize().into())
}

pub fn document_identity(example: &ProductionExample) -> String {
    let mut digest = Sha256::new();
    // Include annotation geometry/labels: equal text or IDs do not imply equal memory requirements.
    serde_json::to_writer(HashWriter(&mut digest), &example.record).expect("record identity serialization");
    dre_text::source::sha256_hex(&digest.finalize().into())
}

fn remap_replanned_microbatch(mut plan:PlannedMicrobatch,documents:&[usize],lengths:&[usize],candidates:&[usize])
    ->Result<PlannedMicrobatch,String> {
    #[cfg(any(test,debug_assertions))]
    {
        if documents.len()!=lengths.len()||documents.len()!=candidates.len() {
            return Err("replanned document mapping and resource counts have different lengths".into());
        }
        if plan.placement.is_empty()||plan.tokens==0
            ||plan.placement.len().checked_mul(plan.tokens).is_none_or(|area|area>i32::MAX as usize)
            ||plan.placement.len().checked_mul(plan.slots_per_row).is_none_or(|area|area>i32::MAX as usize) {
            return Err("replanned physical token/query axes exceed host-to-device index representation".into());
        }
        for (row,indices) in plan.placement.iter().enumerate() {
            let mut tokens=0usize;let mut slots=0usize;
            for &index in indices {
                let length=lengths.get(index).ok_or_else(||format!(
                    "replanned row {row} local document index {index} is outside chunk length {}",documents.len()))?;
                tokens=tokens.checked_add(*length).ok_or("replanned row token count overflows usize")?;
                slots=slots.checked_add(candidates[index]).ok_or("replanned row query count overflows usize")?;
            }
            if tokens>plan.tokens||slots>plan.slots_per_row {
                return Err(format!("replanned row {row} needs {tokens} tokens/{slots} queries but axes are {}/{}",
                    plan.tokens,plan.slots_per_row));
            }
        }
    }
    #[cfg(not(any(test,debug_assertions)))]
    let _=(lengths,candidates);
    for index in plan.placement.iter_mut().flatten() { *index=documents[*index]; }
    Ok(plan)
}

pub fn constrain_plans(plans: Vec<PlannedMicrobatch>, examples: &[ProductionExample], limits: &MicrobatchLimits,
    recovery:Option<&BatchRecovery>,configured_limit:Option<usize>,slot_count:impl Fn(usize)->usize,
    planner:fn(&[usize],&[usize],&MicrobatchLimits)->Result<Vec<PlannedMicrobatch>,String>)->Result<Vec<PlannedMicrobatch>,String> {
    debug_assert!(plans.iter().flat_map(|plan|plan.placement.iter().flatten()).all(|&index|index<examples.len()),
        "physical plan document index is outside the logical batch");
    if configured_limit==Some(0)||recovery.is_some_and(|entry|entry.max_documents==0) {
        return Err("physical microbatch document limit must be positive".into());
    }
    let limit=match (configured_limit,recovery.map(|entry|entry.max_documents)) {
        (Some(configured),Some(recovered))=>configured.min(recovered),
        (Some(limit),None)|(None,Some(limit))=>limit,
        (None,None)=>return Ok(plans),
    };
    let mut result = Vec::new();
    for plan in plans {
        if plan.placement.iter().map(Vec::len).sum::<usize>() <= limit {
            result.push(plan);
            continue;
        }
        let documents: Vec<_> = plan.placement.into_iter().flatten().collect();
        for chunk in documents.chunks(limit) {
            let lengths: Vec<_> = chunk.iter().map(|&index| examples[index].tokenized.len()).collect();
            let candidates: Vec<_> = chunk.iter().map(|&index|slot_count(index)).collect();
            for split in planner(&lengths,&candidates,limits)? {
                result.push(remap_replanned_microbatch(split,chunk,&lengths,&candidates)?);
            }
        }
    }
    Ok(result)
}

struct ActiveBatch {
    hash: String,
    step: usize,
    documents: usize,
    single_document: Option<String>,
}

struct RecoveryContext {
    path: PathBuf,
    current_batch:PathBuf,
    current_batch_temp:PathBuf,
    journal: Mutex<RecoveryJournal>,
    active: Mutex<Option<ActiveBatch>>,
    attempt_thread: Mutex<Option<std::thread::ThreadId>>,
    split_batch: Mutex<Option<(usize,String)>>,
}

impl RecoveryContext {
    fn needs_fresh_process(&self,active:&ActiveBatch)->bool {
        active.single_document.is_some()&&self.split_batch.lock().as_ref()
            .is_some_and(|(step,hash)|*step==active.step&&*hash==active.hash)
    }

    fn exit_before_exclusion(&self,active:&ActiveBatch,reason:&str)->! {
        eprintln!("{}",serde_json::json!({"kind":"oom_recovery","action":"retry_single_document_in_fresh_process",
            "step":active.step,"batch_hash":active.hash,"document_hash":active.single_document,"reason":reason}));
        std::process::exit(RECOVERABLE_EXIT);
    }
}

static CURRENT_RECOVERY: Mutex<Option<Arc<RecoveryContext>>> = Mutex::new(None);
static RECOVERY_HOOK: std::sync::LazyLock<()> = std::sync::LazyLock::new(|| {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        previous(info);
        let message = info.to_string();
        if is_fatal_cuda_error(&message) {
            let output=CURRENT_RECOVERY.lock().as_ref().and_then(|context|context.path.parent().map(Path::to_owned))
                .or_else(||CUDA_FAILURE_OUTPUT.lock().clone());
            if let Some(output)=output {
                match record_cuda_failure(&output,&message,std::process::id()) {
                    Ok(path)=>eprintln!("CUDA failure evidence: {}",path.display()),
                    Err(error)=>eprintln!("Cannot preserve CUDA failure evidence: {error}"),
                }
            }
            eprintln!("{FATAL_CUDA_PREFIX} stopping without replay; latest checkpoint is unchanged");
            std::process::exit(UNRECORDED_EXIT);
        }
        if !is_allocation_refusal(&message) { return; }
        let Some(context) = CURRENT_RECOVERY.lock().clone() else { return; };
        let active = context.active.lock();
        let Some(active) = active.as_ref() else {
            eprintln!("Allocation refusal outside a training microbatch; stopping without automatic retry");
            std::process::exit(UNRECORDED_EXIT);
        };
        // Allocation errors belong to failed buffers, not the device. Only a complete
        // pre-optimizer attempt may unwind and discard them; other callers still replay.
        if *context.attempt_thread.lock()==Some(std::thread::current().id()) && active.documents>1 {
            return;
        }
        if context.needs_fresh_process(active) {context.exit_before_exclusion(active,&message);}
        let mut journal = context.journal.lock();
        let event = journal.record(active, &message);
        if let Err(error) = journal.write(&context.path) {
            eprintln!("Cannot persist allocation recovery: {error}");
            std::process::exit(UNRECORDED_EXIT);
        }
        eprintln!("{event}");
        // Single-document failures and work outside the attempt still replay in a fresh process.
        std::process::exit(RECOVERABLE_EXIT);
    }));
});

pub struct AllocationRecovery {
    context: Arc<RecoveryContext>,
}

pub(crate) enum AllocationAttempt<T> {
    Complete(T),
    Replan(serde_json::Value),
}

struct CatchingAttempt<'a>(&'a Mutex<Option<std::thread::ThreadId>>);
impl Drop for CatchingAttempt<'_> {
    fn drop(&mut self) { *self.0.lock()=None; }
}

fn panic_message(payload:&(dyn std::any::Any+Send))->Option<&str> {
    payload.downcast_ref::<String>().map(String::as_str)
        .or_else(||payload.downcast_ref::<&'static str>().copied())
}

impl AllocationRecovery {
    pub fn install(path: PathBuf, journal: RecoveryJournal) -> Self {
        install_cuda_failure_hook(path.parent().unwrap_or_else(||Path::new(".")));
        let current_batch=path.with_file_name(CURRENT_BATCH_FILE);
        let current_batch_temp=current_batch.with_extension("json.tmp");
        let context = Arc::new(RecoveryContext {path,current_batch,current_batch_temp,journal:Mutex::new(journal),
            active:Mutex::new(None),attempt_thread:Mutex::new(None),split_batch:Mutex::new(None)});
        *CURRENT_RECOVERY.lock() = Some(Arc::clone(&context));
        std::sync::LazyLock::force(&RECOVERY_HOOK);
        Self { context }
    }

    pub(crate) fn batch_limit(&self,hash:&str)->Option<BatchRecovery> {
        self.context.journal.lock().batches.get(hash).cloned()
    }

    pub(crate) fn journal(&self)->RecoveryJournal {self.context.journal.lock().clone()}

    /// The closure owns every temporary tensor and accumulated gradient. Its unwind must
    /// finish before cleanup, and no optimizer operation may be inside this closure.
    pub(crate) fn attempt<T>(&self,run:impl FnOnce()->Result<T,String>)->Result<AllocationAttempt<T>,String> {
        let previous=self.context.attempt_thread.lock().replace(std::thread::current().id());
        assert!(previous.is_none(),"nested allocation attempt");
        let catching=CatchingAttempt(&self.context.attempt_thread);
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
        drop(catching);
        let reason=match result {
            Ok(Ok(value))=>{self.leave();return Ok(AllocationAttempt::Complete(value));},
            Ok(Err(reason))=>reason,
            Err(payload)=>{
                let recoverable=panic_message(payload.as_ref())
                    .is_some_and(|message|is_allocation_refusal(message)&&!is_fatal_cuda_error(message));
                if !recoverable {std::panic::resume_unwind(payload);}
                panic_message(payload.as_ref()).expect("classified string panic").to_owned()
            }
        };
        if !is_allocation_refusal(&reason)||is_fatal_cuda_error(&reason) {
            self.leave();
            return Err(reason);
        }
        let active=self.context.active.lock();
        let active=active.as_ref().ok_or_else(||format!(
            "{FATAL_CUDA_PREFIX} allocation refusal outside an attributed microbatch: {reason}"))?;
        if self.context.needs_fresh_process(active) {self.context.exit_before_exclusion(active,&reason);}
        let mut journal=self.context.journal.lock();
        let mut event=journal.record(active,&reason);
        journal.write(&self.context.path).map_err(|error|format!(
            "{FATAL_CUDA_PREFIX} cannot persist allocation recovery: {error}"))?;
        if active.single_document.is_some() {
            eprintln!("{event}");
            std::process::exit(RECOVERABLE_EXIT);
        }
        *self.context.split_batch.lock()=Some((active.step,active.hash.clone()));
        event["action"]=serde_json::json!("split_logical_batch_in_process");
        eprintln!("{event}");
        Ok(AllocationAttempt::Replan(event))
    }

    /// Called only after the attempt closure and all its tensors have been dropped.
    /// Drain fusion after freeing abandoned autodiff branches, release all CubeCL stream
    /// pools, then check retained parameters as well as the device's execution status.
    pub(crate) fn release_failed_attempt(&self,model:&impl Module,device:&burn::prelude::Device)->Result<(),String> {
        self.leave();
        device.memory_cleanup();
        let plain=device.clone().without_autodiff();
        plain.sync().map_err(|error|format!("{FATAL_CUDA_PREFIX} fusion/device check after allocation refusal: {error}"))?;
        if let burn::backend::DispatchDevice::Cube(raw)=plain.as_dispatch() {
            raw.client().memory_cleanup().map_err(|error|format!(
                "{FATAL_CUDA_PREFIX} pool cleanup after allocation refusal: {error}"))?;
            let mut buffers=ParameterBuffers(Vec::new());
            model.visit(&mut buffers);
            if let Some(first)=buffers.0.first() {
                burn::cubecl::future::block_on(first.client.sync_buffers(buffers.0.iter().map(|tensor|&tensor.handle)))
                    .map_err(|error|format!("{FATAL_CUDA_PREFIX} retained parameters after allocation refusal: {error}"))?;
            }
        }
        plain.sync().map_err(|error|format!("{FATAL_CUDA_PREFIX} device check after pool cleanup: {error}"))
    }

    pub fn enter(&self, hash: &str, step: usize, plan: &PlannedMicrobatch, examples: &[ProductionExample]) {
        let count = plan.placement.iter().map(Vec::len).sum();
        let single_document = if count == 1 {
            Some(document_identity(&examples[*plan.placement.iter().flatten().next().expect("nonempty microbatch")]))
        } else { None };
        write_current_batch(&self.context.current_batch,&self.context.current_batch_temp,&CurrentBatch {
            process_id:std::process::id(),step,batch_hash:hash,documents:count,placement:&plan.placement,
            tokens_per_row:plan.tokens,queries_per_row:plan.slots_per_row,
        }).unwrap_or_else(|error|panic!("{FATAL_CUDA_PREFIX} cannot preserve batch {hash} at step {step} before execution: {error}"));
        let mut active = self.context.active.lock();
        if let Some(current) = active.as_mut().filter(|current| current.step == step && current.hash == hash) {
            current.documents = count;
            current.single_document = single_document;
        } else {
            *active = Some(ActiveBatch {hash:hash.into(),step,documents:count,single_document});
        }
    }

    pub fn leave(&self) { *self.context.active.lock() = None; }

    /// Finish all backward/accumulation work before releasing physical-batch attribution.
    /// This checks handles without reading gradient values or allocating device buffers.
    pub fn finish_microbatch(&self,model:&impl Module,grads:&GradientsParams) {
        let mut buffers=GradientBuffers {grads,tensors:Vec::with_capacity(grads.len())};
        model.visit(&mut buffers);
        if let Some(first)=buffers.tensors.first() {
            burn::cubecl::future::block_on(first.client.sync_buffers(buffers.tensors.iter().map(|tensor|&tensor.handle)))
                .unwrap_or_else(|error|panic!("backward/accumulated gradient buffers: {error}"));
        }
        self.leave();
    }

    /// AdamW's updated parameters depend on both newly computed moments (and weight decay
    /// reads the parameter), so checking these handles also checks deferred moment failures.
    /// An optimizer failure is not attributable to a document and must not exclude one.
    pub fn finish_optimizer(&self,model:&impl Module) {
        self.leave();
        let mut buffers=ParameterBuffers(Vec::new());
        model.visit(&mut buffers);
        if let Some(first)=buffers.0.first() {
            burn::cubecl::future::block_on(first.client.sync_buffers(buffers.0.iter().map(|tensor|&tensor.handle)))
                .unwrap_or_else(|error|panic!("updated optimizer parameter buffers: {error}"));
        }
    }
}

impl Drop for AllocationRecovery {
    fn drop(&mut self) {
        let mut current = CURRENT_RECOVERY.lock();
        if current.as_ref().is_some_and(|context| Arc::ptr_eq(context, &self.context)) { *current = None; }
    }
}

fn contains_ascii_case(message:&str,needle:&str)->bool {
    message.as_bytes().windows(needle.len()).any(|part|part.eq_ignore_ascii_case(needle.as_bytes()))
}

pub fn is_fatal_cuda_error(message:&str)->bool {
    [FATAL_CUDA_PREFIX,"cuda_error_illegal_address","cuda_error_launch_failed","cuda_error_assert",
        "cuda_error_context_is_destroyed","cuda_error_launch_timeout","cuda_error_unknown",
        "cuda_error_ecc_uncorrectable","cuda_error_hardware_stack_error","cuda_error_illegal_instruction",
        "cuda_error_misaligned_address","cuda_error_invalid_address_space","cuda_error_invalid_pc",
        "an illegal memory access was encountered","device-side assert triggered",
        "cuda context is poisoned","cuda context poisoned","cuda context has been destroyed",
        "cuda server is poisoned","cuda server poisoned","gpu server panicked","gpu server is poisoned",
        "devicepoisoned","device is poisoned"]
        .iter().any(|needle|contains_ascii_case(message,needle))
}

pub(crate) fn is_allocation_refusal(message: &str) -> bool {
    ["out of device memory","outofmemory","cuda_error_out_of_memory"].iter().any(|needle|
        message.as_bytes().windows(needle.len()).any(|part|part.eq_ignore_ascii_case(needle.as_bytes())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_fault_classifier_separates_execution_errors_from_allocation_refusals_cpu() {
        for message in ["CUDA_ERROR_ILLEGAL_ADDRESS","cuda_error_launch_failed","CUDA_ERROR_CONTEXT_IS_DESTROYED",
            "CUDA context is poisoned","DevicePoisoned","an illegal memory access was encountered",
            "CUDA_ERROR_ECC_UNCORRECTABLE","CUDA_ERROR_HARDWARE_STACK_ERROR","CUDA_ERROR_ILLEGAL_INSTRUCTION",
            "CUDA_ERROR_MISALIGNED_ADDRESS","CUDA_ERROR_INVALID_ADDRESS_SPACE","CUDA_ERROR_INVALID_PC",
            "out of device memory; CUDA_ERROR_ILLEGAL_ADDRESS"] {
            assert!(is_fatal_cuda_error(message),"{message}");
        }
        for message in ["CUDA_ERROR_OUT_OF_MEMORY","out of device memory allocating 64 bytes",
            "nonfinite gradient norm","Mutex is poisoned","ordinary input error"] {
            assert!(!is_fatal_cuda_error(message),"{message}");
        }
    }

    #[test]
    fn cuda_fault_hook_child() {
        let Some(root)=std::env::var_os("DRE_CUDA_FAULT_TEST_ROOT") else {return;};
        let root=PathBuf::from(root);
        let path=root.join(JOURNAL_FILE);
        let recovery=AllocationRecovery::install(path.clone(),RecoveryJournal::read(Some(&path)).unwrap());
        let placement=vec![vec![0],vec![1]];
        write_current_batch(&recovery.context.current_batch,&recovery.context.current_batch_temp,&CurrentBatch {
            process_id:std::process::id(),step:5438,batch_hash:"failed-batch-5438",documents:2,
            placement:&placement,tokens_per_row:512,queries_per_row:1024,
        }).unwrap();
        *recovery.context.active.lock()=Some(ActiveBatch {
            hash:"failed-batch-5438".into(),step:5438,documents:2,single_document:None,
        });
        panic!("{}",std::env::var("DRE_CUDA_FAULT_TEST_MESSAGE").unwrap());
    }

    #[test]
    fn cuda_fault_hook_preserves_latest_and_batch_identity_without_recovery_changes_cpu() {
        let root=std::env::temp_dir().join(format!("dre-cuda-fatal-hook-{}",std::process::id()));
        fs::create_dir(&root).unwrap();
        for (index,message) in ["CUDA_ERROR_ILLEGAL_ADDRESS","CUDA context is poisoned",
            "out of device memory allocating 64 bytes; CUDA_ERROR_ILLEGAL_ADDRESS"].into_iter().enumerate() {
            let output=root.join(index.to_string());fs::create_dir(&output).unwrap();
            fs::create_dir(output.join("latest")).unwrap();
            let checkpoint=b"last committed checkpoint bytes";
            fs::write(output.join("latest").join("checkpoint-marker"),checkpoint).unwrap();
            let journal=RecoveryJournal {batches:BTreeMap::from([("failed-batch-5438".into(),
                BatchRecovery {step:5438,max_documents:32,reason:"previous actual allocation refusal".into()})]),
                skipped_documents:BTreeMap::new()};
            journal.write(&output.join(JOURNAL_FILE)).unwrap();
            let journal_before=fs::read(output.join(JOURNAL_FILE)).unwrap();
            let child=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","train::production_recovery::tests::cuda_fault_hook_child","--nocapture"])
                .env("DRE_CUDA_FAULT_TEST_ROOT",&output).env("DRE_CUDA_FAULT_TEST_MESSAGE",message)
                .output().unwrap();
            assert_eq!(child.status.code(),Some(UNRECORDED_EXIT),"{}",String::from_utf8_lossy(&child.stderr));
            assert_eq!(fs::read(output.join("latest").join("checkpoint-marker")).unwrap(),checkpoint);
            assert_eq!(fs::read(output.join(JOURNAL_FILE)).unwrap(),journal_before,
                "a CUDA execution failure must not split, exclude, or advance allocation recovery");
            let failures=fs::read_dir(&output).unwrap().filter_map(Result::ok)
                .filter(|entry|entry.file_name().to_string_lossy().starts_with("cuda-failure-"))
                .collect::<Vec<_>>();
            assert_eq!(failures.len(),1);
            let failure:serde_json::Value=serde_json::from_reader(File::open(failures[0].path()).unwrap()).unwrap();
            assert_eq!(failure["kind"],"fatal_cuda_failure");
            assert_eq!(failure["batch_identity"]["batch_hash"],"failed-batch-5438");
            assert_eq!(failure["batch_identity"]["step"],5438);
            assert_eq!(failure["batch_identity"]["placement"],serde_json::json!([[0],[1]]));
            assert_eq!(failure["batch_record_matches_failed_process"],true);
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn exp004_replanned_microbatch_rejects_invalid_local_indices_and_axes_cpu() {
        let plan=PlannedMicrobatch {placement:vec![vec![0],vec![1],vec![],vec![]],
            tokens:256,slots_per_row:128,oversized_document:false};
        let documents=[9,3];let lengths=[100,200];let queries=[65,100];
        let mapped=remap_replanned_microbatch(plan.clone(),&documents,&lengths,&queries).unwrap();
        assert_eq!(mapped.placement,vec![vec![9],vec![3],vec![],vec![]]);
        assert_eq!(mapped.tokens,plan.tokens);assert_eq!(mapped.slots_per_row,plan.slots_per_row);
        let mut invalid=plan.clone();invalid.placement[1][0]=2;
        assert!(remap_replanned_microbatch(invalid,&documents,&lengths,&queries).unwrap_err()
            .contains("local document index 2"));
        let mut invalid=plan.clone();invalid.tokens=128;
        assert!(remap_replanned_microbatch(invalid,&documents,&lengths,&queries).unwrap_err().contains("needs 200 tokens"));
        let mut invalid=plan.clone();invalid.slots_per_row=64;
        assert!(remap_replanned_microbatch(invalid,&documents,&lengths,&queries).unwrap_err().contains("65 queries"));
        let mut invalid=plan;invalid.slots_per_row=i32::MAX as usize;
        assert!(remap_replanned_microbatch(invalid,&documents,&lengths,&queries).unwrap_err()
            .contains("index representation"));
    }

    #[test]
    #[should_panic(expected="parameter gradient shape differs")]
    fn exp004_gradient_shape_guard_rejects_broadcastable_wrong_parameter_dimensions_cpu() {
        let device=burn::prelude::Device::ndarray();
        let model=burn::nn::LinearConfig::new(3,2).with_bias(false).init(&device);
        let mut gradients=GradientsParams::new();
        gradients.register(model.weight.id,Tensor::<2>::zeros([1,2],&device));
        assert_gradient_shapes(&model,&gradients);
    }

    #[test]
    fn exp004_gradient_accumulation_drain_and_restore_preserves_different_batch_shapes_cpu() {
        use burn::optim::GradientsAccumulator;
        use burn::prelude::{Device,TensorData};
        let device=Device::ndarray().autodiff();
        let model=burn::nn::LinearConfig::new(3,2).with_bias(false)
            .with_initializer(burn::nn::Initializer::Constant {value:0.25}).init(&device);
        let episode=|rows:usize|model.forward(Tensor::<2>::from_data(
            TensorData::new((0..rows*3).map(|index|index as f32*0.5+0.5).collect::<Vec<_>>(),[rows,3]),&device)).square().sum();
        let expected=GradientsParams::from_grads((episode(3)+episode(1)).backward(),&model);
        let mut accumulated=GradientsAccumulator::new();
        assert_gradient_shapes(&model,&GradientsParams::new());
        for rows in [3,1] {
            let gradients=GradientsParams::from_grads(episode(rows).backward(),&model);
            assert_gradient_shapes(&model,&gradients);
            accumulated.accumulate(&model,gradients);
            let drained=accumulated.grads();
            assert_gradient_shapes(&model,&drained);
            assert!(accumulated.grads().is_empty(),"native drain must reset state before buffer inspection");
            accumulated.accumulate(&model,drained);
        }
        let actual=accumulated.grads();
        assert_eq!(actual.get::<2>(model.weight.id).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),
            expected.get::<2>(model.weight.id).unwrap().to_data().try_to_vec_as::<f32>().unwrap());
    }

    #[test]
    fn merge_is_monotone_and_refuses_zero_document_plans() {
        let mut journal = RecoveryJournal::default();
        for limit in [8, 4, 6, 1] {
            let mut update = RecoveryJournal::default();
            update.batches.insert("batch".into(), BatchRecovery {step:7,max_documents:limit,reason:"test refusal".into()});
            journal.merge(update).unwrap();
        }
        assert_eq!(journal.batches["batch"].max_documents, 1);
        let mut unchanged = journal.clone();
        unchanged.batches.get_mut("batch").unwrap().reason = "different traceback, same unsafe plan".into();
        assert!(!unchanged.has_progressed_from(&journal));
        unchanged.skipped_documents.insert("document".into(), "isolated refusal".into());
        assert!(unchanged.has_progressed_from(&journal));
        let mut invalid = RecoveryJournal::default();
        invalid.batches.insert("batch".into(), BatchRecovery {step:7,max_documents:0,reason:"invalid".into()});
        assert!(journal.merge(invalid).is_err());
    }

    #[test]
    fn allocation_hook_child() {
        let Ok(path) = std::env::var("DRE_RECOVERY_TEST_JOURNAL") else { return; };
        let path = PathBuf::from(path);
        let journal = RecoveryJournal::read(Some(&path)).unwrap();
        let recovery = AllocationRecovery::install(path, journal);
        let singleton = std::env::var_os("DRE_RECOVERY_TEST_SINGLETON").is_some();
        *recovery.context.active.lock() = Some(ActiveBatch {
            hash:"batch".into(),step:7,documents:if singleton {1} else {8},
            single_document:singleton.then(|| "document".into()),
        });
        panic!("Several failures at once\nCaused by:\nout of device memory allocating 2584739840 bytes");
    }

    #[test]
    fn fatal_refusal_persists_retry_then_single_document_exclusion() {
        let root = std::env::temp_dir().join(format!("dre-oom-recovery-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let path = root.join(JOURNAL_FILE);
        let execute = |singleton| {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args(["--exact","train::production_recovery::tests::allocation_hook_child","--nocapture"])
                .env("DRE_RECOVERY_TEST_JOURNAL", &path);
            if singleton { command.env("DRE_RECOVERY_TEST_SINGLETON","1"); }
            let output = command.output().unwrap();
            assert_eq!(output.status.code(), Some(RECOVERABLE_EXIT), "{}", String::from_utf8_lossy(&output.stderr));
        };
        execute(false);
        assert_eq!(RecoveryJournal::read(Some(&path)).unwrap().batches["batch"].max_documents, 4);
        execute(true);
        let saved = RecoveryJournal::read(Some(&path)).unwrap();
        assert!(saved.skipped_documents.contains_key("document"));
        assert_eq!(saved.batches["batch"].max_documents, 4);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn allocator_display_variants_are_recognized_without_masking_other_failures() {
        for message in ["Out of device memory allocating123bytes",
            "out of device memory allocating 2584739840 bytes","OUT OF DEVICE MEMORY",
            "IoError::OutOfMemory","CUDA_ERROR_OUT_OF_MEMORY"] {
            assert!(is_allocation_refusal(message),"{message}");
        }
        for message in ["","CUDA_ERROR_ILLEGAL_ADDRESS","non-finite gradient norm",
            "out of disk space","the bytes were never written"] {
            assert!(!is_allocation_refusal(message),"{message}");
        }
    }
}

#[cfg(test)]
#[path = "production_recovery_regressions.rs"]
mod regressions;

#[cfg(test)]
#[path = "production_allocation_retry_tests.rs"]
mod allocation_retry_tests;

//! Scoped production wall timings/readback counters and opt-in synchronized component diagnostics.
use burn::prelude::*;
use std::sync::LazyLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use std::cell::{Cell,RefCell};
use std::sync::{Arc,atomic::{AtomicU64,Ordering}};
use serde::Serialize;

#[derive(Debug,Clone,Copy,Default,Serialize,PartialEq)]
pub struct ReadbackCounts { pub calls:u64,pub seconds:f64 }

impl ReadbackCounts {
    pub fn since(self,previous:Self)->Self {
        Self {calls:self.calls.saturating_sub(previous.calls),seconds:(self.seconds-previous.seconds).max(0.0)}
    }
}

#[derive(Debug,Clone,Copy,Default,Serialize,PartialEq,Eq)]
pub struct PhaseContext {
    pub step:Option<usize>,pub microbatch:Option<usize>,
    /// One-based attached denoising pass, separate from optimizer step.
    pub denoising_pass:Option<usize>,
}

#[derive(Debug,Serialize)]
pub struct PhaseRecord<'a> {
    pub kind:&'static str,pub phase:&'a str,pub id:u64,pub session_id:u64,pub process_id:u32,
    #[serde(flatten)]
    pub context:PhaseContext,
    pub unix_time:f64,pub wall_seconds:Option<f64>,pub start_sync_seconds:f64,
    pub synchronized:bool,pub panicking:bool,pub sync_error:Option<&'a str>,
    pub readback_calls:u64,pub readback_seconds:f64,
    pub total_readback_calls:u64,pub total_readback_seconds:f64,
    #[serde(skip_serializing_if="Option::is_none")]
    pub values:Option<&'a [f32]>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub counts:Option<&'a [(&'a str,u64)]>,
}

pub type PhaseSink=Arc<dyn for<'a> Fn(&PhaseRecord<'a>)+Send+Sync>;

#[derive(Clone)]
struct ActivePhaseSession {
    context:PhaseContext,synchronize:bool,sink:PhaseSink,id:u64,process_id:u32,
}
thread_local! {
    static READBACK_COUNTS:Cell<ReadbackCounts>=const { Cell::new(ReadbackCounts{calls:0,seconds:0.0}) };
    static PHASE_SESSION:RefCell<Option<ActivePhaseSession>>=const { RefCell::new(None) };
}
static PHASE_ID:AtomicU64=AtomicU64::new(0);

pub fn host_readback_counts()->ReadbackCounts { READBACK_COUNTS.with(Cell::get) }
fn unix_time()->f64 {SystemTime::now().duration_since(UNIX_EPOCH).expect("wall clock").as_secs_f64()}

/// Install an emitting scope. Without a session, phase guards do not resolve devices or tensors.
pub fn phase_session(context:PhaseContext,synchronize:bool,sink:PhaseSink)->PhaseSession {
    let id=SystemTime::now().duration_since(UNIX_EPOCH).expect("wall clock").as_nanos() as u64;
    let session=ActivePhaseSession{context,synchronize,sink,id,process_id:std::process::id()};
    let previous=PHASE_SESSION.with(|slot|slot.replace(Some(session)));
    PhaseSession{previous,id,_thread:std::marker::PhantomData}
}
pub struct PhaseSession {previous:Option<ActivePhaseSession>,id:u64,_thread:std::marker::PhantomData<std::rc::Rc<()>>}
impl PhaseSession {pub fn id(&self)->u64 {self.id}}
impl Drop for PhaseSession {
    fn drop(&mut self){PHASE_SESSION.with(|slot|{slot.replace(self.previous.take());});}
}

/// Nested microbatch/pass metadata; unspecified fields retain enclosing values.
pub fn phase_scope(microbatch:Option<usize>,denoising_pass:Option<usize>)->PhaseScope {
    let previous=PHASE_SESSION.with(|slot|{
        let mut slot=slot.borrow_mut();let session=slot.as_mut()?;
        let previous=session.context;
        if microbatch.is_some(){session.context.microbatch=microbatch;}
        if denoising_pass.is_some(){session.context.denoising_pass=denoising_pass;}
        Some(previous)
    });
    PhaseScope{previous,_thread:std::marker::PhantomData}
}
pub struct PhaseScope {previous:Option<PhaseContext>,_thread:std::marker::PhantomData<std::rc::Rc<()>>}
impl Drop for PhaseScope {
    fn drop(&mut self){
        if let Some(previous)=self.previous {
            PHASE_SESSION.with(|slot|{if let Some(session)=slot.borrow_mut().as_mut(){session.context=previous;}});
        }
    }
}

fn emit(session:&ActivePhaseSession,kind:&'static str,phase:&str,id:u64,measurement:Option<PhaseMeasurement>,
    start_sync_seconds:f64,sync_error:Option<&str>,values:Option<&[f32]>,workload:Option<&[(&str,u64)]>) {
    let total=host_readback_counts();let counts=measurement.map_or(ReadbackCounts::default(),|value|value.readbacks);
    (session.sink)(&PhaseRecord{kind,phase,id,session_id:session.id,process_id:session.process_id,context:session.context,
        unix_time:unix_time(),wall_seconds:measurement.map(|value|value.wall_seconds),start_sync_seconds,
        synchronized:session.synchronize,panicking:std::thread::panicking(),sync_error,
        readback_calls:counts.calls,readback_seconds:counts.seconds,total_readback_calls:total.calls,
        total_readback_seconds:total.seconds,values,counts:workload});
}

/// Emit already-computed host metrics immediately, without allocating or downloading tensors.
pub fn phase_values(name:&str,values:&[f32]) {
    let session=PHASE_SESSION.with(|slot|slot.borrow().clone());
    if let Some(session)=session {
        emit(&session,"phase_values",name,PHASE_ID.fetch_add(1,Ordering::Relaxed),None,0.0,None,Some(values),None);
    }
}

/// Emit exact named host workload counts through the existing phase sink.
/// The borrowed pairs need no tensor download, device resolution or map allocation.
pub fn phase_counts(name:&str,counts:&[(&str,u64)]) {
    let session=PHASE_SESSION.with(|slot|slot.borrow().clone());
    if let Some(session)=session {
        emit(&session,"phase_counts",name,PHASE_ID.fetch_add(1,Ordering::Relaxed),None,0.0,None,None,Some(counts));
    }
}

#[derive(Debug,Clone,Copy,Default,Serialize)]
pub struct PhaseMeasurement {pub wall_seconds:f64,pub readbacks:ReadbackCounts}

pub struct PhaseTimer {
    session:ActivePhaseSession,name:&'static str,id:u64,device:Option<Device>,
    started:Instant,readbacks:ReadbackCounts,start_sync_seconds:f64,sync_error:Option<String>,finished:bool,
    /// Fusion counts at the start, under `DRE_COMPONENT_PROFILE=1` only (logged at the end).
    fusion:Option<FusionCounts>,
    _thread:std::marker::PhantomData<std::rc::Rc<()>>,
}

/// Wall timing is always emitted in an active session. Only the explicit sync option calls
/// `device`; neither mode adds a host download or forces lazy output materialization.
pub fn phase(name:&'static str,device:impl FnOnce()->Device)->Option<PhaseTimer> {
    let session=PHASE_SESSION.with(|slot|slot.borrow().clone())?;
    let id=PHASE_ID.fetch_add(1,Ordering::Relaxed);
    let mut timer=PhaseTimer{device:session.synchronize.then(device),session,name,id,started:Instant::now(),
        readbacks:host_readback_counts(),start_sync_seconds:0.0,sync_error:None,finished:false,fusion:None,_thread:std::marker::PhantomData};
    emit(&timer.session,"phase_begin",name,id,None,0.0,None,None,None);
    if let Some(device)=&timer.device {
        let started=Instant::now();let result=device.sync();timer.start_sync_seconds=started.elapsed().as_secs_f64();
        if let Err(error)=result {
            timer.sync_error=Some(format!("{error:?}"));
            panic!("phase {name} start synchronization failed: {error:?}");
        }
    }
    timer.started=Instant::now();timer.readbacks=host_readback_counts();
    timer.fusion=component_profile_enabled().then(fusion_counts);
    Some(timer)
}
impl PhaseTimer {
    fn complete(&mut self)->PhaseMeasurement {
        self.finished=true;
        if !std::thread::panicking() {
            if let Some(device)=&self.device {
                self.sync_error=device.sync().err().map(|error|format!("{error:?}"));
            }
        }
        let measurement=PhaseMeasurement{wall_seconds:self.started.elapsed().as_secs_f64(),
            readbacks:host_readback_counts().since(self.readbacks)};
        let fusion=self.fusion.map(|start|fusion_counts().since(start));
        let workload=fusion.map(|counts|[("operations",counts.operations),("blocks",counts.blocks)]);
        emit(&self.session,"phase_end",self.name,self.id,Some(measurement),self.start_sync_seconds,
            self.sync_error.as_deref(),None,workload.as_ref().map(|counts|counts.as_slice()));
        if !std::thread::panicking() {
            if let Some(error)=&self.sync_error {panic!("phase {} end synchronization failed: {error}",self.name);}
        }
        measurement
    }
    pub fn finish(mut self)->PhaseMeasurement {self.complete()}
}
impl Drop for PhaseTimer {fn drop(&mut self){if !self.finished{self.complete();}}}

/// Tensor operations the fusion server registered and blocks it ran (one fused kernel or one
/// unfused operation each), process-wide, since the first call.
#[derive(Debug, Clone, Copy, Default, Serialize, PartialEq, Eq)]
pub struct FusionCounts { pub operations: u64, pub blocks: u64 }

impl FusionCounts {
    pub fn since(self, previous: Self) -> Self {
        Self { operations: self.operations - previous.operations, blocks: self.blocks - previous.blocks }
    }
}

#[derive(Default)]
struct FusionCounter { operations: AtomicU64, blocks: AtomicU64 }
impl burn_fusion::observer::FusionObserver for FusionCounter {
    fn registered(&self, _: &burn_ir::OperationIr) { self.operations.fetch_add(1, Ordering::Relaxed); }
    fn block_starts(&self, _: burn_fusion::observer::BlockOperations<'_>) { self.blocks.fetch_add(1, Ordering::Relaxed); }
    fn block_ran(&self) {}
}

/// Counts of every device, read after synchronizing the devices of interest. The first call
/// installs the observer for the rest of the process (one relaxed add per operation and block).
pub fn fusion_counts() -> FusionCounts {
    static COUNTER: LazyLock<Arc<FusionCounter>> = LazyLock::new(|| {
        let counter = Arc::new(FusionCounter::default());
        std::mem::forget(burn_fusion::observer::FusionObservation::new(counter.clone()));
        counter
    });
    FusionCounts { operations: COUNTER.operations.load(Ordering::Relaxed), blocks: COUNTER.blocks.load(Ordering::Relaxed) }
}

/// Slot columns of chain passes and the fusion operations registered while they ran, per
/// thread (`DRE_COMPONENT_PROFILE`). A sweep column is one slot of a forward or backward sweep
/// over every row; a query column is one (variant, slot) of a replacement pass between cached
/// messages. Either is plain (field leaves and transfers) or a program (a slot program).
/// Program setup is building programs (no columns), and alias leaves are the alias-set leaves
/// inside it, also counted there.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ColumnCounts(pub [u64; COLUMN_COUNTS_LEN]);

const COLUMN_COUNTS_LEN: usize = 10;
pub const COLUMN_COUNT_NAMES: [&str; COLUMN_COUNTS_LEN] = ["sweep_plain_columns", "sweep_plain_operations",
    "sweep_program_columns", "sweep_program_operations", "query_plain_columns", "query_plain_operations",
    "query_program_columns", "query_program_operations", "program_setup_operations", "alias_leaf_operations"];

impl ColumnCounts {
    pub fn since(self, previous: Self) -> Self { Self(std::array::from_fn(|i| self.0[i] - previous.0[i])) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Column { SweepPlain, SweepProgram, QueryPlain, QueryProgram, ProgramSetup, AliasLeaves }

thread_local! {
    static COLUMN_COUNTS: Cell<ColumnCounts> = const { Cell::new(ColumnCounts([0; COLUMN_COUNTS_LEN])) };
    /// Whether a column guard other than `AliasLeaves` is open: only the outermost one counts.
    static COLUMN_OPEN: Cell<bool> = const { Cell::new(false) };
}

pub fn column_counts() -> ColumnCounts { COLUMN_COUNTS.with(Cell::get) }

/// Counts `columns` columns of `kind` and the operations registered until the guard drops.
/// None without `DRE_COMPONENT_PROFILE`, and inside another column guard (except alias leaves).
pub fn columns(kind: Column, columns: usize) -> Option<ColumnGuard> {
    if !component_profile_enabled() { return None; }
    if kind != Column::AliasLeaves && COLUMN_OPEN.with(|open| open.replace(true)) { return None; }
    Some(ColumnGuard { kind, columns: columns as u64, operations: fusion_counts().operations })
}

pub struct ColumnGuard { kind: Column, columns: u64, operations: u64 }

impl Drop for ColumnGuard {
    fn drop(&mut self) {
        let operations = fusion_counts().operations - self.operations;
        if self.kind != Column::AliasLeaves { COLUMN_OPEN.with(|open| open.set(false)); }
        COLUMN_COUNTS.with(|counts| {
            let mut c = counts.get();
            let pair = |c: &mut ColumnCounts, at: usize, columns: u64| { c.0[at] += columns; c.0[at + 1] += operations; };
            match self.kind {
                Column::SweepPlain => pair(&mut c, 0, self.columns),
                Column::SweepProgram => pair(&mut c, 2, self.columns),
                Column::QueryPlain => pair(&mut c, 4, self.columns),
                Column::QueryProgram => pair(&mut c, 6, self.columns),
                Column::ProgramSetup => c.0[8] += operations,
                Column::AliasLeaves => c.0[9] += operations,
            }
            counts.set(c);
        });
    }
}

pub struct ComponentProfile {
    name: &'static str,
    device: Device,
    timing: bool,
    started: Instant,
    unix_start: f64,
    /// Counted host reads (`host_readback`) when the component started.
    reads: ReadbackCounts,
    /// Fusion and column counts when the component started (timing only).
    fusion: FusionCounts,
    columns: ColumnCounts,
}

/// Whether `DRE_COMPONENT_PROFILE=1` (component timings, host reads and fusion counts) is set.
pub fn component_profile_enabled() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| std::env::var("DRE_COMPONENT_PROFILE").is_ok_and(|value| value == "1"));
    *ENABLED
}

/// Set `DRE_COMPONENT_PROFILE=1` (timings, host reads, fusion operations and blocks) or
/// `DRE_MEMORY_PHASES=1` (memory phases at component boundaries) before startup. No device
/// cloning/synchronization when both are disabled.
pub fn component(name: &'static str, device: impl FnOnce() -> Device) -> Option<ComponentProfile> {
    let enabled = component_profile_enabled();
    if !enabled && !memory_phases_enabled() {
        return None;
    }
    let device = device();
    if memory_phases_enabled() {
        memory_phase("component_begin", &device, || format!("{{\"component\":\"{name}\"}}"));
    } else {
        device.sync().expect("component profile start synchronization");
    }
    Some(ComponentProfile {
        name,
        device,
        timing: enabled,
        started: Instant::now(),
        unix_start: SystemTime::now().duration_since(UNIX_EPOCH).expect("wall clock").as_secs_f64(),
        reads: host_readback_counts(),
        fusion: if enabled { fusion_counts() } else { FusionCounts::default() },
        columns: column_counts(),
    })
}

impl Drop for ComponentProfile {
    fn drop(&mut self) {
        if memory_phases_enabled() {
            let name = self.name;
            memory_phase(name, &self.device, || format!("{{\"component\":\"{name}\"}}"));
        } else {
            self.device.sync().expect("component profile end synchronization");
        }
        if self.timing {
            let reads = host_readback_counts().since(self.reads);
            let fusion = fusion_counts().since(self.fusion);
            let columns: String = COLUMN_COUNT_NAMES.iter().zip(column_counts().since(self.columns).0)
                .map(|(name, count)| format!(",\"{name}\":{count}")).collect();
            eprintln!("{{\"kind\":\"component_profile\",\"name\":\"{}\",\"unix_start\":{},\"seconds\":{},\"host_reads\":{},\"host_read_seconds\":{},\"operations\":{},\"blocks\":{}{}}}",
                self.name, self.unix_start, self.started.elapsed().as_secs_f64(), reads.calls, reads.seconds,
                fusion.operations, fusion.blocks, columns);
        }
    }
}

/// `DRE_MEMORY_PHASES=1` enables per-phase CubeCL memory telemetry. Disabled in production; synchronization changes fusion.
pub fn memory_phases_enabled() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| std::env::var("DRE_MEMORY_PHASES").is_ok_and(|value| value == "1"));
    *ENABLED
}

/// Host-only phase timestamps; unlike memory profiling this never resolves or waits for tensors.
pub fn time_phases_enabled() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| std::env::var("DRE_TIME_PHASES").is_ok_and(|value| value == "1"));
    *ENABLED
}

/// Count/timestamp an existing logical host download. Counts are attempts; seconds include completed
/// calls. This does not add tensor reads, and the optional detailed stderr stream remains opt-in.
#[track_caller]
pub fn host_readback<T>(name: &str, read: impl FnOnce() -> T) -> T {
    let detailed=time_phases_enabled();
    let caller=detailed.then(std::panic::Location::caller);
    let unix_start=detailed.then(unix_time);
    READBACK_COUNTS.with(|slot|{let mut counts=slot.get();counts.calls+=1;slot.set(counts);});
    if detailed {
        eprintln!("{{\"kind\":\"time_readback_begin\",\"name\":{},\"unix_start\":{}}}",json_string(Some(name)),unix_start.unwrap());
    }
    let started = Instant::now();
    let result = read();
    let seconds = started.elapsed().as_secs_f64();
    READBACK_COUNTS.with(|slot|{let mut counts=slot.get();counts.seconds+=seconds;slot.set(counts);});
    if detailed {
        let caller=caller.unwrap();
        eprintln!("{{\"kind\":\"time_readback\",\"name\":{},\"unix_start\":{},\"seconds\":{seconds},\"file\":{},\"line\":{}}}",
            json_string(Some(name)),unix_start.unwrap(),json_string(Some(caller.file())),caller.line());
    }
    result
}

/// Drains queued GPU work, then reports CUDA backing bytes (retained pool pages), live tensor bytes, host
/// `MemAvailable` and the backing high-water mark since the previous phase, and restarts that mark.
/// `details` must render a JSON value; it is evaluated only when enabled. With `DRE_MEMORY_PHASES_CLEANUP=1`
/// free pool pages are also released after the report, so the next phase's mark measures its own working set.
/// The device barrier does not surface failed lazy allocations; refusals appear on stderr between phase records
/// with `DRE_CUDA_BUDGET_DIAGNOSTICS=1`.
pub fn memory_phase(name: &str, device: &Device, details: impl FnOnce() -> String) {
    if time_phases_enabled() && !memory_phases_enabled() {
        let unix_time = SystemTime::now().duration_since(UNIX_EPOCH).expect("wall clock").as_secs_f64();
        let registrations = burn::backend::autodiff::profile::registration_counts();
        eprintln!("{{\"kind\":\"time_phase\",\"name\":{},\"unix_time\":{unix_time},\"autodiff_registration_calls\":{},\"autodiff_new_step_insertions\":{},\"details\":{}}}",
            json_string(Some(name)), registrations.0, registrations.1, details());
        return;
    }
    if !memory_phases_enabled() {
        return;
    }
    static INDEX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static PREVIOUS: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    let index = INDEX.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let sync_error = device.sync().err().map(|error| format!("{error:?}"));
    let now = Instant::now();
    let since_previous = PREVIOUS.lock().unwrap().replace(now).map(|previous| (now - previous).as_secs_f64());
    let unix_time = SystemTime::now().duration_since(UNIX_EPOCH).expect("wall clock").as_secs_f64();
    let available = std::fs::read_to_string("/proc/meminfo").ok().and_then(|text| text.lines()
        .find(|line| line.starts_with("MemAvailable:"))
        .and_then(|line| line.split_ascii_whitespace().nth(1)?.parse::<u64>().ok())).map(|kib| kib * 1024);
    #[cfg(not(feature = "cuda"))]
    let memory = String::new();
    #[cfg(feature = "cuda")]
    let memory = {
        let usage = burn::cubecl::cuda::cuda_memory_usage();
        let client = burn::cubecl::Device::from(burn::cubecl::cuda::CudaDevice::default()).client();
        let live = client.memory_report(burn::cubecl::MemoryScope::Device).usage();
        let mut memory = format!(",\"committed_bytes\":{},\"phase_peak_committed_bytes\":{},\"reserved_bytes\":{},\"phase_peak_reserved_bytes\":{},\"live_bytes\":{},\"live_padding_bytes\":{},\"pool_reserved_bytes\":{}",
            usage.committed_bytes, usage.peak_committed_bytes, usage.reserved_bytes, usage.peak_reserved_bytes,
            live.bytes_in_use, live.bytes_padding, live.bytes_reserved);
        if std::env::var("DRE_MEMORY_PHASES_CLEANUP").is_ok_and(|value| value == "1") {
            let cleanup = client.memory_cleanup().err().map(|error| format!("{error:?}"));
            memory.push_str(&format!(",\"committed_after_cleanup_bytes\":{},\"cleanup_error\":{}",
                burn::cubecl::cuda::cuda_memory_usage().committed_bytes, json_string(cleanup.as_deref())));
        }
        burn::cubecl::cuda::reset_cuda_memory_peaks();
        memory
    };
    eprintln!("{{\"kind\":\"memory_phase\",\"index\":{index},\"name\":{},\"unix_time\":{unix_time},\"seconds_since_previous\":{},\"sync_error\":{},\"mem_available_bytes\":{}{memory},\"details\":{}}}",
        json_string(Some(name)), since_previous.map_or("null".into(), |seconds| seconds.to_string()),
        json_string(sync_error.as_deref()), available.map_or("null".into(), |bytes| bytes.to_string()), details());
}

fn json_string(value: Option<&str>) -> String {
    let Some(value) = value else { return "null".into() };
    let mut text = String::with_capacity(value.len() + 2);
    text.push('"');
    for character in value.chars() {
        match character {
            '"' => text.push_str("\\\""),
            '\\' => text.push_str("\\\\"),
            '\n' => text.push_str("\\n"),
            character if character.is_control() => text.push_str(&format!("\\u{:04x}", character as u32)),
            character => text.push(character),
        }
    }
    text.push('"');
    text
}

type ProfileCubeTensor = burn::backend::wgpu::CubeTensor;
type ProfileCubeBackend = burn::backend::wgpu::CubeBackend;
type ProfileFusedBackend = burn::backend::fusion::Fusion<ProfileCubeBackend>;

/// Opt-in EXP-004 timings materialize actual input/output buffers before waiting on their completion.
/// Only the profiling path resolves fusion work; a disabled call does not clone tensor/device handles.
pub struct Exp004Region {
    name: &'static str,
    id: u64,
    shape: Vec<usize>,
    unix_start: f64,
    overall_started: Instant,
    started: Instant,
    input_resolve_seconds: f64,
    input_gpu_wait_seconds: f64,
    tokens: usize,
    queries: usize,
    edges: usize,
}

fn resolve_buffer<const D: usize>(tensor: &Tensor<D>) -> ProfileCubeTensor {
    let tensor = tensor.clone().inner().try_into_primitive::<ProfileFusedBackend>()
        .expect("DRE_EXP004_PROFILE requires the fused Cube backend");
    tensor.client.clone().resolve_tensor_float::<ProfileCubeBackend>(tensor)
}

fn wait_buffers(buffers: &[ProfileCubeTensor]) {
    if let Some(first) = buffers.first() {
        burn::cubecl::future::block_on(first.client.sync_buffers(buffers.iter().map(|tensor| &tensor.handle)))
            .expect("EXP-004 profile buffer synchronization");
    }
}

pub fn exp004_enabled() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| std::env::var("DRE_EXP004_PROFILE").is_ok_and(|value| value == "1"));
    *ENABLED
}

pub fn exp004<const D: usize>(name: &'static str, input: &Tensor<D>) -> Option<Exp004Region> {
    if !exp004_enabled() { return None; }
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let overall_started = Instant::now();
    let unix_start = SystemTime::now().duration_since(UNIX_EPOCH).expect("wall clock").as_secs_f64();
    let shape = input.dims().to_vec();
    eprintln!("{{\"kind\":\"exp004_profile_begin\",\"scope\":\"core\",\"id\":{id},\"name\":\"{name}\",\"unix_start\":{unix_start},\"shape\":{shape:?}}}");
    let resolve_started = Instant::now();
    let buffer = resolve_buffer(input);
    let input_resolve_seconds = resolve_started.elapsed().as_secs_f64();
    let wait_started = Instant::now();
    wait_buffers(std::slice::from_ref(&buffer));
    let input_gpu_wait_seconds = wait_started.elapsed().as_secs_f64();
    Some(Exp004Region {name, id, shape, unix_start, overall_started, started: Instant::now(),
        input_resolve_seconds, input_gpu_wait_seconds, tokens: 0, queries: 0, edges: 0})
}

impl Exp004Region {
    pub fn dimensions(mut self, tokens: usize, queries: usize, edges: usize) -> Self {
        self.tokens = tokens;
        self.queries = queries;
        self.edges = edges;
        self
    }

    pub fn finish<const D: usize>(self, output: &Tensor<D>) {
        self.finish_many(std::iter::once(output));
    }

    pub fn finish_many<'a, const D: usize>(self, outputs: impl IntoIterator<Item = &'a Tensor<D>>) {
        let host_seconds = self.started.elapsed().as_secs_f64();
        let resolve_started = Instant::now();
        let buffers: Vec<_> = outputs.into_iter().map(resolve_buffer).collect();
        let resolve_seconds = resolve_started.elapsed().as_secs_f64();
        let wait_started = Instant::now();
        wait_buffers(&buffers);
        let gpu_wait_seconds = wait_started.elapsed().as_secs_f64();
        let total_seconds = self.overall_started.elapsed().as_secs_f64();
        eprintln!(
            "{{\"kind\":\"exp004_profile\",\"scope\":\"core\",\"id\":{},\"name\":\"{}\",\"unix_start\":{},\"seconds\":{},\"shape\":{:?},\"tokens\":{},\"queries\":{},\"edges\":{},\"host_seconds\":{},\"resolve_seconds\":{},\"gpu_wait_seconds\":{},\"total_seconds\":{},\"input_resolve_seconds\":{},\"input_gpu_wait_seconds\":{},\"resolved_buffers\":{}}}",
            self.id, self.name, self.unix_start, total_seconds, self.shape, self.tokens, self.queries, self.edges,
            host_seconds, resolve_seconds, gpu_wait_seconds, total_seconds, self.input_resolve_seconds,
            self.input_gpu_wait_seconds, buffers.len(),
        );
    }
}

#[cfg(test)]
mod production_phase_tests {
    use super::*;
    use std::sync::Mutex;
    #[derive(Debug)]
    struct Captured {kind:&'static str,name:String,context:PhaseContext,readbacks:u64,seconds:Option<f64>,values:Option<Vec<f32>>,counts:Option<Vec<(String,u64)>>}
    fn recorder()->(PhaseSink,Arc<Mutex<Vec<Captured>>>){
        let records=Arc::new(Mutex::new(Vec::new()));let output=Arc::clone(&records);
        let sink:PhaseSink=Arc::new(move |record|{
            output.lock().unwrap().push(Captured{kind:record.kind,name:record.phase.to_owned(),context:record.context,
                readbacks:record.readback_calls,seconds:record.wall_seconds,values:record.values.map(<[f32]>::to_vec),
                counts:record.counts.map(|counts|counts.iter().map(|&(name,value)|(name.to_owned(),value)).collect())});
        });
        (sink,records)
    }
    #[test]
    fn unsynchronized_scope_streams_step_records_and_counts_existing_reads_cpu(){
        let (sink,records)=recorder();let before=host_readback_counts();
        let session=phase_session(PhaseContext{step:Some(7),..Default::default()},false,sink);
        let _micro=phase_scope(Some(2),None);
        {
            let _step=phase_scope(None,Some(1));
            let timer=phase("denoising_pass",||panic!("unsynchronized phase must not request a device")).unwrap();
            assert_eq!(host_readback("fixture",||42),42);
            phase_values("denoising_metrics",&[1.0,2.0]);
            let measured=timer.finish();assert_eq!(measured.readbacks.calls,1);assert!(measured.wall_seconds>=0.0);
        }
        phase("after_step",||panic!("no synchronization")).unwrap().finish();
        assert_eq!(host_readback_counts().since(before).calls,1);
        drop(session);
        assert!(phase("outside",||panic!("unscoped phase must not request a device")).is_none());
        let records=records.lock().unwrap();
        assert_eq!(records[0].kind,"phase_begin");assert_eq!(records[0].name,"denoising_pass");
        assert_eq!(records[0].context,PhaseContext{step:Some(7),microbatch:Some(2),denoising_pass:Some(1)});
        let values=records.iter().find(|record|record.kind=="phase_values").unwrap();
        assert_eq!(values.values.as_deref(),Some([1.0f32,2.0].as_slice()));
        let end=records.iter().find(|record|record.kind=="phase_end"&&record.name=="denoising_pass").unwrap();
        assert_eq!(end.readbacks,1);assert!(end.seconds.unwrap()>=0.0);
        assert!(records.iter().filter(|record|record.name=="after_step").all(|record|record.context.denoising_pass.is_none()));
    }
    #[test]
    fn workload_counts_preserve_u64_without_reads_or_device_resolution_cpu(){
        let (sink,records)=recorder();let before=host_readback_counts();
        let _session=phase_session(PhaseContext{step:Some(7),microbatch:Some(2),denoising_pass:Some(1)},false,sink);
        phase_counts("matching_workload",&[("groups",(1u64<<53)+17),("alternatives",u64::MAX)]);
        assert_eq!(host_readback_counts(),before);
        let records=records.lock().unwrap();
        assert_eq!(records.len(),1);
        assert_eq!(records[0].kind,"phase_counts");assert_eq!(records[0].name,"matching_workload");
        assert_eq!(records[0].context,PhaseContext{step:Some(7),microbatch:Some(2),denoising_pass:Some(1)});
        assert_eq!(records[0].counts,Some(vec![("groups".into(),(1u64<<53)+17),("alternatives".into(),u64::MAX)]));
        assert_eq!(records[0].readbacks,0);assert!(records[0].seconds.is_none());assert!(records[0].values.is_none());
    }
    #[test]
    fn synchronized_phase_requests_device_only_when_explicitly_enabled_cpu(){
        let (sink,records)=recorder();let _session=phase_session(PhaseContext::default(),true,sink);
        let requested=std::sync::atomic::AtomicUsize::new(0);
        phase("synchronized",||{requested.fetch_add(1,Ordering::Relaxed);Device::ndarray()}).unwrap().finish();
        assert_eq!(requested.load(Ordering::Relaxed),1);
        assert_eq!(records.lock().unwrap().iter().filter(|record|record.kind=="phase_end").count(),1);
    }
}

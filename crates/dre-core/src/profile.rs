//! Opt-in synchronized component timings. Disabled in production; synchronization changes fusion.
use burn::prelude::*;
use std::sync::LazyLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub struct ComponentProfile {
    name: &'static str,
    device: Device,
    started: Instant,
    unix_start: f64,
}

/// Set `DRE_COMPONENT_PROFILE=1` before startup. No device cloning/synchronization when disabled.
pub fn component(name: &'static str, device: impl FnOnce() -> Device) -> Option<ComponentProfile> {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| std::env::var("DRE_COMPONENT_PROFILE").is_ok_and(|value| value == "1"));
    if !*ENABLED {
        return None;
    }
    let device = device();
    device.sync().expect("component profile start synchronization");
    Some(ComponentProfile {
        name,
        device,
        started: Instant::now(),
        unix_start: SystemTime::now().duration_since(UNIX_EPOCH).expect("wall clock").as_secs_f64(),
    })
}

impl Drop for ComponentProfile {
    fn drop(&mut self) {
        self.device.sync().expect("component profile end synchronization");
        eprintln!("{{\"kind\":\"component_profile\",\"name\":\"{}\",\"unix_start\":{},\"seconds\":{}}}",
            self.name, self.unix_start, self.started.elapsed().as_secs_f64());
    }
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

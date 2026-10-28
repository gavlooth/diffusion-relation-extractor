//! Current native training and failure-replay attribution over actual output handles.
//! `production_loop`, `production_query` and `production_learned_heads` use these callbacks.
//! Synchronization changes fusion, so records attribute cost, not production throughput.
//! Existing `exp004_profile*` wire names are consumed by `scripts/exp004_profile.py`;
//! they do not select a model generation or a second objective.
use burn::{module::{Module, ModuleVisitor, Param}, optim::GradientsParams, prelude::*};
use serde::Serialize;
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

type CubeTensor = burn::backend::wgpu::CubeTensor;
type CubeBackend = burn::backend::wgpu::CubeBackend;
type FusedBackend = burn::backend::fusion::Fusion<CubeBackend>;

#[derive(Clone, Copy, Default, Serialize)]
pub(super) struct Context {
    pub step: Option<usize>,
    pub micro: Option<usize>,
    pub document: Option<usize>,
    pub tokens: Option<usize>,
    pub source_tokens: Option<usize>,
    pub queries: Option<usize>,
    pub rows: Option<usize>,
    pub documents: Option<usize>,
    pub document_capacity: Option<usize>,
    pub byte_classes: Option<usize>,
    pub pairs: Option<usize>,
    pub supervised: Option<usize>,
    pub mode: Option<&'static str>,
}

pub(super) fn enabled() -> bool {
    dre_core::profile::exp004_enabled()
}

pub(super) struct Region {
    id: u64,
    name: &'static str,
    context: Context,
    started: Instant,
    unix_start: f64,
    registrations: (u64,u64),
}

pub(super) fn begin(name: &'static str, context: Context) -> Option<Region> {
    if !enabled() && !dre_core::profile::time_phases_enabled() { return None; }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let started = Instant::now();
    let unix_start = SystemTime::now().duration_since(UNIX_EPOCH).expect("wall clock").as_secs_f64();
    let registrations=burn::backend::autodiff::profile::registration_counts();
    eprintln!("{}", json!({"kind":"exp004_profile_begin","scope":"root","id":id,"name":name,
        "context":context,"unix_start":unix_start}));
    Some(Region {id,name,context,started,unix_start,registrations})
}

#[derive(Default)]
pub(super) struct Buffers(Vec<CubeTensor>);
impl Buffers {
    pub fn push<const D: usize>(&mut self, tensor: Tensor<D>) {
        let tensor = tensor.inner().try_into_primitive::<FusedBackend>()
            .expect("native training profiling requires the fused Cube backend");
        self.0.push(tensor.client.clone().resolve_tensor_float::<CubeBackend>(tensor));
    }
    pub fn gradients(&mut self, model: &impl Module, gradients: &GradientsParams) {
        model.visit(&mut ModelBuffers {gradients:Some(gradients),buffers:self});
    }
    pub fn parameters(&mut self, model: &impl Module) {
        model.visit(&mut ModelBuffers {gradients:None,buffers:self});
    }
    fn synchronize(&self) {
        if let Some(first) = self.0.first() {
            burn::cubecl::future::block_on(first.client.sync_buffers(self.0.iter().map(|tensor| &tensor.handle)))
                .unwrap_or_else(|error|panic!("native training profile output buffers: {error}"));
        }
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

pub(super) fn finish(region: Option<Region>, outputs: impl FnOnce(&mut Buffers)) {
    let Some(region) = region else { return; };
    let host_seconds = region.started.elapsed().as_secs_f64();
    if dre_core::profile::time_phases_enabled() && !enabled() {
        let registrations=burn::backend::autodiff::profile::registration_counts();
        eprintln!("{}", json!({"kind":"time_region","id":region.id,"name":region.name,
            "context":region.context,"unix_start":region.unix_start,"seconds":host_seconds,
            "autodiff_registration_calls":registrations.0-region.registrations.0,
            "autodiff_new_step_insertions":registrations.1-region.registrations.1}));
        return;
    }
    let resolving = Instant::now();
    let mut buffers = Buffers::default();
    outputs(&mut buffers);
    let resolve_seconds = resolving.elapsed().as_secs_f64();
    let waiting = Instant::now();
    buffers.synchronize();
    let gpu_wait_seconds = if buffers.0.is_empty() {0.0} else {waiting.elapsed().as_secs_f64()};
    let registrations=burn::backend::autodiff::profile::registration_counts();
    eprintln!("{}", json!({"kind":"exp004_profile","scope":"root","id":region.id,"name":region.name,
        "context":region.context,"unix_start":region.unix_start,
        "host_seconds":host_seconds,"resolve_seconds":resolve_seconds,
        "gpu_wait_seconds":gpu_wait_seconds,"total_seconds":region.started.elapsed().as_secs_f64(),
        "checked_buffers":buffers.0.len(),
        "autodiff_registration_calls":registrations.0-region.registrations.0,
        "autodiff_new_step_insertions":registrations.1-region.registrations.1,
        "timing_semantics":"host includes synchronous readbacks and JIT work already incurred; resolve includes lazy graph submission; GPU wait includes queued work, compilation and autotuning, not kernel-only time"}));
}

pub(super) fn finish_host(region: Option<Region>) { finish(region, |_| {}); }

#[cfg(test)]
mod tests {
    use super::Context;

    #[test]
    fn native_profile_context_preserves_learned_head_counts() {
        for (pairs, supervised) in [(123, 45), (0, 0)] {
            let value = serde_json::to_value(Context {
                pairs: Some(pairs), supervised: Some(supervised), ..Default::default()
            }).unwrap();
            assert_eq!(value["pairs"], pairs);
            assert_eq!(value["supervised"], supervised);
        }
        let absent = serde_json::to_value(Context::default()).unwrap();
        assert!(absent["pairs"].is_null());
        assert!(absent["supervised"].is_null());
    }
}

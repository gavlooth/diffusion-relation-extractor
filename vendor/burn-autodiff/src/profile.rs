//! Optional EXP-004 graph diagnostics; counts tape entries, not tensor handles or kernel launches.
use crate::{collections::HashMap, graph::{NodeId, StepBoxed}};
use std::sync::LazyLock;
#[cfg(target_has_atomic = "64")]
use core::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(target_has_atomic = "64"))]
use portable_atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static REGISTRATIONS: AtomicU64 = AtomicU64::new(0);
static INSERTIONS: AtomicU64 = AtomicU64::new(0);
static PREVIOUS_BEGIN: AtomicU64 = AtomicU64::new(0);

/// Process-global `(registration calls, new entries inserted in server step maps)`.
/// Counters advance with `DRE_EXP004_PROFILE=1` or `DRE_TIME_PHASES=1`; they are not reachable-graph sizes.
#[doc(hidden)]
pub fn registration_counts() -> (u64,u64) {
    (REGISTRATIONS.load(Ordering::Relaxed),INSERTIONS.load(Ordering::Relaxed))
}

#[inline]
fn enabled() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(||
        std::env::var("DRE_EXP004_PROFILE").is_ok_and(|value|value=="1")
        || std::env::var("DRE_TIME_PHASES").is_ok_and(|value|value=="1"));
    *ENABLED
}

#[inline]
pub(crate) fn register(inserted: bool) {
    if !enabled() { return; }
    REGISTRATIONS.fetch_add(1, Ordering::Relaxed);
    if inserted { INSERTIONS.fetch_add(1, Ordering::Relaxed); }
}

/// Internal-map sizes for explicit, quiescent CPU regression fixtures.
#[doc(hidden)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphSnapshot {
    pub locator_entries: usize,
    pub origin_key_sets: usize,
    pub origin_aliases: usize,
    pub graphs: usize,
    pub busy_graphs: usize,
    pub steps: usize,
    pub checkpoint_builders: usize,
    pub nodes: usize,
    pub leaves: usize,
    pub statuses: usize,
}

/// Snapshot graph bookkeeping without retaining tensor/node owners.
#[doc(hidden)]
pub fn graph_snapshot() -> GraphSnapshot {
    crate::runtime::graph::GraphMutexClient::snapshot()
}

#[derive(Default)]
struct UnusedOperations {
    registered: HashMap<NodeId, (&'static str, Option<String>)>,
    removed: HashMap<&'static str, (usize, Vec<String>)>,
}

fn unused_enabled() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(||
        std::env::var("DRE_AUTODIFF_UNUSED_PROFILE").is_ok_and(|value| value == "1"));
    *ENABLED && enabled()
}

fn unused_operations() -> &'static std::sync::Mutex<UnusedOperations> {
    static STATE: LazyLock<std::sync::Mutex<UnusedOperations>> =
        LazyLock::new(|| std::sync::Mutex::new(UnusedOperations::default()));
    &STATE
}

pub(crate) fn operation(node: NodeId, operation: &'static str) {
    if !unused_enabled() { return; }
    // Count every operation; sample source stacks at 1/64 to bound diagnostic
    // overhead. This is opt-in CPU attribution, never a training-time profile.
    let stack = (node.value % 64 == 0)
        .then(|| std::backtrace::Backtrace::force_capture().to_string());
    unused_operations().lock().unwrap().registered.insert(node, (operation, stack));
}

pub(crate) fn discarded(node: &NodeId) {
    if !unused_enabled() { return; }
    let mut state = unused_operations().lock().unwrap();
    if let Some((operation, stack)) = state.registered.remove(node) {
        let (count, samples) = state.removed.entry(operation).or_default();
        *count += 1;
        if let Some(stack) = stack {
            if samples.len() < 4 { samples.push(stack); }
        }
    }
}

/// Print exact discarded-operation counts and sampled registration call sites.
/// Requires `DRE_AUTODIFF_UNUSED_PROFILE=1` plus the ordinary graph profiling
/// flag; use only in isolated CPU fixtures.
#[doc(hidden)]
pub fn report_unused_operations() {
    if !unused_enabled() { return; }
    let removed = core::mem::take(&mut unused_operations().lock().unwrap().removed);
    let mut removed: Vec<_> = removed.into_iter().collect();
    removed.sort_by(|left, right| right.1.0.cmp(&left.1.0).then(left.0.cmp(right.0)));
    for (operation, (count, samples)) in removed {
        std::eprintln!("{{\"kind\":\"autodiff_unused_operation\",\"operation\":{operation:?},\"count\":{count},\"sampled_stacks\":{samples:?}}}");
    }
}

pub(crate) struct Backward {
    root: u64,
    registered_steps: usize,
    registrations_before: u64,
    insertions_before: u64,
    registrations_since_previous_begin: u64,
    unix_start: f64,
    started: Instant,
    phase: Instant,
    nodes: usize,
    leaves: usize,
    edges: usize,
    depth: usize,
    collect_seconds: f64,
    statistics_seconds: f64,
    build_seconds: f64,
    initialize_seconds: f64,
    execute_seconds: f64,
}

impl Backward {
    pub(crate) fn begin(root: u64, registered_steps: usize) -> Option<Self> {
        if !enabled() { return None; }
        let started=Instant::now();
        let unix_start=SystemTime::now().duration_since(UNIX_EPOCH).expect("wall clock").as_secs_f64();
        let registrations_before=REGISTRATIONS.load(Ordering::Relaxed);
        let insertions_before=INSERTIONS.load(Ordering::Relaxed);
        let previous=PREVIOUS_BEGIN.swap(registrations_before,Ordering::Relaxed);
        std::eprintln!("{{\"kind\":\"exp004_autodiff_begin\",\"root_node\":{root},\"unix_start\":{unix_start},\"registered_steps\":{registered_steps},\"registration_calls_total\":{registrations_before}}}");
        Some(Self {root,registered_steps,registrations_before,insertions_before,
            registrations_since_previous_begin:registrations_before-previous,unix_start,started,
            phase:Instant::now(),nodes:0,leaves:0,edges:0,depth:0,
            collect_seconds:0.0,statistics_seconds:0.0,build_seconds:0.0,
            initialize_seconds:0.0,execute_seconds:0.0})
    }

    pub(crate) fn collected(&mut self,nodes:&[NodeId],steps:&HashMap<NodeId,StepBoxed>) {
        self.collect_seconds=self.phase.elapsed().as_secs_f64();
        let statistics=Instant::now();
        self.nodes=nodes.len();
        self.depth=steps[&nodes[0]].depth();
        for node in nodes {
            let parents=steps[node].parents();
            self.edges+=parents.len();
            self.leaves+=usize::from(parents.is_empty());
            if unused_enabled() {
                unused_operations().lock().unwrap().registered.remove(node);
            }
        }
        self.statistics_seconds=statistics.elapsed().as_secs_f64();
        self.phase=Instant::now();
    }

    pub(crate) fn built(&mut self) {
        self.build_seconds=self.phase.elapsed().as_secs_f64();self.phase=Instant::now();
    }
    pub(crate) fn initialized(&mut self) {
        self.initialize_seconds=self.phase.elapsed().as_secs_f64();self.phase=Instant::now();
    }
    pub(crate) fn executed(&mut self) {
        self.execute_seconds=self.phase.elapsed().as_secs_f64();self.phase=Instant::now();
    }
    pub(crate) fn finished(self) {
        let cleanup_seconds=self.phase.elapsed().as_secs_f64();
        let registrations_after=REGISTRATIONS.load(Ordering::Relaxed);
        let insertions_after=INSERTIONS.load(Ordering::Relaxed);
        std::eprintln!(concat!(
            "{{\"kind\":\"exp004_autodiff_backward\",\"root_node\":{},\"unix_start\":{},",
            "\"registered_steps_before_backward\":{},\"reachable_backward_steps\":{},",
            "\"reachable_operation_steps\":{},\"reachable_leaf_steps\":{},\"reachable_parent_edges\":{},\"root_depth\":{},",
            "\"registration_calls_before\":{},\"registration_calls_total\":{},\"new_step_insertions_total\":{},",
            "\"registration_calls_since_previous_backward_begin\":{},\"registration_calls_during_backward\":{},\"new_step_insertions_during_backward\":{},",
            "\"collect_seconds\":{},\"node_statistics_seconds\":{},\"build_tape_seconds\":{},",
            "\"gradient_initialize_seconds\":{},\"execute_steps_seconds\":{},\"cleanup_seconds\":{},\"total_seconds\":{}}}"),
            self.root,self.unix_start,self.registered_steps,self.nodes,self.nodes-self.leaves,self.leaves,self.edges,self.depth,
            self.registrations_before,registrations_after,insertions_after,
            self.registrations_since_previous_begin,registrations_after-self.registrations_before,insertions_after-self.insertions_before,
            self.collect_seconds,self.statistics_seconds,self.build_seconds,self.initialize_seconds,self.execute_seconds,
            cleanup_seconds,self.started.elapsed().as_secs_f64());
    }
}

#[cfg(test)]
mod exp004_profile_tests {
    use super::*;
    use crate::{checkpoint::base::Checkpointer,grads::Gradients,
        graph::{Parent,Step,traversal::GraphTraversal}};
    use alloc::{boxed::Box,vec,vec::Vec};

    #[derive(Debug)]
    struct CountStep {parents:Vec<Parent>,depth:usize}
    impl Step for CountStep {
        fn step(self:Box<Self>,_:&mut Gradients,_:&mut Checkpointer) {
            unreachable!("metadata-only graph fixture");
        }
        fn depth(&self)->usize {self.depth}
        fn parents(&self)->&[Parent] {&self.parents}
    }

    #[test]
    fn exp004_counts_reachable_steps_edges_and_leaves_not_all_registered_steps() {
        let a=NodeId::new();let b=NodeId::new();let inner=NodeId::new();
        let root=NodeId::new();let unrelated=NodeId::new();
        let mut steps:HashMap<NodeId,StepBoxed>=HashMap::default();
        let leaf=||Box::new(CountStep {parents:vec![],depth:0}) as StepBoxed;
        steps.insert(a,leaf());steps.insert(b,leaf());steps.insert(unrelated,leaf());
        steps.insert(inner,Box::new(CountStep {depth:1,parents:vec![
            Parent {id:a,is_leaf:true},Parent {id:b,is_leaf:true}]}));
        steps.insert(root,Box::new(CountStep {depth:2,parents:vec![
            Parent {id:inner,is_leaf:false},Parent {id:a,is_leaf:true}]}));
        let nodes=GraphTraversal.collect_steps(root,&steps).unwrap();
        let now=Instant::now();
        let mut profile=Backward {root:root.value,registered_steps:steps.len(),
            registrations_before:0,insertions_before:0,registrations_since_previous_begin:0,
            unix_start:0.0,started:now,phase:now,nodes:0,leaves:0,edges:0,depth:0,
            collect_seconds:0.0,statistics_seconds:0.0,build_seconds:0.0,
            initialize_seconds:0.0,execute_seconds:0.0};
        profile.collected(&nodes,&steps);
        assert_eq!(profile.registered_steps,5);
        assert_eq!(profile.nodes,4);
        assert_eq!(profile.leaves,2);
        assert_eq!(profile.nodes-profile.leaves,2);
        assert_eq!(profile.edges,4);
        assert_eq!(profile.depth,2);
    }
}

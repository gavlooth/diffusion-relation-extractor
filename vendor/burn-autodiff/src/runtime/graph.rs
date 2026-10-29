use super::{AutodiffClient, server::AutodiffServer};
use crate::{
    NodeId,
    checkpoint::builder::CheckpointerBuilder,
    grads::{BackwardMode, Gradients},
    graph::{Parent, StepBoxed},
    runtime::server::NodeCleaner,
    tensor::{AutodiffTensor, NodeRefCount},
};
use alloc::vec::Vec;

use burn_backend::Backend;
use burn_std::sync::Arc;

use alloc::collections::BTreeMap;
use hashbrown::HashSet;

#[cfg(feature = "std")]
use parking_lot::{Mutex, MutexGuard};

#[cfg(not(feature = "std"))]
use spin::{Mutex, MutexGuard};

/// A client for managing multiple graphs using mutex-based synchronization.
///
/// The biggest benefit of using this client implementation is that each graph can modify its own
/// data without blocking other graphs, which is essential for multi-device training.
///
/// # Notes
///
/// The [AutodiffServer] fully supports multiple graphs with sharing nodes, however those type of
/// graphs will be stored under a single mutex-protected graph by the client, limiting
/// parallelisation.
#[derive(Clone, new, Debug)]
pub struct GraphMutexClient;

/// Manages a collection of graphs, mapping [node ids](NodeId) to their respective graph.
///
/// The `GraphLocator` is responsible for selecting and merging graphs based on their IDs and parent
/// dependencies, ensuring proper synchronization and server allocation.
///
/// # Notes
///
/// Multiple node ids can point to the same graph, where the autodiff graph is stored.
#[derive(Default)]
pub struct GraphLocator {
    graphs: BTreeMap<NodeId, Arc<Graph>>,
    /// We keep a mapping of each original node id (graph id) => all nodes that point to that graph.
    /// This is to ensure that when merging graphs, we correctly move all previous graphs to
    /// the new merged one.
    keys: BTreeMap<NodeId, HashSet<NodeId>>,
}

/// Represents a single computation graph with a mutex-protected server.
///
/// Each `Graph` contains an [AutodiffServer] and the original [NodeId] where the server was
/// first created.
pub(crate) struct Graph {
    origin: NodeId,
    state: Mutex<GraphState>,
}

#[derive(Default)]
struct GraphState {
    server: AutodiffServer,
}

impl core::fmt::Debug for Graph {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Graph")
            .field("origin", &self.origin)
            .finish()
    }
}

static STATE: Mutex<Option<GraphLocator>> = Mutex::new(None);

impl GraphMutexClient {
    #[cfg(feature = "std")]
    pub(crate) fn snapshot() -> crate::profile::GraphSnapshot {
        let (mut snapshot, graphs) = match STATE.lock().as_ref() {
            Some(state) => (
                crate::profile::GraphSnapshot {
                    locator_entries: state.graphs.len(),
                    origin_key_sets: state.keys.len(),
                    origin_aliases: state.keys.values().map(HashSet::len).sum(),
                    ..Default::default()
                },
                state.unique_graphs(),
            ),
            None => return Default::default(),
        };
        snapshot.graphs = graphs.len();
        for graph in graphs.into_values() {
            if let Some(state) = graph.state.try_lock() {
                state.server.snapshot(&mut snapshot);
            } else {
                snapshot.busy_graphs += 1;
            }
        }
        snapshot
    }

    /// Collect dropped forward branches, retaining every still-referenced backward graph.
    pub(crate) fn cleanup_dropped_graphs() {
        let graphs = match STATE.lock().as_ref() {
            Some(state) => state.unique_graphs(),
            None => return,
        };
        let mut removed = Vec::new();
        for graph in graphs.into_values() {
            // Cleanup can also be requested from a profiled backward operation. Such a
            // graph is still in use (possibly by this thread); never lock it recursively.
            let Some(mut state) = graph.state.try_lock() else { continue; };
            state.server.free_unreferenced_nodes(|node| removed.push(*node));
        }
        if let Some(state) = STATE.lock().as_mut() {
            for node in removed {
                state.remove_entry(&node);
            }
        }
    }

    /// Retrieves or creates a graph for the given [NodeId] and parent dependencies.
    ///
    /// # Parameters
    /// - `node`: The unique identifier for the stream.
    /// - `parents`: A slice of parent nodes that the stream depends on.
    ///
    /// # Returns
    /// An `Arc<Graph>` representing the selected or newly created stream.
    fn graph(node: NodeId, parents: &[Parent]) -> Arc<Graph> {
        let mut state = STATE.lock();

        match state.as_mut() {
            Some(locator) => locator.select(node, parents),
            None => {
                let mut locator = GraphLocator::default();
                let stream = locator.select(node, parents);
                *state = Some(locator);
                stream
            }
        }
    }
}

impl AutodiffClient for GraphMutexClient {
    fn register(&self, node_id_ref: NodeRefCount, step: StepBoxed, actions: CheckpointerBuilder) {
        let node_id = *node_id_ref;
        let graph = GraphMutexClient::graph(node_id, step.parents());
        let mut state = graph.state.lock();

        state.server.register(node_id_ref, step, actions);
    }

    fn backward<B: Backend>(&self, root: AutodiffTensor<B>, mode: BackwardMode) -> Gradients {
        let node_id = root.node.id;
        let graph = GraphMutexClient::graph(root.node.id, &[]);

        let grads = {
            let mut state = graph.state.lock();
            state
                .server
                .backward::<GraphCleaner, B>(root.node, root.primitive, node_id, mode)
        }; // lock released

        GraphCleaner::cleanup_orphaned_entries();

        grads
    }
}

struct GraphCleaner<'a> {
    guard: MutexGuard<'a, Option<GraphLocator>>,
}

impl<'a> GraphCleaner<'a> {
    fn cleanup_orphaned_entries() {
        let graphs = {
            // Get the available graphs and release the lock
            match STATE.lock().as_ref() {
                Some(state) => state.unique_graphs(),
                None => return,
            }
        };

        let mut should_remove = Vec::new();
        Self::free_orphaned_graphs(graphs.into_values(), |node| should_remove.push(*node));

        if !should_remove.is_empty() {
            let mut state = STATE.lock();
            if let Some(state) = state.as_mut() {
                for node in should_remove {
                    state.remove_entry(&node);
                }
            }
        }
    }

    fn free_orphaned_graphs(
        graphs: impl IntoIterator<Item = Arc<Graph>>,
        mut on_free_graph: impl FnMut(&NodeId),
    ) {
        for graph in graphs {
            // Best-effort sweep: a graph whose mutex is contended is in
            // use — possibly by this very thread, when a backward operation
            // itself runs an inner backward. Skip it rather than recursively
            // locking the outer backward's graph.
            let Some(mut guard) = graph.state.try_lock() else {
                continue;
            };
            guard.server.free_orphaned_nodes(&mut on_free_graph);
        }
    }
}

impl<'a> NodeCleaner for GraphCleaner<'a> {
    fn init() -> Self {
        let guard = STATE.lock();
        Self { guard }
    }

    fn clean(&mut self, node: &NodeId) {
        if let Some(state) = self.guard.as_mut() {
            state.remove_entry(node);
        }
    }
}

impl GraphLocator {
    /// Snapshot each graph once without retaining an Arc for every node alias.
    fn unique_graphs(&self) -> BTreeMap<*const Graph, Arc<Graph>> {
        let mut graphs = BTreeMap::new();
        for graph in self.graphs.values() {
            graphs.entry(Arc::as_ptr(graph)).or_insert_with(|| graph.clone());
        }
        graphs
    }

    /// Selects a single graph for the given [NodeId], considering parent dependencies.
    ///
    /// If multiple graphs are found, they are merged into a single one.
    ///
    /// # Parameters
    /// - `node`: The node ID of the graph to select.
    /// - `parents`: A slice of parent nodes that the graph depends on.
    ///
    /// # Returns
    ///
    /// An `Arc<Graph>` representing the selected or merged graph.
    pub(crate) fn select(&mut self, node: NodeId, parents: &[Parent]) -> Arc<Graph> {
        match self.analyse(node, parents) {
            GraphAnalysis::NoCollision(graph) => {
                if graph.origin != node {
                    self.graphs.insert(node, graph.clone());
                    self.register_key(graph.origin, node);
                }

                graph
            }
            GraphAnalysis::Collisions(graphs) => self.merge(node, graphs),
        }
    }

    /// Analyses the graph for a given node and its parents, returning the associated `GraphAnalysis`.
    fn analyse(&mut self, node: NodeId, parents: &[Parent]) -> GraphAnalysis {
        // If no parents, there is no collision, therefore a single graph is ok.
        if parents.is_empty() {
            let graph = match self.graphs.get(&node) {
                Some(val) => val.clone(),
                None => self.new_graph(node),
            };
            return GraphAnalysis::NoCollision(graph);
        };

        // We collect all graphs of parents and of the current node based on their origin node id.
        let mut graphs = BTreeMap::<NodeId, Arc<Graph>>::new();

        if let Some(val) = self.graphs.get(&node) {
            graphs.insert(val.origin, val.clone());
        }

        for parent in parents {
            match self.graphs.get(&parent.id) {
                Some(graph) => graphs.insert(graph.origin, graph.clone()),
                None => continue,
            };
        }

        if graphs.is_empty() {
            return match self.graphs.get(&node) {
                Some(old) => GraphAnalysis::NoCollision(old.clone()),
                None => GraphAnalysis::NoCollision(self.new_graph(node)),
            };
        }

        if graphs.len() == 1 {
            return GraphAnalysis::NoCollision(graphs.into_values().next().unwrap());
        }

        GraphAnalysis::Collisions(graphs)
    }

    /// Merges multiple graphs associated with a node into a single graph.
    fn merge(&mut self, node: NodeId, graphs: BTreeMap<NodeId, Arc<Graph>>) -> Arc<Graph> {
        // `into_values()` on the `BTreeMap` yields graphs in ascending `NodeId` order, so the "main"
        // graph and the merge order are deterministic (a `HashMap` here picked an arbitrary,
        // run-to-run-varying main, which permuted the merged steps and the backward op stream).
        let mut graphs = graphs.into_values();

        let main = graphs.next().expect("At least one graph");
        self.register_key(main.origin, node);

        let mut state = main.state.lock();

        for graph in graphs {
            self.merge_two(&mut state, &main, graph);
        }

        self.graphs.insert(main.origin, main.clone());
        self.graphs.insert(node, main.clone());

        core::mem::drop(state);

        main
    }

    /// Registers a key for a given origin node.
    fn register_key(&mut self, origin: NodeId, key: NodeId) {
        self.keys.entry(origin).or_default();

        if origin != key {
            // Register this node to point to the origin graph
            self.keys.get_mut(&origin).unwrap().insert(key);
        }
    }

    /// Merges two graphs by combining their states and updating graph mappings.
    fn merge_two(&mut self, main_state: &mut GraphState, main: &Arc<Graph>, merged: Arc<Graph>) {
        let mut locked = merged.state.lock();
        let mut state_old = GraphState::default();
        core::mem::swap(&mut state_old, &mut locked);
        main_state.server.extend(state_old.server);

        // Re-map merged origin to the main graph
        self.graphs.insert(merged.origin, main.clone());

        // Move all keys (node IDs) from the merged graph to the main graph
        if let Some(locator_keys) = self.keys.remove(&merged.origin) {
            for k in locator_keys.iter() {
                self.graphs.insert(*k, main.clone());
            }

            let locator_keys_main = self
                .keys
                .get_mut(&main.origin)
                .expect("Should be init before the merge.");
            locator_keys_main.extend(locator_keys);
        }
    }

    /// Creates a new graph for a given node.
    fn new_graph(&mut self, origin: NodeId) -> Arc<Graph> {
        let graph = Arc::new(Graph {
            origin,
            state: Mutex::new(GraphState::default()),
        });
        self.graphs.insert(origin, graph.clone());
        self.keys.insert(origin, HashSet::new());
        graph
    }

    fn remove_entry(&mut self, node: &NodeId) {
        if let Some(graph) = self.graphs.remove(node) {
            let mut remove = false;

            if let Some(entry) = self.keys.get_mut(&graph.origin) {
                entry.remove(node);
                if entry.is_empty() {
                    remove = true;
                }
            }

            if remove {
                self.keys.remove(&graph.origin);
            }
        }
    }
}

/// Represents the analysis result of graph operations for a given node and its parents.
#[derive(Debug)]
enum GraphAnalysis {
    /// No collision detected, contains the graph associated with the node.
    NoCollision(Arc<Graph>),
    /// Collision detected, contains a map of node IDs to their associated graphs.
    Collisions(BTreeMap<NodeId, Arc<Graph>>),
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;
    use crate::checkpoint::{base::Checkpointer, builder::CheckpointingAction};
    use crate::graph::Step;
    use core::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct Saved(Arc<AtomicUsize>);
    impl Drop for Saved {
        fn drop(&mut self) { self.0.fetch_add(1, Ordering::Relaxed); }
    }

    #[derive(Debug)]
    struct TestStep { parents: Vec<Parent>, _saved: Saved }
    impl Step for TestStep {
        fn step(self: Box<Self>, _: &mut Gradients, _: &mut Checkpointer) {
            panic!("collecting abandoned graphs must never execute backward");
        }
        fn depth(&self) -> usize { 0 }
        fn parents(&self) -> &[Parent] { &self.parents }
    }

    fn register_saved(
        locator: &mut GraphLocator,
        parents: Vec<Parent>,
        dropped: &Arc<AtomicUsize>,
    ) -> NodeRefCount {
        let node = Arc::new(NodeId::new());
        let graph = locator.select(*node, &parents);
        let actions = CheckpointerBuilder::new(
            vec![CheckpointingAction::Computed {
                node_id: *node,
                state_content: Box::new(Saved(dropped.clone())),
            }],
            Vec::new(),
        );
        graph.state.lock().server.register(
            node.clone(),
            Box::new(TestStep {
                parents,
                _saved: Saved(dropped.clone()),
            }),
            actions,
        );
        node
    }

    #[test]
    fn cleanup_keeps_distinct_graphs_with_the_same_origin_cpu() {
        let mut locator = GraphLocator::default();
        let dropped = Arc::new(AtomicUsize::new(0));
        let root = register_saved(&mut locator, Vec::new(), &dropped);
        let child = register_saved(&mut locator, vec![Parent::new(*root, true)], &dropped);
        let original = locator.graphs.get(child.as_ref()).unwrap().clone();
        let root_id = *root;
        let child_id = *child;
        locator.remove_entry(&root_id);
        // A second backward on a consumed root can recreate its original graph ID while
        // descendants still locate the surviving first graph.
        let recreated = locator.select(root_id, &[]);
        assert_eq!(original.origin, recreated.origin);
        assert!(!Arc::ptr_eq(&original, &recreated));
        recreated.state.lock().server.register(
            Arc::new(root_id),
            Box::new(TestStep {parents: Vec::new(), _saved: Saved(dropped.clone())}),
            CheckpointerBuilder::new(
                vec![CheckpointingAction::Computed {
                    node_id: root_id,
                    state_content: Box::new(Saved(dropped.clone())),
                }],
                Vec::new(),
            ),
        );
        drop(root);
        drop(child);
        let snapshots = locator.unique_graphs();
        assert_eq!(snapshots.len(), 2, "allocation identity, not origin, determines distinct graphs");
        let mut freed = Vec::new();
        GraphCleaner::free_orphaned_graphs(snapshots.into_values(), |node| freed.push(*node));
        freed.sort();
        let mut expected = vec![root_id, root_id, child_id];
        expected.sort();
        assert_eq!(freed, expected);
        assert_eq!(dropped.load(Ordering::Relaxed), 6, "both graphs release their steps and saved checkpoints");
    }

    #[test]
    fn orphan_cleanup_visits_merged_graphs_once_and_preserves_live_saved_state_cpu() {
        let mut locator = GraphLocator::default();
        let dropped = Arc::new(AtomicUsize::new(0));
        let left = register_saved(&mut locator, Vec::new(), &dropped);
        let right = register_saved(&mut locator, Vec::new(), &dropped);
        let mut tail = register_saved(
            &mut locator,
            vec![Parent::new(*left, true), Parent::new(*right, true)],
            &dropped,
        );
        let mut orphan_ids = HashSet::from_iter([*left, *right, *tail]);
        drop(left);
        drop(right);
        for _ in 0..128 {
            let next = register_saved(
                &mut locator,
                vec![Parent::new(*tail, false)],
                &dropped,
            );
            orphan_ids.insert(*next);
            tail = next;
        }
        let orphan = locator.graphs.get(tail.as_ref()).unwrap().clone();
        drop(tail);
        // A graph's original locator entry may already have been consumed.
        locator.remove_entry(&orphan.origin);

        let root = register_saved(&mut locator, Vec::new(), &dropped);
        let live = register_saved(
            &mut locator,
            vec![Parent::new(*root, true)],
            &dropped,
        );
        let sibling = register_saved(
            &mut locator,
            vec![Parent::new(*root, true)],
            &dropped,
        );
        let live_ids = [*root, *live, *sibling];
        drop(root);
        drop(sibling);

        let locked_root = register_saved(&mut locator, Vec::new(), &dropped);
        let locked_leaf = register_saved(
            &mut locator,
            vec![Parent::new(*locked_root, true)],
            &dropped,
        );
        let locked_ids = [*locked_root, *locked_leaf];
        let locked_graph = locator.graphs.get(locked_leaf.as_ref()).unwrap().clone();
        drop(locked_leaf);
        drop(locked_root);
        let in_use = locked_graph.state.lock();

        let alias_visits = locator.graphs.len();
        let orphan_owners = Arc::strong_count(&orphan);
        let graphs = locator.unique_graphs();
        assert_eq!(graphs.len(), 3);
        assert_eq!(Arc::strong_count(&orphan), orphan_owners + 1);
        let mut visits = 0;
        let mut freed = HashSet::new();
        GraphCleaner::free_orphaned_graphs(
            graphs.into_values().inspect(|_| visits += 1),
            |node| {
                assert!(freed.insert(*node));
            },
        );
        assert_eq!(visits, 3);
        assert_eq!(alias_visits, 135);
        assert_eq!(freed, orphan_ids);
        assert_eq!(dropped.load(Ordering::Relaxed), orphan_ids.len() * 2);
        for node in &freed {
            locator.remove_entry(node);
        }
        assert!(live_ids.iter().all(|node| locator.graphs.contains_key(node)));
        assert!(locked_ids.iter().all(|node| locator.graphs.contains_key(node)));

        drop(in_use);
        let mut freed = HashSet::new();
        GraphCleaner::free_orphaned_graphs(locator.unique_graphs().into_values(), |node| {
            freed.insert(*node);
        });
        assert_eq!(freed, HashSet::from_iter(locked_ids));
        assert_eq!(dropped.load(Ordering::Relaxed), (orphan_ids.len() + 2) * 2);
        for node in &freed {
            locator.remove_entry(node);
        }

        drop(live);
        let mut freed = HashSet::new();
        GraphCleaner::free_orphaned_graphs(locator.unique_graphs().into_values(), |node| {
            freed.insert(*node);
        });
        assert_eq!(freed, HashSet::from_iter(live_ids));
        assert_eq!(dropped.load(Ordering::Relaxed), (orphan_ids.len() + 5) * 2);
        for node in &freed {
            locator.remove_entry(node);
        }
        assert!(locator.graphs.is_empty());
        assert!(locator.keys.is_empty());
    }

    #[test]
    fn explicit_cleanup_drops_abandoned_steps_and_checkpoints_but_keeps_live_branches_cpu() {
        let dropped=Arc::new(AtomicUsize::new(0));
        let register=|parents:Vec<Parent>| {
            let node=Arc::new(NodeId::new());
            let actions=CheckpointerBuilder::new(vec![CheckpointingAction::Computed {
                node_id:*node,state_content:Box::new(Saved(dropped.clone())),
            }],Vec::new());
            GraphMutexClient.register(node.clone(),Box::new(TestStep {parents,_saved:Saved(dropped.clone())}),actions);
            node
        };
        let root=register(Vec::new());
        let abandoned=register(vec![Parent::new(*root,true)]);
        let abandoned_leaf=register(vec![Parent::new(*abandoned,false)]);
        let live=register(vec![Parent::new(*root,true)]);
        let abandoned_ids=[*abandoned,*abandoned_leaf];
        drop(abandoned_leaf);drop(abandoned);
        let graph=GraphMutexClient::graph(*live,&[]);
        let in_use=graph.state.lock();
        GraphMutexClient::cleanup_dropped_graphs();
        assert_eq!(dropped.load(Ordering::Relaxed),0,"a graph locked by backward must be skipped, not locked recursively");
        drop(in_use);
        GraphMutexClient::cleanup_dropped_graphs();
        assert_eq!(dropped.load(Ordering::Relaxed),4,"two steps and their saved checkpoints must be released");
        {
            let state=STATE.lock();
            let state=state.as_ref().unwrap();
            assert!(abandoned_ids.iter().all(|node|!state.graphs.contains_key(node)));
            assert!(state.graphs.contains_key(root.as_ref()));
            assert!(state.graphs.contains_key(live.as_ref()));
        }
        drop(live);
        GraphMutexClient::cleanup_dropped_graphs();
        assert_eq!(dropped.load(Ordering::Relaxed),6);
        drop(root);
        GraphMutexClient::cleanup_dropped_graphs();
        assert_eq!(dropped.load(Ordering::Relaxed),8);
    }
}

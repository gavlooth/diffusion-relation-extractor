use crate::{
    NodeId,
    collections::{HashMap, HashSet},
    graph::Parent,
    tensor::NodeRefCount,
};
use alloc::{borrow::ToOwned, vec::Vec};

use burn_std::sync::Arc;

use core::mem;

#[derive(Default, Debug)]
pub struct GraphMemoryManagement {
    nodes: HashMap<NodeRefCount, Vec<Parent>>,
    leaves: HashSet<NodeId>,
    statuses: HashMap<NodeId, NodeMemoryStatus>,
}

#[derive(Debug, Clone, PartialEq)]
enum NodeMemoryStatus {
    Useful,
    Unavailable,
    Unknown,
}

impl GraphMemoryManagement {
    #[cfg(feature = "std")]
    pub(crate) fn counts(&self) -> (usize, usize, usize) {
        (self.nodes.len(), self.leaves.len(), self.statuses.len())
    }

    pub fn extend(&mut self, other: Self) {
        self.nodes.extend(other.nodes);
        self.leaves.extend(other.leaves);
        self.statuses.extend(other.statuses);
    }

    /// Register a new node with its parent.
    pub fn register(&mut self, node: NodeRefCount, parents: &[Parent]) {
        let node_id = *node.as_ref();

        for parent in parents.iter() {
            self.leaves.remove(&parent.id);
        }

        self.leaves.insert(node_id);
        self.nodes.insert(node, parents.to_vec());
    }

    /// Free the node from the state.
    pub fn consume_node(&mut self, node_id: NodeId) {
        if !self.is_referenced(node_id) {
            self.leaves.remove(&node_id);
            self.nodes.remove(&node_id);
        }
    }

    /// Free all nodes whose backward call has become impossible
    ///
    /// This function goes into three steps, which must happen for all leaves
    /// before going into the next step. Then it deletes what can be safely deleted
    pub(crate) fn free_unavailable_nodes(&mut self, mut on_free_graph: impl FnMut(&NodeId)) {
        let leaves = self.leaves.clone();
        let mut new_leaves = HashSet::new();
        let mut deletables = Vec::new();

        // When consuming nodes with a backward pass, some other backward passes become
        // unavailable because some of their parents have been consumed. They are
        // identified here.
        for leaf in leaves.clone() {
            self.unavailable_propagation(leaf);
        }

        // Among the available nodes that remain, some may be useless if no
        // available node with a tensor reference exist in their descendance.
        // But some may seem useless from some leaf but be useful from another one,
        // hence the need to iterate on all leaves.
        self.useful_propagation(leaves.clone());

        // New leaves are the roots of a useful backward sub-tree.
        // Deletables are everything not marked as useful.
        self.identify_leaves_and_deletables(leaves, &mut new_leaves, &mut deletables);

        // Replace leaves by the new ones and delete everything not useful anymore
        mem::swap(&mut self.leaves, &mut new_leaves);

        self.clear_unused_roots(&mut deletables);

        self.statuses.clear();
        for node_to_delete in deletables {
            self.nodes.remove(&node_to_delete);
            on_free_graph(&node_to_delete)
        }
    }

    /// Release a graph only when none of its nodes has an external owner.
    pub(crate) fn free_orphaned_nodes(&mut self, mut on_free_graph: impl FnMut(&NodeId)) {
        if self.maybe_useful() {
            return;
        }
        // With no referenced nodes, every backward path is abandoned. Repeated
        // root sweeps used to reach this same result one layer per graph alias.
        // Drain once while the graph is locked, without rescanning each layer.
        for (node_id, _) in self.nodes.drain() {
            on_free_graph(&node_id);
        }
        self.leaves.clear();
        self.statuses.clear();
    }

    fn clear_unused_roots(&self, to_delete: &mut Vec<NodeId>) {
        for (id, parents) in self.nodes.iter() {
            let is_useful = matches!(
                self.statuses.get(id.as_ref()),
                Some(NodeMemoryStatus::Useful)
            );

            // Check if parents are either empty or absent from self.nodes
            let parents_absent = parents.iter().all(|p| !self.nodes.contains_key(&p.id));

            if !is_useful && Arc::strong_count(id) == 1 && parents_absent {
                to_delete.push(*id.as_ref())
            }
        }
    }

    fn unavailable_propagation(&mut self, node_id: NodeId) -> NodeMemoryStatus {
        // If already visited
        if let Some(status) = self.statuses.get(&node_id) {
            return status.clone();
        }

        match self.nodes.get(&node_id).cloned() {
            // If node exists and any of its parents is unavailable, it is unavailable as well
            // If node exists but the parents vec is empty, it is a tensor that never had parents;
            //  the status remains unknown
            Some(parents) => {
                let mut node_status = NodeMemoryStatus::Unknown;
                for parent in parents {
                    // Consuming a leaf's no-op step must not invalidate another branch,
                    // including when the leaf's tensor handle has already been dropped.
                    if parent.is_leaf && !self.nodes.contains_key(&parent.id) {
                        continue;
                    }
                    let parent_status = self.unavailable_propagation(parent.id);
                    if let NodeMemoryStatus::Unavailable = parent_status {
                        node_status = NodeMemoryStatus::Unavailable;
                    }
                }
                self.statuses.insert(node_id, node_status.clone());
                node_status
            }
            // If node does not exist, it was
            // deleted, so this and all its descendants are unavailable
            None => {
                self.statuses.insert(node_id, NodeMemoryStatus::Unavailable);
                NodeMemoryStatus::Unavailable
            }
        }
    }

    fn useful_propagation(&mut self, leaves: HashSet<NodeId>) {
        // Accumulate visited nodes
        let mut explored = HashSet::new();
        let mut tagged_useful = HashSet::new();

        // Queue of nodes to visit
        let mut to_tag_useful = PopNodeSet::default();
        let mut to_explore = PopNodeSet::new(leaves);

        // Utility function to iterate over a node's parents
        let parents = |node_id| {
            self.nodes
                .get(&node_id)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|parent| !parent.is_leaf || self.nodes.contains_key(&parent.id))
                .map(|parent| parent.id)
        };

        loop {
            // Pop a node id, greedily looking at tag_useful ones first
            let (node_id, status) = match to_tag_useful.pop() {
                Some(node_id) => (node_id, NodeMemoryStatus::Useful),
                None => match to_explore.pop() {
                    Some(node_id) => {
                        let node_status = self
                            .statuses
                            .get(&node_id)
                            .expect("All nodes should have received a status during unavailable_propagation")
                            .to_owned();

                        if let NodeMemoryStatus::Unknown = node_status {
                            match self.is_referenced(node_id) {
                                true => (node_id, NodeMemoryStatus::Useful),
                                false => (node_id, NodeMemoryStatus::Unknown),
                            }
                        } else {
                            (node_id, node_status)
                        }
                    }
                    None => {
                        // There are no nodes in the queues anymore
                        break;
                    }
                },
            };

            match status {
                NodeMemoryStatus::Useful => {
                    tagged_useful.insert(node_id);
                    for parent in parents(node_id) {
                        // The node can be explored, as long as it's not already tagged useful
                        if !(tagged_useful.contains(&parent) || to_tag_useful.contains(&parent)) {
                            to_tag_useful.insert(parent);
                        }
                    }
                }
                _ => {
                    explored.insert(node_id);
                    for parent in parents(node_id) {
                        if !(explored.contains(&parent) || to_explore.contains(&parent)) {
                            to_explore.insert(parent);
                        }
                    }
                }
            }

            self.statuses.insert(node_id, status);
        }
    }

    fn identify_leaves_and_deletables(
        &self,
        leaves: HashSet<NodeId>,
        new_leaves: &mut HashSet<NodeId>,
        to_delete: &mut Vec<NodeId>,
    ) {
        let mut visited = HashSet::new();
        let mut to_visit: Vec<_> = leaves.into_iter().collect();

        while let Some(node_id) = to_visit.pop() {
            // Statuses are final after both propagation passes, so shared ancestors
            // have the same result regardless of which leaf first reaches them.
            if !visited.insert(node_id) {
                continue;
            }

            match self
                .statuses
                .get(&node_id)
                .expect("Node should have status")
            {
                NodeMemoryStatus::Useful => {
                    new_leaves.insert(node_id);
                }
                _ => {
                    to_delete.push(node_id);

                    if let Some(parents) = self.nodes.get(&node_id) {
                        for parent in parents {
                            if (!parent.is_leaf || self.nodes.contains_key(&parent.id))
                                && !visited.contains(&parent.id)
                            {
                                to_visit.push(parent.id);
                            }
                        }
                    }
                }
            };
        }
    }

    fn is_referenced(&self, node_id: NodeId) -> bool {
        match self.nodes.get_key_value(&node_id) {
            Some((key, _value)) => Arc::strong_count(key) > 1,
            None => panic!("Node should be in the nodes map"),
        }
    }

    fn maybe_useful(&self) -> bool {
        self.nodes.keys().any(|node| Arc::strong_count(node) > 1)
    }
}

/// Set with an insertion stack for amortized constant-time popping.
#[derive(Default)]
struct PopNodeSet {
    hash_set: HashSet<NodeId>,
    pending: Vec<NodeId>,
}

impl PopNodeSet {
    fn new(hash_set: HashSet<NodeId>) -> Self {
        let pending = hash_set.iter().copied().collect();
        Self { hash_set, pending }
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<NodeId> {
        let node_id = self.pending.pop()?;
        self.hash_set.remove(&node_id);
        Some(node_id)
    }

    #[inline(always)]
    fn contains(&self, node_id: &NodeId) -> bool {
        self.hash_set.contains(node_id)
    }

    #[inline(always)]
    fn insert(&mut self, node_id: NodeId) {
        if self.hash_set.insert(node_id) {
            self.pending.push(node_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn node_id(value: u64) -> NodeId {
        NodeId { value }
    }

    // Keep the previous traversal and queue behavior as an independent comparison.
    fn legacy_pop(nodes: &mut HashSet<NodeId>) -> Option<NodeId> {
        nodes
            .iter()
            .next()
            .copied()
            .and_then(|node_id| nodes.take(&node_id))
    }

    fn legacy_useful_propagation(graph: &mut GraphMemoryManagement, leaves: HashSet<NodeId>) {
        let mut explored = HashSet::new();
        let mut tagged_useful = HashSet::new();
        let mut to_tag_useful = HashSet::new();
        let mut to_explore = leaves;

        loop {
            let (node_id, status) = match legacy_pop(&mut to_tag_useful) {
                Some(node_id) => (node_id, NodeMemoryStatus::Useful),
                None => match legacy_pop(&mut to_explore) {
                    Some(node_id) => {
                        let status = graph.statuses.get(&node_id).unwrap().clone();
                        if status == NodeMemoryStatus::Unknown && graph.is_referenced(node_id) {
                            (node_id, NodeMemoryStatus::Useful)
                        } else {
                            (node_id, status)
                        }
                    }
                    None => break,
                },
            };
            let parents = graph
                .nodes
                .get(&node_id)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|parent| !parent.is_leaf || graph.nodes.contains_key(&parent.id))
                .map(|parent| parent.id);

            if status == NodeMemoryStatus::Useful {
                tagged_useful.insert(node_id);
                for parent in parents {
                    if !(tagged_useful.contains(&parent) || to_tag_useful.contains(&parent)) {
                        to_tag_useful.insert(parent);
                    }
                }
            } else {
                explored.insert(node_id);
                for parent in parents {
                    if !(explored.contains(&parent) || to_explore.contains(&parent)) {
                        to_explore.insert(parent);
                    }
                }
            }
            graph.statuses.insert(node_id, status);
        }
    }

    fn legacy_identify(
        graph: &GraphMemoryManagement,
        leaf_id: NodeId,
        new_leaves: &mut HashSet<NodeId>,
        to_delete: &mut Vec<NodeId>,
    ) {
        let mut visited = HashSet::new();
        let mut to_visit = vec![leaf_id];

        while let Some(node_id) = to_visit.pop() {
            visited.insert(node_id);
            match graph.statuses.get(&node_id).unwrap() {
                NodeMemoryStatus::Useful => {
                    new_leaves.insert(node_id);
                }
                _ => {
                    to_delete.push(node_id);
                    for parent in graph
                        .nodes
                        .get(&node_id)
                        .cloned()
                        .unwrap_or_default()
                        .into_iter()
                        .filter(|parent| !parent.is_leaf || graph.nodes.contains_key(&parent.id))
                        .map(|parent| parent.id)
                    {
                        if !visited.contains(&parent) {
                            to_visit.push(parent);
                        }
                    }
                }
            }
        }
    }

    fn legacy_cleanup(graph: &mut GraphMemoryManagement) -> HashSet<NodeId> {
        let leaves = graph.leaves.clone();
        for leaf in &leaves {
            graph.unavailable_propagation(*leaf);
        }
        legacy_useful_propagation(graph, leaves.clone());

        let mut new_leaves = HashSet::new();
        let mut deletables = Vec::new();
        for leaf in leaves {
            legacy_identify(graph, leaf, &mut new_leaves, &mut deletables);
        }
        graph.leaves = new_leaves;
        graph.clear_unused_roots(&mut deletables);
        graph.statuses.clear();
        for node in &deletables {
            graph.nodes.remove(node);
        }
        deletables.into_iter().collect()
    }

    fn shared_graph(columns: u64, depth: u64, leaf_count: u64) -> GraphMemoryManagement {
        let mut graph = GraphMemoryManagement::default();
        graph.register(Arc::new(node_id(0)), &[]);
        let mut leaf_parents = vec![Parent::new(node_id(0), true)];
        for column in 0..columns {
            let mut parent = Parent::new(node_id(0), true);
            for level in 0..depth {
                let id = node_id(1 + column * depth + level);
                graph.register(Arc::new(id), &[parent]);
                parent = Parent::new(id, false);
            }
            leaf_parents.push(parent);
        }
        for leaf in 0..leaf_count {
            graph.register(
                Arc::new(node_id(1 + columns * depth + leaf)),
                &leaf_parents,
            );
        }
        graph
    }

    #[test]
    fn shared_ancestor_cleanup_matches_legacy_with_linear_visits_cpu() {
        const COLUMNS: u64 = 128;
        const DEPTH: u64 = 64;
        const LEAVES: u64 = 128;
        let mut graph = shared_graph(COLUMNS, DEPTH, LEAVES);
        let mut legacy = shared_graph(COLUMNS, DEPTH, LEAVES);
        let leaves = graph.leaves.clone();
        assert_eq!(leaves.len(), LEAVES as usize);
        for leaf in &leaves {
            graph.unavailable_propagation(*leaf);
        }
        graph.useful_propagation(leaves.clone());
        assert!(
            graph
                .statuses
                .values()
                .all(|status| *status == NodeMemoryStatus::Unknown)
        );

        let mut legacy_leaves = HashSet::new();
        let mut legacy_deletables = Vec::new();
        for leaf in &leaves {
            legacy_identify(&graph, *leaf, &mut legacy_leaves, &mut legacy_deletables);
        }
        let mut new_leaves = HashSet::new();
        let mut deletables = Vec::new();
        graph.identify_leaves_and_deletables(leaves, &mut new_leaves, &mut deletables);

        // Every visited node is non-useful, so each status lookup appends exactly
        // one deletion. This counts actual traversal work, without a wall clock
        // or instrumentation in production code. The direct root parent also
        // exercises nodes that were already pending when another path finds them.
        let shared_nodes = 1 + COLUMNS * DEPTH;
        assert_eq!(deletables.len(), (shared_nodes + LEAVES) as usize);
        assert_eq!(
            legacy_deletables.len(),
            (LEAVES * (shared_nodes + 2)) as usize
        );
        assert_eq!(new_leaves, legacy_leaves);
        assert_eq!(
            deletables.into_iter().collect::<HashSet<_>>(),
            legacy_deletables.into_iter().collect::<HashSet<_>>()
        );

        let expected_freed = legacy_cleanup(&mut legacy);
        let mut freed = HashSet::new();
        graph.free_unavailable_nodes(|node| {
            freed.insert(*node);
        });
        assert_eq!(freed, expected_freed);
        assert!(graph.nodes.is_empty());
        assert_eq!(graph.leaves, legacy.leaves);
    }

    fn mixed_graph(mut random: u64) -> (GraphMemoryManagement, Vec<NodeRefCount>) {
        let mut graph = GraphMemoryManagement::default();
        let mut references = Vec::new();
        for value in 0..256 {
            // Missing roots remain valid endpoints; missing intermediate
            // operations make their descendants unavailable.
            if (4..8).contains(&value) || (value > 8 && value % 37 == 0) {
                continue;
            }
            let mut parents = Vec::new();
            if value >= 8 {
                for _ in 0..3 {
                    random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let parent = (random >> 32) % value;
                    parents.push(Parent::new(node_id(parent), parent < 8));
                }
            }
            let node = Arc::new(node_id(value));
            if value % 11 == 0 {
                references.push(node.clone());
            }
            graph.register(node, &parents);
        }
        (graph, references)
    }

    #[test]
    fn mixed_cleanup_matches_legacy_freed_nodes_and_leaves_cpu() {
        for seed in 0..32 {
            let (mut graph, _references) = mixed_graph(seed);
            let (mut legacy, _legacy_references) = mixed_graph(seed);
            let expected_freed = legacy_cleanup(&mut legacy);
            let mut freed = HashSet::new();
            graph.free_unavailable_nodes(|node| {
                freed.insert(*node);
            });
            assert_eq!(freed, expected_freed, "seed {seed}");
            assert_eq!(graph.leaves, legacy.leaves, "seed {seed}");
            assert_eq!(
                graph.nodes.keys().map(|node| **node).collect::<HashSet<_>>(),
                legacy.nodes.keys().map(|node| **node).collect::<HashSet<_>>(),
                "seed {seed}"
            );
            assert!(graph.statuses.is_empty());
        }
    }

    fn legacy_orphan_cleanup(graph: &mut GraphMemoryManagement) -> HashSet<NodeId> {
        let mut freed = HashSet::new();
        // The old locator snapshot visited once per node alias. Each visit
        // removed only the next root layer from an unreferenced graph.
        for _ in 0..graph.nodes.len() {
            if graph.maybe_useful() {
                continue;
            }
            let mut deletables = Vec::new();
            graph.clear_unused_roots(&mut deletables);
            for node in deletables {
                graph.nodes.remove(&node);
                freed.insert(node);
            }
        }
        freed
    }

    #[test]
    fn orphan_cleanup_matches_alias_sweeps_for_chains_and_shared_graphs_cpu() {
        for (columns, depth, leaves) in [(1, 128, 1), (32, 16, 64)] {
            let mut graph = shared_graph(columns, depth, leaves);
            let mut legacy = shared_graph(columns, depth, leaves);
            let expected_freed = legacy_orphan_cleanup(&mut legacy);
            let mut freed = HashSet::new();
            graph.free_orphaned_nodes(|node| {
                assert!(freed.insert(*node), "every saved node is released once");
            });
            assert_eq!(freed, expected_freed);
            assert_eq!(freed.len(), (1 + columns * depth + leaves) as usize);
            assert!(graph.nodes.is_empty());
            assert!(graph.leaves.is_empty());
            assert!(graph.statuses.is_empty());
            assert!(legacy.nodes.is_empty());
        }
    }

    #[test]
    fn orphan_cleanup_matches_alias_sweeps_with_missing_parents_cpu() {
        for seed in 0..32 {
            let (mut graph, references) = mixed_graph(seed);
            let (mut legacy, legacy_references) = mixed_graph(seed);
            drop(references);
            drop(legacy_references);
            let expected_nodes = graph.nodes.keys().map(|node| **node).collect::<HashSet<_>>();
            let expected_freed = legacy_orphan_cleanup(&mut legacy);
            let mut freed = HashSet::new();
            graph.free_orphaned_nodes(|node| {
                assert!(freed.insert(*node));
            });
            assert_eq!(freed, expected_freed, "seed {seed}");
            assert_eq!(freed, expected_nodes, "seed {seed}");
            assert!(graph.nodes.is_empty());
            assert!(graph.leaves.is_empty());
            assert!(graph.statuses.is_empty());
            assert!(legacy.nodes.is_empty());
        }
    }

    #[test]
    fn orphan_cleanup_preserves_referenced_roots_intermediates_and_leaves_cpu() {
        for referenced in [0, 7, 33] {
            let mut graph = shared_graph(2, 16, 8);
            let mut legacy = shared_graph(2, 16, 8);
            let reference = graph.nodes.get_key_value(&node_id(referenced)).unwrap().0.clone();
            let legacy_reference = legacy.nodes.get_key_value(&node_id(referenced)).unwrap().0.clone();
            let nodes = graph.nodes.keys().map(|node| **node).collect::<HashSet<_>>();
            let leaves = graph.leaves.clone();
            assert!(legacy_orphan_cleanup(&mut legacy).is_empty());
            graph.free_orphaned_nodes(|_| panic!("a referenced graph must not be drained"));
            assert_eq!(graph.nodes.keys().map(|node| **node).collect::<HashSet<_>>(), nodes);
            assert_eq!(graph.leaves, leaves);
            assert!(graph.statuses.is_empty());

            drop(reference);
            drop(legacy_reference);
            let expected_freed = legacy_orphan_cleanup(&mut legacy);
            let mut freed = HashSet::new();
            graph.free_orphaned_nodes(|node| {
                freed.insert(*node);
            });
            assert_eq!(freed, expected_freed);
            assert_eq!(freed, nodes);
        }
    }

    #[test]
    fn pop_node_set_drains_sparse_storage_with_one_stack_pop_per_node_cpu() {
        const NODES: u64 = 16_384;
        let mut nodes = HashSet::with_capacity(1 << 18);
        nodes.extend((0..NODES).map(node_id));
        let mut pending = PopNodeSet::new(nodes);
        let mut popped = HashSet::new();
        while let Some(node) = pending.pop() {
            assert!(popped.insert(node));
            assert!(!pending.contains(&node));
            assert_eq!(pending.pending.len(), NODES as usize - popped.len());
            assert_eq!(pending.pending.len(), pending.hash_set.len());
        }
        assert_eq!(popped.len(), NODES as usize);
        assert!(pending.pending.is_empty());
        assert!(pending.hash_set.is_empty());

        for value in 0..NODES {
            pending.insert(node_id(value));
            pending.insert(node_id(value));
            assert_eq!(pending.pending.len(), value as usize + 1);
        }
        for value in (0..NODES).rev() {
            assert_eq!(pending.pop(), Some(node_id(value)));
        }
        assert_eq!(pending.pop(), None);
        pending.insert(node_id(0));
        assert_eq!(pending.pop(), Some(node_id(0)));
        assert_eq!(pending.pop(), None);
    }
}

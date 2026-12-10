//! Test-only reference for the fbfa/029161ce cleanup, not an alternative runtime path.
use super::*;

fn node(value: u64) -> NodeId {
    NodeId { value }
}

fn baseline_unavailable(graph: &mut GraphMemoryManagement, id: NodeId) -> NodeMemoryStatus {
    if let Some(status) = graph.statuses.get(&id) {
        return *status;
    }
    let mut status = NodeMemoryStatus::Unknown;
    match graph.nodes.get(&id).cloned() {
        Some(parents) => {
            for parent in parents {
                if parent.is_leaf && !graph.nodes.contains_key(&parent.id) {
                    continue;
                }
                if baseline_unavailable(graph, parent.id) == NodeMemoryStatus::Unavailable {
                    status = NodeMemoryStatus::Unavailable;
                }
            }
        }
        None => status = NodeMemoryStatus::Unavailable,
    }
    graph.statuses.insert(id, status);
    status
}

fn baseline_useful(graph: &mut GraphMemoryManagement, leaves: HashSet<NodeId>) {
    let mut explored = HashSet::new();
    let mut tagged_useful = HashSet::new();
    let mut to_tag_useful = PopNodeSet::default();
    let mut to_explore = PopNodeSet::new(leaves);
    loop {
        let (id, status) = match to_tag_useful.pop() {
            Some(id) => (id, NodeMemoryStatus::Useful),
            None => match to_explore.pop() {
                Some(id) => {
                    let status = graph.statuses[&id];
                    if status == NodeMemoryStatus::Unknown && graph.is_referenced(id) {
                        (id, NodeMemoryStatus::Useful)
                    } else {
                        (id, status)
                    }
                }
                None => break,
            },
        };
        let parents = graph.nodes.get(&id).cloned().unwrap_or_default()
            .into_iter()
            .filter(|parent| !parent.is_leaf || graph.nodes.contains_key(&parent.id))
            .map(|parent| parent.id);
        if status == NodeMemoryStatus::Useful {
            tagged_useful.insert(id);
            for parent in parents {
                if !(tagged_useful.contains(&parent) || to_tag_useful.contains(&parent)) {
                    to_tag_useful.insert(parent);
                }
            }
        } else {
            explored.insert(id);
            for parent in parents {
                if !(explored.contains(&parent) || to_explore.contains(&parent)) {
                    to_explore.insert(parent);
                }
            }
        }
        graph.statuses.insert(id, status);
    }
}

fn baseline_cleanup(graph: &mut GraphMemoryManagement) -> HashSet<NodeId> {
    let leaves = graph.leaves.clone();
    let mut new_leaves = HashSet::new();
    let mut deletables = Vec::new();
    for leaf in leaves.clone() {
        baseline_unavailable(graph, leaf);
    }
    baseline_useful(graph, leaves.clone());
    // The shared-ancestor classification algorithm itself is unchanged.
    graph.identify_leaves_and_deletables(leaves, &mut new_leaves, &mut deletables);
    mem::swap(&mut graph.leaves, &mut new_leaves);
    for (id, parents) in &graph.nodes {
        let useful = graph.statuses.get(id.as_ref()) == Some(&NodeMemoryStatus::Useful);
        let absent = parents.iter().all(|parent| !graph.nodes.contains_key(&parent.id));
        if !useful && Arc::strong_count(id) == 1 && absent {
            deletables.push(**id);
        }
    }
    graph.statuses.clear();
    // Match the runtime callback's placement, not a post-hoc set collection:
    // interleaving locator/callback work with removals affects cache traffic.
    let mut freed = HashSet::new();
    for id in deletables {
        graph.nodes.remove(&id);
        freed.insert(id);
    }
    freed
}

fn snapshot(graph: &GraphMemoryManagement) -> HashSet<NodeId> {
    graph.nodes.keys().map(|id| **id).collect()
}

fn mixed_fixture(mut random: u64) -> (GraphMemoryManagement, Vec<NodeRefCount>) {
    let mut graph = GraphMemoryManagement::default();
    let mut owners = Vec::new();
    let omit_nodes = random % 2 == 0;
    for value in 0..1024 {
        if omit_nodes && ((4..8).contains(&value) || (value > 8 && value % 37 == 0)) {
            continue;
        }
        let mut parents = Vec::new();
        if value >= 8 {
            for _ in 0..3 {
                random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                let parent = (random >> 32) % value;
                parents.push(Parent::new(node(parent), parent < 8));
            }
        }
        let id = Arc::new(node(value));
        if value % 11 == 0 || value % 31 == 0 {
            owners.push(id.clone());
        }
        graph.register(id, &parents);
    }
    (graph, owners)
}

#[test]
fn borrowed_cleanup_matches_baseline_after_consumption_and_owner_drops_cpu() {
    for seed in 0..128 {
        let (mut graph, mut owners) = mixed_fixture(seed);
        let (mut baseline, mut baseline_owners) = mixed_fixture(seed);
        for round in 0..3 {
            // Tape construction can remove unowned metadata, while externally
            // owned consumed nodes survive until their handles are dropped.
            let consumed: Vec<_> = snapshot(&graph).into_iter()
                .filter(|id| round > 0 && (id.value + seed + round) % 13 == 0).collect();
            for id in consumed {
                graph.consume_node(id);
                baseline.consume_node(id);
            }
            owners.retain(|id| round == 0 || (id.value + round) % 3 != 0);
            baseline_owners.retain(|id| round == 0 || (id.value + round) % 3 != 0);
            let expected = baseline_cleanup(&mut baseline);
            let mut freed = HashSet::new();
            graph.free_unavailable_nodes(|id| { freed.insert(*id); });
            assert_eq!(freed, expected, "seed {seed}, round {round}");
            assert_eq!(snapshot(&graph), snapshot(&baseline), "seed {seed}, round {round}");
            assert_eq!(graph.leaves, baseline.leaves, "seed {seed}, round {round}");
            assert!(graph.statuses.is_empty());
        }
        drop(owners);
        drop(baseline_owners);
        let expected = baseline_cleanup(&mut baseline);
        let mut freed = HashSet::new();
        graph.free_unavailable_nodes(|id| { freed.insert(*id); });
        assert_eq!(freed, expected, "final owner drop, seed {seed}");
        assert_eq!(snapshot(&graph), snapshot(&baseline));
        assert_eq!(graph.leaves, baseline.leaves);
    }
}

fn trace_fixture(nodes: u64, consumed: u64) -> (GraphMemoryManagement, Vec<NodeRefCount>) {
    const ROOTS: u64 = 697;
    const WIDTH: u64 = 64;
    let mut graph = GraphMemoryManagement::default();
    let mut owners = Vec::new();
    for value in 0..nodes {
        let mut parents = Vec::new();
        if value >= ROOTS {
            let parent = if value < ROOTS + WIDTH { value % ROOTS } else { value - WIDTH };
            parents.push(Parent::new(node(parent), parent < ROOTS));
            if value % 2 == 0 && parent > 0 {
                parents.push(Parent::new(node(parent - 1), parent - 1 < ROOTS));
            }
        }
        let id = Arc::new(node(value));
        if value < ROOTS || value >= nodes - WIDTH {
            owners.push(id.clone());
        }
        graph.register(id, &parents);
    }
    // Model the server's consume_node calls before cleanup. Roots still owned
    // by the model remain valid endpoints, exactly as in the normal tape path.
    for value in 0..consumed {
        graph.consume_node(node(value));
    }
    (graph, owners)
}

#[test]
#[ignore = "CPU timing fixture; run explicitly with --ignored --nocapture"]
fn cleanup_trace_sized_benchmark_cpu() {
    use std::time::Instant;
    // Warm fbfa update9480: registered steps / reachable tape entries, in the
    // order of its nine physical microbatches (profile.json labels step9479).
    let shapes = [
        (91_248, 57_176), (88_946, 55_081), (83_562, 51_520),
        (52_316, 27_685), (63_076, 39_766), (96_004, 62_842),
        (86_194, 53_268), (36_649, 24_506), (85_642, 51_227),
    ];
    let mut baseline_totals = Vec::new();
    let mut optimized_totals = Vec::new();
    for trial in 0..5 {
        let mut baseline_total = 0.0;
        let mut optimized_total = 0.0;
        for (micro, &(nodes, consumed)) in shapes.iter().enumerate() {
            let (mut graph, _owners) = trace_fixture(nodes, consumed);
            let (mut baseline, _baseline_owners) = trace_fixture(nodes, consumed);
            let start = Instant::now();
            let expected = baseline_cleanup(&mut baseline);
            let before = start.elapsed().as_secs_f64();
            let mut freed = HashSet::new();
            let start = Instant::now();
            graph.free_unavailable_nodes(|id| { freed.insert(*id); });
            let after = start.elapsed().as_secs_f64();
            assert_eq!(freed, expected);
            assert_eq!(snapshot(&graph), snapshot(&baseline));
            assert_eq!(graph.leaves, baseline.leaves);
            baseline_total += before;
            optimized_total += after;
            eprintln!("cleanup_cpu trial={trial} micro={micro} registered={nodes} consumed={consumed} before_seconds={before:.9} after_seconds={after:.9}");
        }
        baseline_totals.push(baseline_total);
        optimized_totals.push(optimized_total);
    }
    baseline_totals.sort_by(f64::total_cmp);
    optimized_totals.sort_by(f64::total_cmp);
    eprintln!("cleanup_cpu median_nine_microbatch_before_seconds={:.9} median_nine_microbatch_after_seconds={:.9} speedup={:.6}",
        baseline_totals[2], optimized_totals[2], baseline_totals[2] / optimized_totals[2]);
}

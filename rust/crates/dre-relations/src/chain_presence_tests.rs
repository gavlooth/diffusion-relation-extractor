//! The relation leaf (Eq. (10), EMPTY an ordinary relation value) against independent f64
//! enumeration (`chain_oracle::Toy`): normalisation, marginals, derivatives, and a slot whose only
//! legal relation is EMPTY. Each check runs on the CPU and, with DRE_TEST_GPU=1, on the GPU.
use burn::prelude::*;
use crate::chain_circuit::*;
use crate::chain_oracle::{Toy, Tuple};
use crate::pointer::PointerEndpoint;

fn host<const D: usize>(x: Tensor<D>) -> Vec<f64> {
    x.inner().into_data().convert::<f32>().try_into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()
}
fn near(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(actual.is_finite() == expected.is_finite() && (actual == expected || (actual - expected).abs() <= tolerance),
        "{what}: {actual} vs {expected} (tolerance {tolerance})");
}
fn values(v: &[usize]) -> FieldEvidence { FieldEvidence::Values(v.to_vec()) }
fn point(token: usize) -> PointerEndpoint { PointerEndpoint { token, byte_offset: 0 } }

/// Four relations (EMPTY and three positive ones).
fn toy(seed: u64, soft: bool) -> Toy { Toy::random(seed, 2, 4, 2, 4, 2, soft) }

/// The toy's law of whole sequences given `e`, soft evidence under `c`.
fn law(toy: &Toy, e: &ChainEvidence, c: &ChainEvidence) -> Vec<(Vec<Tuple>, f64)> {
    let z = toy.tree_log_mass(e, c).exp();
    toy.sequences().into_iter().filter(|s| Toy::contains(e, s)).map(|s| { let p = toy.tree_probability(&s) * toy.soft_weight(&s, c) / z; (s, p) }).collect()
}

/// Every field's marginal of `call` under `e` against enumeration.
fn marginals_match(call: &ChainCall, toy: &Toy, e: &ChainEvidence, what: &str) {
    let marginal = call.marginals(&[e.clone()]);
    let expected = law(toy, e, e);
    let relation = host(marginal.relation); let endpoints = marginal.endpoints.map(host); let empty = host(marginal.empty);
    for slot in 0..toy.slots {
        for field in 0..CHAIN_FIELDS {
            let classes = if field == 0 { toy.relations() } else { toy.width() + 1 };
            let actual = if field == 0 { &relation } else { &endpoints[field - 1] };
            for v in 0..classes {
                let p = expected.iter().filter(|(s, _)| s[slot][field] == v).map(|(_, p)| p).sum::<f64>();
                near(actual[slot * classes + v], p, 3e-5, &format!("{what}: slot {slot} field {field} value {v}"));
            }
        }
        near(empty[slot], expected.iter().filter(|(s, _)| s[slot][0] == 0).map(|(_, p)| p).sum(), 3e-5, &format!("{what}: EMPTY {slot}"));
    }
}

fn revealed() -> ChainEvidence {
    let mut e = ChainEvidence::hidden(2);
    e.fields[0] = [values(&[2]), values(&[1]), values(&[0]), values(&[0]), values(&[1])];
    e
}

/// The base joint and every per-state relation leaf sum to one; the device matches enumeration
/// with hidden and revealed evidence.
fn relation_leaf_is_normalised(device: &Device) {
    for soft in [false, true] {
        let toy = toy(1071, soft);
        let what = format!("soft {soft}");
        near(toy.sequences().iter().map(|s| toy.tree_probability(s)).sum(), 1.0, 1e-12, &format!("{what}: enumerated joint"));
        for slot in 0..toy.slots { for state in 0..toy.states {
            near((0..toy.relations()).map(|v| toy.leaf(slot, 0, state, v)).sum(), 1.0, 1e-12, &format!("{what}: oracle leaf {slot} {state}"));
        }}
        let call = toy.call(device);
        let hidden = ChainEvidence::hidden(2);
        if !soft {
            // Device leaves: the positive branch's mass log(1 − P(E|s)) and the EMPTY leaf sum to one per state.
            let inputs = call.inputs(&[hidden.clone()], &[hidden.clone()]);
            let (positive, empty) = (host(inputs.leaves[RELATION].clone()), host(inputs.empty.clone()));
            for slot in 0..toy.slots { for state in 0..toy.states {
                let at = slot * toy.states + state;
                near(positive[at].exp() + empty[at].exp(), 1.0, 1e-6, &format!("{what}: device leaf {slot} {state}"));
            }}
        }
        for e in [hidden.clone(), revealed()] {
            near(host(call.log_evidence(&[e.clone()]))[0], toy.tree_log_mass(&e, &e), 3e-5, &format!("{what}: log evidence"));
            marginals_match(&call, &toy, &e, &what);
        }
    }
}

/// Evidence lists that reach the plain chain and every slot-program path: revealed fields, a
/// checked-negative tuple set, supplied mention pairs and an interior EMPTY.
fn cases() -> (Vec<ChainEvidence>, Vec<ChainEvidence>) {
    let hidden = ChainEvidence::hidden(2);
    let mut targets = Vec::new(); let mut conditions = Vec::new();
    let mut condition = hidden.clone(); condition.fields[0][0] = values(&[1, 3]);
    let mut target = condition.clone(); target.fields[1][1] = values(&[0]); target.fields[1][0] = values(&[2]);
    targets.push(target); conditions.push(condition);
    let mut condition = hidden.clone();
    condition.absent = vec![TupleSet { relations: vec![1, 2], subjects: vec![[point(0), point(1)]], objects: vec![[point(1), point(1)], [point(0), point(0)]] }];
    let mut target = condition.clone(); target.fields[0] = [values(&[1]), values(&[0]), values(&[0]), values(&[1]), values(&[1])];
    targets.push(target); conditions.push(condition);
    let mut condition = hidden.clone();
    condition.supplied_endpoint_mentions = Some(vec![[point(0), point(0)], [point(0), point(1)]]);
    let mut target = condition.clone(); target.fields[1][0] = values(&[3]);
    targets.push(target); conditions.push(condition);
    let mut target = hidden.clone(); target.fields[0][0] = values(&[0]); target.fields[1][0] = values(&[2]);
    targets.push(target); conditions.push(hidden);
    (targets, conditions)
}

/// Gradients of Σ event NLL in potentials, tables, gates, soft evidence and its EMPTY/⊥ factors.
fn gradients(call: &ChainCall, targets: &[ChainEvidence], conditions: &[ChainEvidence]) -> Vec<(String, Vec<f64>)> {
    let mut call = call.clone();
    call.potentials = call.potentials.map(|t| t.require_grad());
    call.tables = call.tables.map(|t| t.require_grad());
    call.gates = call.gates.require_grad();
    if let Some(v) = call.virtual_evidence.as_mut() { v.values = v.values.clone().map(|t| t.require_grad()); }
    let grads = call.event_nll(targets, conditions).sum().backward();
    let mut out = Vec::new();
    for field in 0..CHAIN_FIELDS {
        out.push((format!("potential {field}"), host(call.potentials[field].grad(&grads).unwrap())));
        out.push((format!("table {field}"), host(call.tables[field].grad(&grads).unwrap())));
    }
    out.push(("gates".into(), host(call.gates.grad(&grads).unwrap())));
    if let Some(v) = &call.virtual_evidence {
        for field in 0..CHAIN_FIELDS { out.push((format!("soft {field}"), host(v.values[field].grad(&grads).unwrap()))); }
    }
    out
}

/// The device gradients of `targets | conditions` (one document each) against central
/// differences of the f64 enumeration, every parameter; ψ of fields revealed in a condition is
/// masked (S2 A.1) and must read zero.
fn gradients_match_enumeration(device: &Device, toy: &Toy, targets: &[ChainEvidence], conditions: &[ChainEvidence], what: &str) {
    for (target, condition) in targets.iter().zip(conditions) {
        let call = toy.call(&device.clone().autodiff());
        let got = gradients(&call, &[target.clone()], &[condition.clone()]);
        let loss = |toy: &Toy| toy.tree_log_mass(condition, condition) - toy.tree_log_mass(target, condition);
        near(host(call.event_nll(&[target.clone()], &[condition.clone()]))[0], loss(toy), 3e-5, &format!("{what}: NLL"));
        let eps = 1e-5;
        let diff = |change: &dyn Fn(&mut Toy, f64)| { let mut p = toy.clone(); change(&mut p, eps); let mut m = toy.clone(); change(&mut m, -eps); (loss(&p) - loss(&m)) / (2.0 * eps) };
        for (name, values) in &got {
            for (index, &g) in values.iter().enumerate() {
                assert!(g.is_finite(), "{what} {name}[{index}] not finite");
                let words: Vec<&str> = name.split(' ').collect();
                let expected = match words.as_slice() {
                    ["potential", f] => {
                        let field: usize = f.parse().unwrap(); let classes = toy.potential[field][0].len();
                        let (slot, value) = (index / classes, index % classes);
                        if matches!(condition.fields[slot][field], FieldEvidence::Values(_)) { 0.0 }
                        else if !toy.potential[field][slot][value].is_finite() { 0.0 }
                        else { diff(&|t, d| t.potential[field][slot][value] += d) }
                    }
                    ["table", f] => { let field: usize = f.parse().unwrap(); let (value, state) = (index / toy.states, index % toy.states);
                        diff(&|t, d| t.table[field][value][state] += d) }
                    ["gates"] => {
                        let g = toy.groups; let (slot, from, to) = (index / (g * g), index / g % g, index % g);
                        diff(&|t, d| t.gates[slot][from][to] += d)
                    }
                    ["soft", f] => {
                        let field: usize = f.parse().unwrap(); let classes = toy.potential[field][0].len();
                        let (slot, value) = (index / classes, index % classes);
                        diff(&|t, d| t.virtual_values.as_mut().unwrap()[field][slot][value] += d)
                    }
                    _ => unreachable!(),
                };
                near(g, expected, 3e-5 * expected.abs().max(1.0), &format!("{what} {name}[{index}]"));
            }
        }
    }
}

/// Event-NLL derivatives (plain chain and slot programs: checked negatives and supplied
/// mentions) equal central differences of the independent enumeration.
fn relation_leaf_gradients_match_enumeration(device: &Device) {
    let (targets, conditions) = cases();
    for soft in [false, true] {
        gradients_match_enumeration(device, &toy(1074, soft), &targets, &conditions, &format!("soft {soft}"));
    }
}

/// The toy's first slot alone: the oracle of a one-slot document.
fn first_slot(toy: &Toy) -> Toy {
    let mut one = toy.clone();
    one.slots = 1;
    one.potential = toy.potential.clone().map(|rows| rows[..1].to_vec());
    one.gates = toy.gates[..1].to_vec();
    one.virtual_values = toy.virtual_values.clone().map(|v| v.map(|rows| rows[..1].to_vec()));
    one
}

/// A real slot whose only legal relation is EMPTY beside a mixed-support slot, and a padded slot.
/// Its EMPTY mass is one and its positive mass zero, with no NaN anywhere; conditional
/// probabilities, relation posteriors and the potential, table and soft-evidence derivatives each
/// equal enumeration.
fn relation_leaf_on_empty_only_support(device: &Device) {
    for soft in [false, true] {
        let mut only = toy(1075, soft);
        for value in 1..only.relations() { only.potential[0][1][value] = f64::NEG_INFINITY; }
        let hidden = ChainEvidence::hidden(2);
        let call = only.call(device);
        let inputs = call.inputs(&[hidden.clone()], &[hidden.clone()]);
        let (positive, empty) = (host(inputs.leaves[RELATION].clone()), host(inputs.empty.clone()));
        for state in 0..only.states {
            let at = only.states + state;
            assert!(positive[at] == f64::NEG_INFINITY, "EMPTY-only slot: positive leaf {}", positive[at]);
            if !soft { near(empty[at], 0.0, 1e-6, "EMPTY-only slot: EMPTY leaf"); }
            assert!(!positive[state].is_nan() && !empty[state].is_nan() && !empty[at].is_nan(), "NaN leaf");
        }
        let marginal = call.marginals(&[hidden.clone()]);
        let relation = host(marginal.relation);
        near(relation[only.relations()], 1.0, 1e-6, "EMPTY-only slot: P(EMPTY)");
        for value in 1..only.relations() { near(relation[only.relations() + value], 0.0, 1e-6, "EMPTY-only slot: positive mass"); }
        marginals_match(&call, &only, &hidden, &format!("EMPTY-only, soft {soft}"));
        // Conditional probabilities of events on the mixed slot given the EMPTY-only one, and back.
        let mut events = Vec::new(); let mut conditions = Vec::new();
        let mut condition = hidden.clone(); condition.fields[1][0] = values(&[0]);
        let mut target = condition.clone(); target.fields[0][0] = values(&[2]);
        events.push(target); conditions.push(condition);
        let mut target = hidden.clone(); target.fields[1][0] = values(&[0]); target.fields[0][0] = values(&[0]);
        events.push(target); conditions.push(hidden.clone());
        for (e, c) in events.iter().zip(&conditions) {
            let actual = (-host(call.event_nll(&[e.clone()], &[c.clone()]))[0]).exp();
            near(actual, (only.tree_log_mass(e, c) - only.tree_log_mass(c, c)).exp(), 3e-5, &format!("EMPTY-only, soft {soft}: conditional probability"));
        }
        gradients_match_enumeration(device, &only, &events, &conditions, &format!("EMPTY-only, soft {soft}"));
        // Padding: the same call as two documents, the second of one slot.
        let mut padded = only.call_repeated(device, 2);
        padded.counts = vec![2, 1];
        padded.documents[1].slots = vec![0];
        let short = ChainEvidence::hidden(1);
        let evidence = host(padded.log_evidence(&[hidden.clone(), short.clone()]));
        near(evidence[0], only.tree_log_mass(&hidden, &hidden), 3e-5, "padded call: full document");
        near(evidence[1], first_slot(&only).tree_log_mass(&short, &short), 3e-5, "padded call: one-slot document");
        let autodiff = only.call_repeated(&device.clone().autodiff(), 2);
        let mut autodiff = autodiff; autodiff.counts = vec![2, 1]; autodiff.documents[1].slots = vec![0];
        for (name, values) in gradients(&autodiff, &[hidden.clone(), short.clone()], &[hidden.clone(), short]) {
            assert!(values.iter().all(|v| v.is_finite()), "padded call: {name} has a non-finite derivative");
        }
    }
}

#[test]
fn relation_leaf_is_normalised_cpu() { relation_leaf_is_normalised(&Device::ndarray()); }
#[test]
fn relation_leaf_gradients_match_enumeration_cpu() { relation_leaf_gradients_match_enumeration(&Device::ndarray()); }
#[test]
fn relation_leaf_on_empty_only_support_cpu() { relation_leaf_on_empty_only_support(&Device::ndarray()); }

fn gpu() -> Device { assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1")); dre_core::gpu_device() }
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn relation_leaf_is_normalised_gpu() { relation_leaf_is_normalised(&gpu()); }
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn relation_leaf_gradients_match_enumeration_gpu() { relation_leaf_gradients_match_enumeration(&gpu()); }
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn relation_leaf_on_empty_only_support_gpu() { relation_leaf_on_empty_only_support(&gpu()); }

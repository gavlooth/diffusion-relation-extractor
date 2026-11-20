//! The likelihood operation's values and every gradient on random small cases: exhaustive
//! evidence with count limits, partial labels (gap constraint and absent sets), supplied
//! mentions, with and without soft evidence, several documents in one call.
use burn::prelude::*;
use burn::tensor::Gradients;

use crate::chain_circuit::*;
use crate::chain_oracle::Toy;

#[allow(deprecated)]
fn device() -> Device { Device::ndarray() }

fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    tensor.inner().into_data().convert::<f32>().try_into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()
}

fn values(values: &[usize]) -> FieldEvidence { FieldEvidence::Values(values.to_vec()) }

fn set(relations: &[usize], subjects: &[[usize; 2]], objects: &[[usize; 2]]) -> TupleSet {
    TupleSet { relations: relations.to_vec(), subjects: subjects.to_vec(), objects: objects.to_vec() }
}

/// (target, condition) per document.
fn cases() -> Vec<(ChainEvidence, ChainEvidence)> {
    let hidden = ChainEvidence::hidden(3);
    let mut out = Vec::new();
    // Revealed fields and count limits.
    let mut condition = hidden.clone();
    condition.fields[0][0] = values(&[1]);
    condition.fields[1][3] = values(&[0, 1]);
    let mut target = hidden.clone();
    target.fields[0][1] = values(&[0]);
    target.fields[1][0] = values(&[2]);
    target.continues_through = Some(1);
    out.push((target, condition));
    // Partial labels: a gap constraint and absent sets.
    let mut condition = hidden.clone();
    condition.absent = vec![set(&[1], &[[0, 1], [1, 1]], &[[0, 0]]), set(&[2], &[[1, 0]], &[[1, 1], [0, 1]])];
    condition.gap_constraint = Some(GapConstraint { facts: vec![set(&[1, 2], &[[0, 1]], &[[1, 0]])], positions: vec![1] });
    condition.fields[1][0] = values(&[1, 2]);
    let mut target = condition.clone();
    target.fields[1] = [values(&[1, 2]), values(&[0]), values(&[1]), values(&[1]), values(&[0])];
    out.push((target, condition));
    // Supplied mentions with an absent set.
    let mut condition = hidden.clone();
    condition.supplied_mentions = Some(vec![[0, 0], [0, 1], [1, 1]]);
    condition.absent = vec![set(&[1], &[[0, 1]], &[[1, 1]])];
    let mut target = condition.clone();
    target.fields[0][1] = values(&[0]);
    target.fields[2][0] = values(&[1]);
    out.push((target, condition));
    // The count alone.
    let mut target = hidden.clone();
    target.stopped_by = Some(1);
    out.push((target, hidden));
    out
}

/// Every tensor of the call as a gradient leaf.
fn leaves(call: &mut ChainCall) {
    call.potentials = call.potentials.clone().map(|t| t.require_grad());
    call.tables = call.tables.clone().map(|t| t.require_grad());
    call.gates = call.gates.clone().require_grad();
    call.stop_gates = call.stop_gates.clone().require_grad();
    call.initial_gates = call.initial_gates.clone().require_grad();
    call.stop_initial_gate = call.stop_initial_gate.clone().require_grad();
    if let Some(v) = call.virtual_evidence.as_mut() {
        v.values = v.values.clone().map(|t| t.require_grad());
        v.end = v.end.clone().require_grad();
    }
}

/// The gradient of every leaf, flattened in a fixed order.
fn gradients(call: &ChainCall, grads: &Gradients) -> Vec<(String, Vec<f64>)> {
    fn one<const D: usize>(name: String, t: &Tensor<D>, grads: &Gradients) -> (String, Vec<f64>) {
        let size = t.dims().iter().product();
        (name, t.grad(grads).map(host).unwrap_or_else(|| vec![0.0; size]))
    }
    let mut out = Vec::new();
    for field in 0..CHAIN_FIELDS {
        out.push(one(format!("potential {field}"), &call.potentials[field], grads));
        out.push(one(format!("table {field}"), &call.tables[field], grads));
    }
    out.push(one("gates".into(), &call.gates, grads));
    out.push(one("stop gates".into(), &call.stop_gates, grads));
    out.push(one("initial gates".into(), &call.initial_gates, grads));
    out.push(one("s0 gate".into(), &call.stop_initial_gate, grads));
    if let Some(v) = &call.virtual_evidence {
        for field in 0..CHAIN_FIELDS { out.push(one(format!("soft {field}"), &v.values[field], grads)); }
        out.push(one("soft end".into(), &v.end, grads));
    }
    out
}

fn close(what: &str, got: &[f64], expected: &[f64]) {
    assert_eq!(got.len(), expected.len(), "{what}");
    for (index, (a, b)) in got.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= 2e-4 + 1e-3 * b.abs(), "{what}[{index}]: {a} vs {b}");
    }
    assert!(expected.iter().any(|v| v.abs() > 1e-6), "{what}: a nonzero reference");
}

fn flow_values(flows: &ChainFlows) -> Vec<(String, Vec<f64>)> {
    let mut out = Vec::new();
    for (name, set) in [("positive", &flows.positive), ("negative", &flows.negative)] {
        out.push((format!("{name} initial"), host(set.initial.clone())));
        out.push((format!("{name} transition"), host(set.transition.clone())));
        out.push((format!("{name} stop"), host(set.stop.clone())));
        out.push((format!("{name} continue"), host(set.cont.clone())));
        out.push((format!("{name} slot-0"), host(set.stop_initial.clone())));
    }
    out
}

#[test]
fn closed_form_derivatives_match_the_autodiff_recursion() {
    let cases = cases();
    let (targets, conditions): (Vec<ChainEvidence>, Vec<ChainEvidence>) = cases.into_iter().unzip();
    let documents = targets.len();
    let weights = [0.7f32, -1.3, 0.4, 1.1];
    for (seed, soft) in [(81, false), (82, true), (83, true)] {
        let toy = Toy::random(seed, 3, 4, 2, 3, 2, soft);
        let device = device().autodiff();
        let mut call = toy.call_repeated(&device, documents);
        leaves(&mut call);
        let weight = Tensor::<1>::from_floats(weights.as_slice(), &device);
        // Event NLL with flows.
        let (old, old_leaves) = call.event_nll_with_flows_autodiff(&targets, &conditions);
        let old_values = host(old.clone());
        let old_grads = (old * weight.clone()).sum().backward();
        let (new, new_leaves) = call.event_nll_with_flows(&targets, &conditions);
        close("event nll", &host(new.clone()), &old_values);
        let new_grads = (new * weight.clone()).sum().backward();
        for ((name, got), (_, expected)) in gradients(&call, &new_grads).iter().zip(gradients(&call, &old_grads)) {
            close(&format!("seed {seed} event {name}"), got, &expected);
        }
        for ((name, got), (_, expected)) in flow_values(&new_leaves.extract(&new_grads)).iter().zip(flow_values(&old_leaves.extract(&old_grads))) {
            close(&format!("seed {seed} {name}"), got, &expected);
        }
        // The plain event NLL gives the same gradients.
        let plain_grads = (call.event_nll(&targets, &conditions) * weight.clone()).sum().backward();
        for ((name, got), (_, expected)) in gradients(&call, &plain_grads).iter().zip(gradients(&call, &old_grads)) {
            close(&format!("seed {seed} plain event {name}"), got, &expected);
        }
        // Weighted flows without a backward.
        let weights64: Vec<f64> = weights.iter().map(|&w| f64::from(w)).collect();
        for ((name, got), (_, expected)) in flow_values(&call.flows(&targets, &conditions, &weights64)).iter()
            .zip(flow_values(&call.flows_autodiff(&targets, &conditions, &weights64))) {
            close(&format!("seed {seed} flows {name}"), got, &expected);
        }
        // log P(e) with every ψ differentiated.
        let joint: Vec<ChainEvidence> = targets.iter().zip(&conditions).map(|(t, c)| conjunction(t, c)).collect();
        let old = call.log_evidence_autodiff(&joint);
        close("log evidence", &host(call.log_evidence(&joint)), &host(old.clone()));
        let old_grads = (old * weight.clone()).sum().backward();
        let new_grads = (call.log_evidence(&joint) * weight.clone()).sum().backward();
        for ((name, got), (_, expected)) in gradients(&call, &new_grads).iter().zip(gradients(&call, &old_grads)) {
            close(&format!("seed {seed} log evidence {name}"), got, &expected);
        }
    }
}

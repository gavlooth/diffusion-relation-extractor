//! The likelihood operation's gradients against central differences of its value, in every
//! tensor of the call, on random small cases: revealed fields with count limits, partial
//! labels (gap constraint and absent sets), supplied mentions, with and without soft
//! evidence, several documents in one call.
use burn::prelude::*;
use burn::tensor::Gradients;

use crate::chain_circuit::*;
use crate::chain_oracle::Toy;
use crate::plan::float;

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

/// The tensors of the call that carry a gradient.
#[derive(Debug, Clone, Copy)]
enum Input { Potential(usize), Table(usize), Gates, StopGates, InitialGates, StopInitialGate, Soft(usize), SoftEnd }

fn inputs(call: &ChainCall) -> Vec<Input> {
    let mut out: Vec<Input> = (0..CHAIN_FIELDS).flat_map(|field| [Input::Potential(field), Input::Table(field)]).collect();
    out.extend([Input::Gates, Input::StopGates, Input::InitialGates, Input::StopInitialGate]);
    if call.virtual_evidence.is_some() {
        out.extend((0..CHAIN_FIELDS).map(Input::Soft));
        out.push(Input::SoftEnd);
    }
    out
}

fn gradient(call: &ChainCall, input: Input, grads: &Gradients) -> Vec<f64> {
    fn one<const D: usize>(t: &Tensor<D>, grads: &Gradients) -> Vec<f64> {
        t.grad(grads).map(host).unwrap_or_else(|| vec![0.0; t.dims().iter().product()])
    }
    let soft = || call.virtual_evidence.as_ref().expect("soft evidence");
    match input {
        Input::Potential(field) => one(&call.potentials[field], grads),
        Input::Table(field) => one(&call.tables[field], grads),
        Input::Gates => one(&call.gates, grads),
        Input::StopGates => one(&call.stop_gates, grads),
        Input::InitialGates => one(&call.initial_gates, grads),
        Input::StopInitialGate => one(&call.stop_initial_gate, grads),
        Input::Soft(field) => one(&soft().values[field], grads),
        Input::SoftEnd => one(&soft().end, grads),
    }
}

/// The plain call with one element of one input moved by `delta`.
fn moved(call: &ChainCall, input: Input, index: usize, delta: f64) -> ChainCall {
    fn shift<const D: usize>(t: &Tensor<D>, index: usize, delta: f64) -> Tensor<D> {
        let mut values: Vec<f32> = host(t.clone()).into_iter().map(|v| v as f32).collect();
        values[index] += delta as f32;
        float(values, t.dims(), &t.device())
    }
    let mut call = call.clone();
    match input {
        Input::Potential(field) => call.potentials[field] = shift(&call.potentials[field], index, delta),
        Input::Table(field) => call.tables[field] = shift(&call.tables[field], index, delta),
        Input::Gates => call.gates = shift(&call.gates, index, delta),
        Input::StopGates => call.stop_gates = shift(&call.stop_gates, index, delta),
        Input::InitialGates => call.initial_gates = shift(&call.initial_gates, index, delta),
        Input::StopInitialGate => call.stop_initial_gate = shift(&call.stop_initial_gate, index, delta),
        Input::Soft(field) => { let v = call.virtual_evidence.as_mut().unwrap(); v.values[field] = shift(&v.values[field], index, delta); }
        Input::SoftEnd => { let v = call.virtual_evidence.as_mut().unwrap(); v.end = shift(&v.end, index, delta); }
    }
    call
}

/// ψ elements of fields revealed in the condition: their gradient is masked (S2 A.1).
fn masked(call: &ChainCall, input: Input, index: usize, conditions: &[ChainEvidence]) -> bool {
    let Input::Potential(field) = input else { return false };
    let [_, slots, classes] = call.potentials[field].dims();
    let (document, slot) = (index / (slots * classes), index / classes % slots);
    conditions[document].fields.get(slot).is_some_and(|fields| matches!(fields[field], FieldEvidence::Values(_)))
}

/// Every gradient of Σ_d w_d value_d against central differences of the value on the plain device.
fn check(call: &ChainCall, value: &dyn Fn(&ChainCall) -> Tensor<1>, weights: &[f32], conditions: Option<&[ChainEvidence]>, what: &str) {
    let device = call.gates.device();
    let grads = (value(call) * Tensor::<1>::from_floats(weights, &device)).sum().backward();
    let plain = call.without_autodiff();
    let loss = |call: &ChainCall| host(value(call)).iter().zip(weights).map(|(v, &w)| v * f64::from(w)).sum::<f64>();
    let step = 1e-2;
    for input in inputs(call) {
        let got = gradient(call, input, &grads);
        assert!(got.iter().any(|g| g.abs() > 1e-6), "{what} {input:?}: a nonzero gradient");
        for (index, &g) in got.iter().enumerate() {
            if conditions.is_some_and(|conditions| masked(call, input, index, conditions)) {
                assert_eq!(g, 0.0, "{what} {input:?}[{index}] is masked");
                continue;
            }
            let expected = (loss(&moved(&plain, input, index, step)) - loss(&moved(&plain, input, index, -step))) / (2.0 * step);
            assert!((g - expected).abs() <= 2e-3 + 1e-2 * expected.abs(), "{what} {input:?}[{index}]: {g} vs {expected}");
        }
    }
}

/// (target, condition) for documents of 3, 2, 1 and 2 slots.
fn short_cases() -> Vec<(ChainEvidence, ChainEvidence)> {
    let mut out = vec![cases().swap_remove(0)];
    let mut condition = ChainEvidence::hidden(2);
    condition.absent = vec![set(&[1], &[[0, 1]], &[[0, 0]])];
    let mut target = condition.clone();
    target.fields[0][0] = values(&[2]);
    target.stopped_by = Some(1);
    out.push((target, condition));
    let mut target = ChainEvidence::hidden(1);
    target.fields[0][1] = values(&[1]);
    out.push((target, ChainEvidence::hidden(1)));
    let mut condition = ChainEvidence::hidden(2);
    condition.supplied_mentions = Some(vec![[0, 0], [1, 1]]);
    let mut target = condition.clone();
    target.fields[1][3] = values(&[1]);
    out.push((target, condition));
    out
}

#[test]
fn likelihood_gradients_match_central_differences() {
    let (targets, conditions): (Vec<ChainEvidence>, Vec<ChainEvidence>) = cases().into_iter().unzip();
    let joint: Vec<ChainEvidence> = targets.iter().zip(&conditions).map(|(t, c)| conjunction(t, c)).collect();
    let weights = [0.7f32, -1.3, 0.4, 1.1];
    for (seed, soft) in [(81, false), (82, true)] {
        let toy = Toy::random(seed, 3, 4, 2, 3, 2, soft);
        let mut call = toy.call_repeated(&device().autodiff(), targets.len());
        leaves(&mut call);
        check(&call, &|call| call.event_nll(&targets, &conditions), &weights, Some(&conditions), &format!("seed {seed} event"));
        check(&call, &|call| call.log_evidence(&joint), &weights, None, &format!("seed {seed} log evidence"));
        // The event NLL read with its flows has the same gradients.
        let weight = Tensor::<1>::from_floats(weights.as_slice(), &call.gates.device());
        let plain = (call.event_nll(&targets, &conditions) * weight.clone()).sum().backward();
        let (nll, _) = call.event_nll_with_flows(&targets, &conditions);
        let with_flows = (nll * weight).sum().backward();
        for input in inputs(&call) {
            assert_eq!(gradient(&call, input, &with_flows), gradient(&call, input, &plain), "seed {seed} {input:?}");
        }
        // Documents of 3, 2, 1 and 2 slots in one call: their padding slots are never reached.
        let (short_targets, short_conditions): (Vec<ChainEvidence>, Vec<ChainEvidence>) = short_cases().into_iter().unzip();
        let mut short = call.clone();
        short.counts = short_targets.iter().map(|e| e.fields.len()).collect();
        short.documents = short.counts.iter().enumerate().map(|(row, &n)| ChainDocument { row, slots: (0..n).collect() }).collect();
        check(&short, &|call| call.event_nll(&short_targets, &short_conditions), &weights, Some(&short_conditions),
            &format!("seed {seed} short event"));
    }
}

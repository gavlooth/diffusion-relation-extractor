//! Plan §B3 WP1 tests on the toy (CPU, f64 enumeration oracle).
use burn::prelude::*;

use crate::chain_circuit::*;
use crate::chain_kernels::{Intrinsic, Transfer};
use crate::chain_oracle::{Toy, Tuple};
use crate::plan::float;

const TOLERANCE: f64 = 2e-4;

fn device() -> Device { Device::ndarray() }

fn host(tensor: Tensor<1>) -> Vec<f64> {
    tensor.into_data().convert::<f32>().into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()
}

fn host2(tensor: Tensor<2>) -> Vec<f64> {
    tensor.into_data().convert::<f32>().into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()
}

/// Toy of plan §B3: 3 slots, 4 states in 2 gate groups, relations {no-relation, A, B},
/// endpoint axis {token, NONE}.
fn toy(seed: u64, soft: bool) -> Toy { Toy::random(seed, 3, 4, 2, 3, 2, soft) }

fn values(values: &[usize]) -> FieldEvidence { FieldEvidence::Values(values.to_vec()) }

/// A spread of evidences: single values, alias sets, count limits, mixed slots.
fn evidences(slots: usize) -> Vec<ChainEvidence> {
    let mut out = vec![ChainEvidence::hidden(slots)];
    let mut e = ChainEvidence::hidden(slots);
    e.fields[0][0] = values(&[1]);
    out.push(e.clone());
    e.fields[0][2] = values(&[0, 1]);
    e.fields[1][3] = values(&[1]);
    out.push(e.clone());
    let mut f = ChainEvidence::hidden(slots);
    f.stopped_by = Some(1);
    out.push(f.clone());
    f.fields[0][4] = values(&[0]);
    out.push(f);
    let mut g = ChainEvidence::hidden(slots);
    g.continues_through = Some(1);
    g.fields[2][0] = values(&[2]);
    g.fields[2][1] = values(&[1]);
    out.push(g);
    let mut h = ChainEvidence::hidden(slots);
    h.stopped_by = Some(0);
    out.push(h);
    out
}

#[test]
fn t1_the_chain_is_normalised_over_legal_sequences() {
    for seed in 0..3 {
        let toy = toy(seed, false);
        let total: f64 = toy.sequences().iter().map(|s| toy.probability(s)).sum();
        assert!((total - 1.0).abs() < 1e-12, "enumerated mass {total}");
        let call = toy.call(&device());
        let log_z = host(call.log_evidence(&[ChainEvidence::hidden(3)]))[0];
        assert!(log_z.abs() < TOLERANCE, "device log Z {log_z}");
    }
}

#[test]
fn t2_event_masses_match_enumeration() {
    for soft in [false, true] {
        for seed in 0..3 {
            let toy = toy(10 + seed, soft);
            let call = toy.call(&device());
            for evidence in evidences(3) {
                let expected = toy.log_mass(&evidence, &evidence);
                let got = host(call.log_evidence(std::slice::from_ref(&evidence)))[0];
                assert!((got - expected).abs() < TOLERANCE, "soft {soft} seed {seed}: {got} vs {expected} for {evidence:?}");
            }
        }
    }
}

#[test]
fn t2_conditional_event_nll_matches_enumeration() {
    for soft in [false, true] {
        let toy = toy(20, soft);
        let call = toy.call(&device());
        let all = evidences(3);
        for condition in &all {
            for target in &all {
                let joint = crate::chain_circuit::conjunction(target, condition);
                let expected = toy.log_mass(condition, condition) - toy.log_mass(&joint, condition);
                let got = host(call.event_nll(std::slice::from_ref(target), std::slice::from_ref(condition)))[0];
                if expected.is_infinite() { assert!(got.is_infinite() || got > 30.0); continue; }
                assert!((got - expected).abs() < TOLERANCE, "{got} vs {expected}");
            }
        }
    }
}

#[test]
fn t8_zero_gates_give_w_and_the_block_product_matches_the_materialised_gate() {
    let toy = toy(30, false);
    let device = device();
    let states = toy.states;
    let log_w = float(toy.transition.iter().flatten().map(|p| p.ln() as f32).collect(), [states, states], &device);
    let transfer = Transfer::new(log_w, toy.groups);
    let x = float(vec![0.1, 0.4, 0.3, 0.2], [1, states], &device);
    let unit = Tensor::<3>::ones([1, toy.groups, toy.groups], &device);
    let plain = host2(transfer.forward(x.clone(), unit.clone(), transfer.normaliser(unit)));
    for to in 0..states {
        let expected: f64 = [0.1, 0.4, 0.3, 0.2].iter().enumerate().map(|(z, x)| x * toy.transition[z][to]).sum();
        assert!((plain[to] - expected).abs() < 1e-6);
    }
    // Block-gated product against RowNorm(W ⊙ exp G) materialised by the oracle.
    let gates = float(toy.gates[1].iter().flatten().map(|g| g.exp() as f32).collect(), [1, toy.groups, toy.groups], &device);
    let n = transfer.normaliser(gates.clone());
    let forward = host2(transfer.forward(x.clone(), gates.clone(), n.clone()));
    let y = float(vec![0.5, -0.2, 1.0, 0.3], [1, states], &device);
    let backward = host2(transfer.backward(y, gates, n));
    let xs = [0.1, 0.4, 0.3, 0.2];
    let ys = [0.5, -0.2, 1.0, 0.3];
    for z in 0..states {
        let expected: f64 = (0..states).map(|a| xs[a] * toy.transfer(1, a, z)).sum();
        assert!((forward[z] - expected).abs() < 1e-6);
        let expected: f64 = (0..states).map(|b| toy.transfer(1, z, b) * ys[b]).sum();
        assert!((backward[z] - expected).abs() < 1e-6);
    }
}

#[test]
fn t8_a_stop_gate_shifts_the_stop_logit() {
    let device = device();
    let intrinsic = Intrinsic::from_parameters(Tensor::zeros([2], &device), Tensor::zeros([2, 2], &device),
        float(vec![-0.7, 1.3], [2], &device), float(vec![0.2], [1], &device));
    let gates = float(vec![0.9, -2.0], [1, 2], &device);
    let (stop, cont) = intrinsic.stop(gates);
    let (stop, cont) = (host2(stop), host2(cont));
    for (z, (logit, gate)) in [(-0.7f64, 0.9f64), (1.3, -2.0)].into_iter().enumerate() {
        assert!(((stop[z] - cont[z]) - (logit + gate)).abs() < 1e-5);
        assert!((stop[z].exp() + cont[z].exp() - 1.0).abs() < 1e-6);
    }
}

/// Finite difference of the oracle's log P(target | condition) with one linear weight
/// moved and every local normaliser held.
fn moved(toy: &Toy, target: &ChainEvidence, condition: &ChainEvidence, change: impl Fn(&mut Toy, f64)) -> f64 {
    let step = 1e-5;
    let value = |sign: f64| {
        let mut moved = toy.clone();
        change(&mut moved, (sign * step).exp());
        let joint = crate::chain_circuit::conjunction(target, condition);
        moved.log_mass(&joint, condition) - moved.log_mass(condition, condition)
    };
    (value(1.0) - value(-1.0)) / (2.0 * step)
}

#[test]
fn t7_flows_are_the_gradient_in_log_weights_with_normalisers_held() {
    let toy = toy(40, true);
    let call = toy.call(&device());
    let mut condition = ChainEvidence::hidden(3);
    condition.fields[0][0] = values(&[1]);
    let mut target = ChainEvidence::hidden(3);
    target.fields[0][1] = values(&[0]);
    target.fields[1][0] = values(&[2]);
    let flows = call.flows(std::slice::from_ref(&target), std::slice::from_ref(&condition), &[1.0]);
    let difference = |positive: Tensor<1>, negative: Tensor<1>| -> Vec<f64> {
        host(positive).iter().zip(host(negative)).map(|(a, b)| a - b).collect()
    };
    let transition: Vec<f64> = host2(flows.positive.transition.clone()).iter().zip(host2(flows.negative.transition.clone()))
        .map(|(a, b)| a - b).collect();
    let initial = difference(flows.positive.initial.clone(), flows.negative.initial.clone());
    let stop = difference(flows.positive.stop.clone(), flows.negative.stop.clone());
    let cont = difference(flows.positive.cont.clone(), flows.negative.cont.clone());
    let first = difference(flows.positive.stop_initial.clone(), flows.negative.stop_initial.clone());
    let check = |got: f64, expected: f64, what: &str| assert!((got - expected).abs() < 1e-3, "{what}: {got} vs {expected}");
    for (a, b) in [(0, 0), (1, 3), (2, 1), (3, 2)] {
        check(transition[a * toy.states + b], moved(&toy, &target, &condition, |t, f| t.transition[a][b] *= f), "transition");
    }
    for z in 0..toy.states {
        check(initial[z], moved(&toy, &target, &condition, |t, f| t.initial[z] *= f), "initial");
        check(stop[z], moved(&toy, &target, &condition, |t, f| t.stop[z] *= f), "stop");
        check(cont[z], moved(&toy, &target, &condition, |t, f| t.cont[z] *= f), "continue");
    }
    check(first[0], moved(&toy, &target, &condition, |t, f| t.stop_initial[0] *= f), "slot-0 stop");
    check(first[1], moved(&toy, &target, &condition, |t, f| t.stop_initial[1] *= f), "slot-0 continue");
}

#[allow(dead_code)]
fn tuple(values: [usize; 5]) -> Tuple { values }

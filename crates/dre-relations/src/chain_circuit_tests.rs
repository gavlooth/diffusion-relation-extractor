//! Plan §B3 WP1 tests on the toy (CPU, f64 enumeration oracle).
use burn::prelude::*;

use crate::chain_circuit::*;
use crate::chain_kernels::{Intrinsic, Transfer};
use crate::chain_oracle::{Toy, Tuple};
use crate::plan::float;

const TOLERANCE: f64 = 2e-4;

#[allow(deprecated)]
fn device() -> Device { Device::ndarray() }

fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    tensor.into_data().convert::<f32>().try_into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()
}

fn host2(tensor: Tensor<2>) -> Vec<f64> { host(tensor) }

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
    let plain = host2(transfer.gated(unit.clone(), transfer.normaliser(unit)).forward(x.clone(), &crate::chain_kernels::Layout::own(1)));
    for to in 0..states {
        let expected: f64 = [0.1, 0.4, 0.3, 0.2].iter().enumerate().map(|(z, x)| x * toy.transition[z][to]).sum();
        assert!((plain[to] - expected).abs() < 1e-6);
    }
    // Block-gated product against RowNorm(W ⊙ exp G) materialised by the oracle.
    let gates = float(toy.gates[1].iter().flatten().map(|g| g.exp() as f32).collect(), [1, toy.groups, toy.groups], &device);
    let n = transfer.normaliser(gates.clone());
    let gated = transfer.gated(gates.clone(), n.clone());
    let layout = crate::chain_kernels::Layout::own(1);
    let forward = host2(gated.forward(x.clone(), &layout));
    let y = float(vec![0.5, -0.2, 1.0, 0.3], [1, states], &device);
    let backward = host2(gated.backward(y, &layout));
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

/// S2 F.2 Eq. (27)'s reach: every state path of a generative traversal enumerated (2 slots, 2
/// states, all paths of every count); the expected count of each edge is `reach`'s value.
#[test]
fn reach_is_the_generative_traversals_expected_edge_counts() {
    for seed in 0..3 {
        let toy = Toy::random(140 + seed, 2, 2, 2, 3, 2, false);
        let states = toy.states;
        let (mut initial, mut transition, mut stop, mut cont) = (vec![0.0; states], vec![0.0; states * states], vec![0.0; states], vec![0.0; states]);
        let (stop0, cont0) = toy.stop_first();
        let (mut first, mut total) = ([stop0, 0.0], stop0);
        let law = toy.initial_law();
        for count in 1..=toy.slots {
            let length = CHAIN_FIELDS * count;
            for code in 0..states.pow(length as u32) {
                let path: Vec<usize> = (0..length).map(|i| code / states.pow(i as u32) % states).collect();
                let mut p = cont0 * law[path[0]];
                for i in 1..length { p *= toy.transfer(i / CHAIN_FIELDS, path[i - 1], path[i]); }
                for boundary in 1..count { p *= toy.stop_at(boundary, path[CHAIN_FIELDS * boundary - 1]).1; }
                p *= toy.stop_at(count, path[length - 1]).0;
                total += p;
                first[1] += p;
                initial[path[0]] += p;
                for i in 1..length { transition[path[i - 1] * states + path[i]] += p; }
                for boundary in 1..count { cont[path[CHAIN_FIELDS * boundary - 1]] += p; }
                if count < toy.slots { stop[path[length - 1]] += p; }
            }
        }
        assert!((total - 1.0).abs() < 1e-12, "enumerated mass {total}");
        let reach = toy.call(&device()).reach(&[ChainEvidence::hidden(toy.slots)], &[1.0]);
        let check = |got: Vec<f64>, expected: &[f64], what: &str| for (g, e) in got.iter().zip(expected) {
            assert!((g - e).abs() < 1e-5, "seed {seed} {what}: {g} vs {e}");
        };
        check(host(reach.initial), &initial, "initial");
        check(host2(reach.transition), &transition, "transition");
        check(host(reach.stop), &stop, "stop");
        check(host(reach.cont), &cont, "continue");
        check(host(reach.stop_initial), &first, "slot-0 stop");
    }
}

#[test]
fn event_nll_backward_reuses_exact_weighted_flows() {
    let toy = toy(41, true);
    let device = device().autodiff();
    let call = toy.call(&device);
    let mut condition = ChainEvidence::hidden(3);
    condition.fields[0][0] = values(&[1]);
    let mut target = ChainEvidence::hidden(3);
    target.fields[0][1] = values(&[0]);
    target.fields[1][0] = values(&[2]);
    let weight = 0.7;
    let expected = call.flows(std::slice::from_ref(&target), std::slice::from_ref(&condition), &[weight]);
    let (nll, leaves) = call.event_nll_with_flows(std::slice::from_ref(&target), std::slice::from_ref(&condition));
    let grads = (nll * weight).sum().backward();
    let got = leaves.extract(&grads);
    let close = |actual: Vec<f64>, expected: Vec<f64>| {
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.into_iter().zip(expected) { assert!((a - b).abs() < 2e-4, "{a} vs {b}"); }
    };
    for (a, b) in [(&got.positive, &expected.positive), (&got.negative, &expected.negative)] {
        close(host(a.initial.clone()), host(b.initial.clone()));
        close(host2(a.transition.clone()), host2(b.transition.clone()));
        close(host(a.stop.clone()), host(b.stop.clone()));
        close(host(a.cont.clone()), host(b.cont.clone()));
        close(host(a.stop_initial.clone()), host(b.stop_initial.clone()));
    }
}

/// A condition with revealed fields in two slots.
fn condition() -> ChainEvidence {
    let mut c = ChainEvidence::hidden(3);
    c.fields[0][0] = values(&[1]);
    c.fields[0][3] = values(&[1]);
    c.fields[1][1] = values(&[0, 1]);
    c
}

/// Enumerated conditional law: sequences with weights summing to one.
fn law(toy: &Toy, condition: &ChainEvidence) -> Vec<(Vec<Tuple>, f64)> {
    let sequences: Vec<(Vec<Tuple>, f64)> = toy.sequences().into_iter().filter(|s| Toy::contains(condition, s))
        .map(|s| { let p = toy.probability(&s) * toy.soft_weight(&s, condition); (s, p) }).collect();
    let total: f64 = sequences.iter().map(|(_, p)| p).sum();
    sequences.into_iter().map(|(s, p)| (s, p / total)).collect()
}

#[test]
fn t2_marginals_and_stop_law_match_enumeration() {
    for soft in [false, true] {
        let toy = toy(80, soft);
        let call = toy.call(&device());
        let condition = condition();
        let marginals = call.marginals(std::slice::from_ref(&condition));
        let law = law(&toy, &condition);
        let relation = host(marginals.relation.clone());
        let endpoint = host(marginals.endpoints[2].clone());
        let empty = host(marginals.empty.clone());
        let stop = host(marginals.stop.clone());
        for slot in 0..3 {
            for r in 0..3 {
                let p: f64 = law.iter().filter(|(s, _)| s.len() > slot && s[slot][0] == r).map(|(_, p)| p).sum();
                assert!((relation[slot * 3 + r] - p).abs() < 1e-4, "relation {slot} {r}: {} vs {p}", relation[slot * 3 + r]);
            }
            for v in 0..2 {
                let p: f64 = law.iter().filter(|(s, _)| s.len() > slot && s[slot][3] == v).map(|(_, p)| p).sum();
                assert!((endpoint[slot * 2 + v] - p).abs() < 1e-4);
            }
            let p: f64 = law.iter().filter(|(s, _)| s.len() <= slot).map(|(_, p)| p).sum();
            assert!((empty[slot] - p).abs() < 1e-4);
        }
        for c in 0..=3 {
            let p: f64 = law.iter().filter(|(s, _)| s.len() == c).map(|(_, p)| p).sum();
            assert!((stop[c] - p).abs() < 1e-4);
        }
    }
}

#[test]
fn t4_joint_draws_follow_the_enumerated_law() {
    let toy = toy(90, true);
    let draws = 3000;
    let call = toy.call_repeated(&device(), draws);
    let condition = condition();
    let sample = call.sample(&call.condition_pass(&vec![condition.clone(); draws]), &ChainUniforms::from_seed(3, call.documents()));
    let law = law(&toy, &condition);
    let check = |event: &dyn Fn(&[Tuple]) -> bool| {
        let p: f64 = law.iter().filter(|(s, _)| event(s)).map(|(_, p)| p).sum();
        let q = sample.documents.iter().filter(|d| event(&d.facts)).count() as f64 / draws as f64;
        assert!((p - q).abs() < 4.0 * (p * (1.0 - p) / draws as f64).max(0.0).sqrt() + 0.005, "{p} vs {q}");
    };
    for c in 0..=3 { check(&|s: &[Tuple]| s.len() == c); }
    for slot in 0..3 { for r in 1..3 { check(&|s: &[Tuple]| s.len() > slot && s[slot][0] == r); } }
    for field in 1..5 { check(&|s: &[Tuple]| s.len() > 1 && s[1][field] == 1); }
    check(&|s: &[Tuple]| s.len() > 1 && s[0][1] == s[1][1] && s[0][4] == s[1][4]);
    for document in &sample.documents { assert!(Toy::contains(&condition, &document.facts)); }
}

#[test]
fn t6_confidence_held_row_leave_one_out_and_dependence_match_enumeration() {
    for soft in [false, true] {
        let toy = toy(100, soft);
        let device = device();
        let call = toy.call(&device);
        let condition = condition();
        let proposal = ChainSample { documents: vec![DocumentSample { count: 2, facts: vec![[1, 0, 1, 1, 0], [2, 1, 1, 0, 1]] }] };
        // Held rows for the revealed relation of slot 0 and the revealed s₀ of slot 1.
        let rows = [(FieldRef { slot: 0, field: 0 }, vec![f64::NEG_INFINITY, 0.7, -0.4]), (FieldRef { slot: 1, field: 1 }, vec![1.1, -0.6])];
        let held = held_rows(&device, &toy, &rows);
        let scores = call.scores(&call.condition_pass(std::slice::from_ref(&condition)), &proposal, &held);
        // c_i: a positive field at its drawn value, existence included, P(x_i = v); a ∅ field at
        // slot j ≥ ĉ the stop hazard P(count = ĉ | count ≥ ĉ). Two proposals: count 2 (the ∅ of
        // slot 2 is its own decision) and count 1 (slots 1 and 2 both follow the stop at 1, and the
        // positive fields of slot 0 pay for count > 0, which only the relation of slot 0 reveals).
        let mut first_only = ChainEvidence::hidden(3);
        first_only.fields[0][0] = values(&[1]);
        let short = ChainSample { documents: vec![DocumentSample { count: 1, facts: vec![[1, 0, 1, 1, 0]] }] };
        let short_scores = call.scores(&call.condition_pass(std::slice::from_ref(&first_only)), &short, &held);
        assert_confidence(&toy, &condition, &proposal, &scores, soft);
        assert_confidence(&toy, &first_only, &short, &short_scores, soft);
        assert_remask(&toy, &condition, &scores, &rows);
        // A re-masked field's soft-mask law (`left_out_marginals`) is the law r_f reads: its mass
        // at the revealed values is e^{r_f}, and with the stopped part it sums to one.
        for (field, _) in &rows {
            let FieldEvidence::Values(revealed) = &condition.fields[field.slot][field.field] else { panic!("a revealed field") };
            let at = vec![(0..toy.slots).map(|slot| slot == field.slot).collect::<Vec<_>>()];
            let law = call.left_out_marginals(std::slice::from_ref(&condition), field.field, &at, &held);
            let row = if field.field == 0 { law.relation } else { law.endpoints[field.field - 1].clone() };
            let row = row.inner().to_data().convert::<f64>().to_vec::<f64>().unwrap();
            let classes = row.len() / toy.slots;
            let row = &row[field.slot * classes..(field.slot + 1) * classes];
            let empty = law.empty.inner().to_data().convert::<f64>().to_vec::<f64>().unwrap()[field.slot];
            let at_revealed = revealed.iter().map(|&v| row[v]).sum::<f64>();
            let r = scores.remask[0][field.slot][field.field].unwrap();
            assert!((at_revealed.ln() - r).abs() < 2e-4, "soft {soft} {field:?}: left-out law {at_revealed} vs e^r {}", r.exp());
            assert!((row.iter().sum::<f64>() + empty - 1.0).abs() < 1e-4, "soft {soft} {field:?}: the left-out law sums to one");
        }
        // δ_i of Eq. (12): three candidates with one EMPTY, EMPTY candidates at two slots, and two
        // EMPTY candidates in one slot (leaving one out keeps the other's bound).
        assert_dependence(&toy, &call, &condition, &proposal, &[FieldRef { slot: 0, field: 1 }, FieldRef { slot: 1, field: 0 }, FieldRef { slot: 2, field: 0 }], soft);
        assert_dependence(&toy, &call, &first_only, &short, &[FieldRef { slot: 0, field: 3 }, FieldRef { slot: 2, field: 4 }, FieldRef { slot: 1, field: 0 }], soft);
        assert_dependence(&toy, &call, &first_only, &short,
            &[FieldRef { slot: 1, field: 0 }, FieldRef { slot: 1, field: 2 }, FieldRef { slot: 0, field: 3 }, FieldRef { slot: 2, field: 4 }], soft);
    }
}

/// c_i against enumeration: a positive field at its drawn value, existence included, P(x_i = v);
/// a ∅ field at slot j ≥ ĉ the stop hazard P(count = ĉ | count ≥ ĉ).
fn assert_confidence(toy: &Toy, condition: &ChainEvidence, proposal: &ChainSample, scores: &CallScores, soft: bool) {
    let law = law(toy, condition);
    let mass = |event: &dyn Fn(&[Tuple]) -> bool| law.iter().filter(|(s, _)| event(s)).map(|(_, p)| p).sum::<f64>();
    let count = proposal.documents[0].count;
    for slot in 0..toy.slots {
        for field in 0..5 {
            let got = scores.confidence[0][slot][field];
            if condition.fields[slot][field] != FieldEvidence::Hidden { assert!(got.is_none()); continue; }
            let p = if slot < count {
                let v = proposal.documents[0].facts[slot][field];
                mass(&|s| s.len() > slot && s[slot][field] == v)
            } else { mass(&|s| s.len() == count) / mass(&|s| s.len() >= count) };
            assert!((got.unwrap() - p.ln()).abs() < 2e-4, "soft {soft} c {slot} {field}: {} vs {}", got.unwrap(), p.ln());
        }
    }
}

/// δ_i of Eq. (12) against enumeration: |ℓ(C) − ℓ(C ∖ {i}) − ℓ({i}) + ℓ(∅)|, candidates fixed to
/// the proposal's values, EMPTY candidates bounding the stop.
fn assert_dependence(toy: &Toy, call: &ChainCall, condition: &ChainEvidence, proposal: &ChainSample, candidates: &[FieldRef], soft: bool) {
    let deltas = call.dependence(&call.condition_pass(std::slice::from_ref(condition)), proposal, &[candidates.to_vec()]);
    let count = proposal.documents[0].count;
    let fixed = |e: &mut ChainEvidence, c: FieldRef| if c.slot < count {
        e.fields[c.slot][c.field] = values(&[proposal.documents[0].facts[c.slot][c.field]]);
    } else { e.stopped_by = Some(e.stopped_by.map_or(c.slot, |s| s.min(c.slot))); };
    let all_but = |skip: Option<usize>| {
        let mut e = condition.clone();
        for (index, &c) in candidates.iter().enumerate() { if Some(index) != skip { fixed(&mut e, c); } }
        e
    };
    let only = |index: usize| { let mut e = condition.clone(); fixed(&mut e, candidates[index]); e };
    for index in 0..candidates.len() {
        let l = |e: &ChainEvidence| toy.log_mass(e, condition);
        let expected = (l(&all_but(None)) - l(&all_but(Some(index))) - l(&only(index)) + l(condition)).abs();
        assert!((deltas[0][index] - expected).abs() < 3e-4, "soft {soft} δ {index}: {} vs {expected}, all {:?}", deltas[0][index], deltas[0]);
    }
}

/// r_f against enumeration: P(x_f ∈ E_f | rest) on the circuit with f's ψ row held.
fn assert_remask(toy: &Toy, condition: &ChainEvidence, scores: &CallScores, rows: &[(FieldRef, Vec<f64>)]) {
    for (at, row) in rows {
        let mut moved = toy.clone();
        moved.potential[at.field][at.slot] = row.clone();
        let mut rest = condition.clone();
        rest.fields[at.slot][at.field] = FieldEvidence::Hidden;
        let expected = moved.log_mass(condition, condition) - moved.log_mass(&rest, condition);
        let got = scores.remask[0][at.slot][at.field].expect("held field scored");
        assert!((got - expected).abs() < 2e-4, "r {at:?}: {got} vs {expected}");
    }
}

/// Held rows zero everywhere but the given (field, row) pairs, those fields flagged as held.
fn held_rows(device: &Device, toy: &Toy, rows: &[(FieldRef, Vec<f64>)]) -> HeldRows {
    let tensor = |field: usize| {
        let classes = toy.potential[field][0].len();
        let mut values = vec![0.0f32; toy.slots * classes];
        for (at, row) in rows.iter().filter(|(at, _)| at.field == field) {
            for (v, &x) in row.iter().enumerate() { values[at.slot * classes + v] = x as f32; }
        }
        float(values, [1, toy.slots, classes], device)
    };
    let mut flags = vec![[false; 5]; toy.slots];
    for (at, _) in rows { flags[at.slot][at.field] = true; }
    HeldRows { relation: tensor(0), endpoints: std::array::from_fn(|field| tensor(field + 1)), held: vec![flags], byte_sums: None }
}

/// T6 for a revealed ∅: `scores` leaves it unscored (a revealed ∅ is only a stop bound in the
/// evidence, so it has no value set to leave out); `revealed_empty` gives its r_f, the stop hazard
/// log P(count = e | count ≥ e, every other revealed field) with its own stop bound removed and the
/// next-lowest revealed ∅ still bounding, on the circuit with the field's held ψ row and no soft
/// evidence on it.
#[test]
fn t6_revealed_empty_leave_one_out_matches_enumeration() {
    for soft in [false, true] {
        let toy = toy(120, soft);
        let device = device();
        let call = toy.call(&device);
        // The relation of slot 2 revealed ∅ after slots 0 and 1: the call's condition stops by 2.
        let mut state = condition();
        state.stopped_by = Some(2);
        let held = held_rows(&device, &toy, &[(FieldRef { slot: 2, field: 0 }, vec![0.0; 3])]);
        let proposal = ChainSample { documents: vec![DocumentSample { count: 2, facts: vec![[1, 0, 1, 1, 0], [2, 1, 1, 0, 1]] }] };
        let scores = call.scores(&call.condition_pass(std::slice::from_ref(&state)), &proposal, &held);
        assert!(scores.remask[0][2][0].is_none(), "scores holds no value set for a revealed ∅");
        // Cases: (field, every other revealed field) for the relation ∅ of slot 2 after two
        // revealed slots (no other bound), for s₁ ∅ at slot 1 with a relation ∅ revealed at slot 2
        // that still bounds, and for the relation ∅ of slot 2 with only slot 0 revealed (count 1
        // still possible, so the hazard differs from P(count ≤ 2)).
        let mut later = ChainEvidence::hidden(3);
        later.fields[0][0] = values(&[1]);
        let first_only = later.clone();
        later.stopped_by = Some(2);
        for (field, rest, row) in [(FieldRef { slot: 2, field: 0 }, condition(), vec![f64::NEG_INFINITY, 0.3, -0.8]),
            (FieldRef { slot: 1, field: 2 }, later, vec![0.9, -0.2]),
            (FieldRef { slot: 2, field: 0 }, first_only, vec![f64::NEG_INFINITY, -0.5, 0.4])] {
            assert_revealed_empty(&toy, &call, &rest, field, row, soft);
        }
    }
}

/// r_f of a revealed ∅ against enumeration: the hazard at its slot on the circuit with the field's
/// ψ row held at `row`, no soft evidence on it, its own stop bound removed.
fn assert_revealed_empty(toy: &Toy, call: &ChainCall, rest: &ChainEvidence, field: FieldRef, row: Vec<f64>, soft: bool) {
    let held = held_rows(&device(), toy, &[(field, row.clone())]);
    let got = call.revealed_empty(std::slice::from_ref(rest), &[field], &held)[0];
    let mut moved = toy.clone();
    moved.potential[field.field][field.slot] = row;
    if let Some(values) = moved.virtual_values.as_mut() { values[field.field][field.slot].fill(0.0); }
    if let Some(end) = moved.virtual_end.as_mut() { end[field.slot][field.field] = 0.0; }
    let mut reached = rest.clone();
    if field.slot > 0 { reached.continues_through = Some(rest.continues_through.map_or(field.slot - 1, |s| s.max(field.slot - 1))); }
    let mut stopped = reached.clone();
    stopped.stopped_by = Some(rest.stopped_by.map_or(field.slot, |bound| bound.min(field.slot)));
    let expected = moved.log_mass(&stopped, rest) - moved.log_mass(&reached, rest);
    assert!(expected.is_finite() && expected < -1e-3, "soft {soft} {field:?}: a nontrivial case ({expected})");
    assert!((got - expected).abs() < 2e-4, "soft {soft} r {field:?}: {got} vs {expected}");
}

/// Supplied mentions (S0 mode 1, plan §A1.6) on the toy's endpoint axis {0, 1}: every positive
/// slot's subject and object (start, end) pair is one of (0,0), (0,1), (1,1).
fn provided(mut evidence: ChainEvidence) -> ChainEvidence {
    evidence.supplied_mentions = Some(vec![[0, 0], [0, 1], [1, 1]]);
    evidence
}

/// Revealed fields that cut the pairs: o₀ = 1 at slot 0 leaves the object pair (1,1); s₀ = 0 at
/// slot 1 leaves the subject pairs (0,0) and (0,1).
fn provided_condition() -> ChainEvidence {
    let mut c = ChainEvidence::hidden(3);
    c.fields[0][0] = values(&[1]);
    c.fields[0][3] = values(&[1]);
    c.fields[1][1] = values(&[0]);
    provided(c)
}

#[test]
fn t2_supplied_mention_marginals_match_enumeration() {
    for soft in [false, true] {
        let toy = toy(130, soft);
        let call = toy.call(&device());
        for condition in [provided(ChainEvidence::hidden(3)), provided_condition()] {
            let marginals = call.marginals(std::slice::from_ref(&condition));
            let law = law(&toy, &condition);
            let p = |event: &dyn Fn(&[Tuple]) -> bool| law.iter().filter(|(s, _)| event(s)).map(|(_, p)| p).sum::<f64>();
            let check = |got: f64, expected: f64, what: &str| assert!((got - expected).abs() < 1e-4, "soft {soft} {what}: {got} vs {expected}");
            let relation = host(marginals.relation.clone());
            let endpoints = marginals.endpoints.clone().map(host);
            let empty = host(marginals.empty.clone());
            for slot in 0..3 {
                for r in 0..3 { check(relation[slot * 3 + r], p(&|s| s.len() > slot && s[slot][0] == r), "relation"); }
                for field in 1..5 {
                    for v in 0..2 { check(endpoints[field - 1][slot * 2 + v], p(&|s| s.len() > slot && s[slot][field] == v), "endpoint"); }
                }
                check(empty[slot], p(&|s| s.len() <= slot), "empty");
            }
            let stop = host(marginals.stop.clone());
            for c in 0..=3 { check(stop[c], p(&|s| s.len() == c), "stop"); }
        }
    }
}

#[test]
fn t4_supplied_mention_draws_follow_the_enumerated_law() {
    let toy = toy(140, true);
    let draws = 3000;
    let call = toy.call_repeated(&device(), draws);
    let condition = provided_condition();
    let sample = call.sample(&call.condition_pass(&vec![condition.clone(); draws]), &ChainUniforms::from_seed(5, call.documents()));
    let law = law(&toy, &condition);
    let check = |event: &dyn Fn(&[Tuple]) -> bool| {
        let p: f64 = law.iter().filter(|(s, _)| event(s)).map(|(_, p)| p).sum();
        let q = sample.documents.iter().filter(|d| event(&d.facts)).count() as f64 / draws as f64;
        assert!((p - q).abs() < 4.0 * (p * (1.0 - p) / draws as f64).max(0.0).sqrt() + 0.005, "{p} vs {q}");
    };
    for c in 0..=3 { check(&|s: &[Tuple]| s.len() == c); }
    for slot in 0..3 {
        for r in 1..3 { check(&|s: &[Tuple]| s.len() > slot && s[slot][0] == r); }
        for mention in [[0, 0], [0, 1], [1, 1]] {
            check(&|s: &[Tuple]| s.len() > slot && [s[slot][1], s[slot][2]] == mention);
            check(&|s: &[Tuple]| s.len() > slot && [s[slot][3], s[slot][4]] == mention);
        }
    }
    check(&|s: &[Tuple]| s.len() > 1 && s[0][1] == s[1][1] && s[0][4] == s[1][4]);
    for document in &sample.documents { assert!(Toy::contains(&condition, &document.facts)); }
}

/// T6 with supplied mentions: c_i, the held-row r_f of a relation, a start and an end (the held
/// row of one endpoint reweighs its pair's mentions), δ, and a revealed ∅ of an endpoint, whose
/// held row enters through its pair.
#[test]
fn t6_supplied_mention_scores_dependence_and_revealed_empty_match_enumeration() {
    for soft in [false, true] {
        let toy = toy(150, soft);
        let device = device();
        let call = toy.call(&device);
        let condition = provided_condition();
        let proposal = ChainSample { documents: vec![DocumentSample { count: 2, facts: vec![[1, 0, 1, 1, 1], [2, 0, 0, 0, 1]] }] };
        let rows = [(FieldRef { slot: 0, field: 0 }, vec![f64::NEG_INFINITY, 0.7, -0.4]), (FieldRef { slot: 0, field: 3 }, vec![0.4, -0.9]),
            (FieldRef { slot: 1, field: 1 }, vec![1.1, -0.6])];
        let held = held_rows(&device, &toy, &rows);
        let scores = call.scores(&call.condition_pass(std::slice::from_ref(&condition)), &proposal, &held);
        let mut first_only = ChainEvidence::hidden(3);
        first_only.fields[0][0] = values(&[1]);
        let first_only = provided(first_only);
        let short = ChainSample { documents: vec![DocumentSample { count: 1, facts: vec![[1, 0, 1, 1, 1]] }] };
        let short_scores = call.scores(&call.condition_pass(std::slice::from_ref(&first_only)), &short, &held);
        assert_confidence(&toy, &condition, &proposal, &scores, soft);
        assert_confidence(&toy, &first_only, &short, &short_scores, soft);
        assert_remask(&toy, &condition, &scores, &rows);
        assert_dependence(&toy, &call, &condition, &proposal, &[FieldRef { slot: 0, field: 1 }, FieldRef { slot: 1, field: 0 }, FieldRef { slot: 2, field: 0 }], soft);
        assert_dependence(&toy, &call, &first_only, &short, &[FieldRef { slot: 0, field: 4 }, FieldRef { slot: 1, field: 0 }, FieldRef { slot: 2, field: 4 }], soft);
        assert_dependence(&toy, &call, &condition, &proposal, &[FieldRef { slot: 1, field: 3 }, FieldRef { slot: 1, field: 4 }, FieldRef { slot: 0, field: 2 }], soft);
        assert_revealed_empty(&toy, &call, &condition, FieldRef { slot: 2, field: 0 }, vec![f64::NEG_INFINITY, 0.3, -0.8], soft);
        assert_revealed_empty(&toy, &call, &condition, FieldRef { slot: 2, field: 2 }, vec![0.9, -0.2], soft);
    }
}

#[test]
fn t9_the_state_split_keeps_the_law_and_the_gate_meaning() {
    let toy = toy(110, true);
    let split = toy.split(2);
    assert_eq!(split.states, 8);
    for evidence in evidences(3).iter().chain([condition()].iter()) {
        let expected = toy.log_mass(evidence, evidence);
        assert!((split.log_mass(evidence, evidence) - expected).abs() < 1e-10);
        let got = host(split.call(&device()).log_evidence(std::slice::from_ref(evidence)))[0];
        assert!((got - expected).abs() < TOLERANCE, "{got} vs {expected}");
    }
}

fn gpu() -> Device {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    dre_core::gpu_device()
}

#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn device_events_marginals_and_flows_match_enumeration_gpu() {
    let device = gpu();
    let toy = toy(120, true);
    let call = toy.call(&device);
    for evidence in evidences(3) {
        let expected = toy.log_mass(&evidence, &evidence);
        let got = host(call.log_evidence(std::slice::from_ref(&evidence)))[0];
        assert!((got - expected).abs() < 1e-3, "{got} vs {expected}");
    }
    let condition = condition();
    let marginals = call.marginals(std::slice::from_ref(&condition));
    let law = law(&toy, &condition);
    let stop = host(marginals.stop);
    for c in 0..=3 {
        let p: f64 = law.iter().filter(|(s, _)| s.len() == c).map(|(_, p)| p).sum();
        assert!((stop[c] - p).abs() < 1e-3);
    }
    let flows = toy.call(&device.clone().autodiff()).flows(std::slice::from_ref(&condition), &[ChainEvidence::hidden(3)], &[1.0]);
    assert!(host(flows.positive.transition.reshape([16])).iter().all(|v| v.is_finite() && *v >= -1e-4));
}

/// A random call at production size: D documents of Q slots, S states, N + 1 endpoint values.
fn large_call(device: &Device, documents: usize, states: usize, slots: usize, width: usize, relations: usize) -> ChainCall {
    use burn::tensor::Distribution;
    let groups = 32;
    let normal = |shape: [usize; 3], scale: f64| Tensor::<3>::random(shape, Distribution::Normal(0.0, scale), device);
    let potentials = std::array::from_fn(|field| normal([documents, slots, if field == 0 { relations } else { width }], 2.0));
    let tables = std::array::from_fn(|field| normal([documents, if field == 0 { relations } else { width }, states], 0.5));
    let log_transition = burn::tensor::activation::log_softmax(Tensor::<2>::random([states, states], Distribution::Normal(0.0, 1.0), device), 1);
    ChainCall {
        documents: (0..documents).map(|row| ChainDocument { row, slots: (0..slots).collect() }).collect(), counts: vec![slots; documents],
        ends: vec![CanvasEnd::Cap; documents],
        potentials, tables,
        gates: Tensor::<4>::random([documents, slots, groups, groups], Distribution::Normal(0.0, 0.3), device).exp(),
        stop_gates: normal([documents, slots, states], 0.3),
        initial_gates: Tensor::zeros([documents, states], device), stop_initial_gate: Tensor::zeros([documents], device),
        virtual_evidence: None,
        log_initial: Tensor::full([states], -(states as f32).ln(), device), log_transition,
        stop: Tensor::full([states], -3.0, device), stop_initial: Tensor::full([1], -3.0, device),
        groups, rows: documents, queries: slots, temperature: 1.0, byte_sums: None,
    }
}

/// The labelled facts and absent sets of the cost check (endpoint values, not slots).
fn cost_labels(absent: usize) -> (Vec<TupleSet>, Vec<TupleSet>) {
    let facts = (0..5).map(|k| TupleSet { relations: vec![1 + k], subjects: vec![[k, k + 1], [k + 2, k + 2]],
        objects: vec![[k + 10, k + 11]] }).collect();
    let absent = (0..absent).map(|k| TupleSet { relations: vec![2 + k % 9], subjects: vec![[k, k]], objects: vec![[k + 30, k + 31]] }).collect();
    (facts, absent)
}

/// Training-shaped evidence on one document of `slots` slots: the cost check's labelled facts
/// at fixed positions (10, 40, 90, 150, 200 at 256 slots, scaled with the slot count) with the gap
/// constraint and absent sets, relations of even facts revealed in the condition, the subject and
/// object starts of every fact revealed in the target.
fn training_evidence(slots: usize, absent: usize) -> (ChainEvidence, ChainEvidence) {
    let (facts, absent_sets) = cost_labels(absent);
    let positions = [10, 40, 90, 150, 200].map(|position| position * slots / 256).to_vec();
    let mut condition = ChainEvidence::hidden(slots);
    condition.absent = absent_sets;
    for (k, &slot) in positions.iter().enumerate().step_by(2) { condition.fields[slot][0] = FieldEvidence::Values(facts[k].relations.clone()); }
    condition.continues_through = Some(positions[4]);
    let mut target = condition.clone();
    for (k, &slot) in positions.iter().enumerate() {
        target.fields[slot][1] = FieldEvidence::Values(vec![facts[k].subjects[0][0]]);
        target.fields[slot][3] = FieldEvidence::Values(vec![facts[k].objects[0][0]]);
    }
    let gap = GapConstraint { facts, positions };
    condition.gap_constraint = Some(gap.clone());
    target.gap_constraint = Some(gap);
    (target, condition)
}

/// The exhaustive shape of the same facts: slots 0..4 hold them (relations of even facts revealed
/// in the condition, subject and object starts in the target), END at slot 5; no program rows.
fn exhaustive_evidence(slots: usize) -> (ChainEvidence, ChainEvidence) {
    let (facts, _) = cost_labels(0);
    let mut condition = ChainEvidence::hidden(slots);
    for (k, fact) in facts.iter().enumerate().step_by(2) { condition.fields[k][0] = FieldEvidence::Values(fact.relations.clone()); }
    let mut target = condition.clone();
    for (k, fact) in facts.iter().enumerate() {
        target.fields[k][1] = FieldEvidence::Values(vec![fact.subjects[0][0]]);
        target.fields[k][3] = FieldEvidence::Values(vec![fact.objects[0][0]]);
    }
    target.continues_through = Some(facts.len() - 1);
    target.stopped_by = Some(facts.len());
    (target, condition)
}

/// Every circuit query of one training microbatch at 1,024 states × 256 slots for 12 and 25
/// documents, cold and warm, with the device's peak memory per query; the event queries on the
/// partial-label shape (gap constraint and 20 absent sets: program rows on every slot) and the
/// exhaustive shape. Every head tensor is tracked, as in training; the backend sweeps each
/// query's dropped graph before the next.
#[test]
#[ignore = "CUDA cost check at 1,024 states × 256 slots; requires DRE_TEST_GPU=1"]
fn training_cost_at_1024_states_and_256_slots_gpu() {
    let device = gpu().autodiff();
    let (states, slots, width, relations) = (1024, 256, 513, 100);
    for documents in [12, 25] {
        let mut call = large_call(&device, documents, states, slots, width, relations);
        call.potentials = call.potentials.map(|p| p.require_grad());
        call.tables = call.tables.map(|t| t.require_grad());
        call.gates = call.gates.require_grad();
        call.stop_gates = call.stop_gates.require_grad();
        let mut plain = ChainEvidence::hidden(slots);
        for slot in 0..20 { plain.fields[slot][0] = FieldEvidence::Values(vec![1 + slot % 7]); }
        let plain = vec![plain; documents];
        let (facts, absent) = cost_labels(20);
        let (facts, absent) = (vec![facts; documents], vec![absent; documents]);
        // Each query runs twice: the first includes the kernels' compilation, the second is the steady cost.
        let timed = |label: &str, query: &mut dyn FnMut()| for pass in ["cold", "warm"] {
            reset_peak();
            let start = std::time::Instant::now();
            query();
            let seconds = start.elapsed().as_secs_f64();
            let (committed, _) = peak_bytes();
            eprintln!("D = {documents} {label} {pass}: {seconds:.3} s, peak {:.1} MB", committed as f64 / 1e6);
            device.memory_cleanup();
        };
        let (partial_target, partial_condition) = training_evidence(slots, 20);
        let (exhaustive_target, exhaustive_condition) = exhaustive_evidence(slots);
        for (shape, target, condition) in [("partial", partial_target, partial_condition), ("exhaustive", exhaustive_target, exhaustive_condition)] {
            let (target, condition) = (vec![target; documents], vec![condition; documents]);
            let nll = || {
                let nll = call.event_nll(&target, &condition);
                assert!(host(nll.clone().detach()).iter().all(|v| v.is_finite() && *v >= -1e-3));
                nll
            };
            timed(&format!("{shape} event_nll forward"), &mut || { nll(); });
            timed(&format!("{shape} event_nll forward and backward"), &mut || {
                let grads = nll().sum().backward();
                assert!(host(call.gates.grad(&grads).expect("gate gradient").sum()).iter().all(|v| v.is_finite()));
            });
            timed(&format!("{shape} event_nll plus flows backward"), &mut || {
                let (nll, leaves) = call.event_nll_with_flows(&target, &condition);
                let gradients = nll.sum().backward();
                let flows = leaves.extract(&gradients);
                assert!(host(flows.positive.transition.clone().sum()).iter().all(|v| v.is_finite()));
            });
        }
        let (target, condition) = training_evidence(slots, 20);
        let (target, condition) = (vec![target; documents], vec![condition; documents]);
        timed("flows", &mut || {
            let flows = call.flows(&target, &condition, &vec![1.0; documents]);
            assert!(host(flows.positive.transition.clone().sum()).iter().all(|v| v.is_finite()));
        });
        timed("marginals", &mut || assert!(host(call.marginals(&plain).stop).iter().sum::<f64>().is_finite()));
        timed("sample", &mut || { call.sample(&call.condition_pass(&plain), &ChainUniforms::from_seed(1, call.documents())); });
        timed("subsequence", &mut || {
            let draw = call.labelled_subsequence(&facts, &absent, &ChainUniforms::from_seed(2, call.documents())).unwrap();
            assert!(draw.log_probability.iter().all(|p| p.is_finite()));
        });
    }
}

/// Committed device bytes after the backend's cleanup: on an autodiff device it first sweeps the
/// graphs of dropped outputs (Burn otherwise sweeps only after a backward), then releases free pages.
#[cfg(feature = "cuda")]
fn committed_after_cleanup(device: &Device) -> u64 {
    device.memory_cleanup();
    device.sync().expect("device synchronisation");
    burn::cubecl::cuda::cuda_memory_usage().committed_bytes
}

#[cfg(not(feature = "cuda"))]
fn committed_after_cleanup(_: &Device) -> u64 { 0 }

/// Where event_nll's device memory goes at 1,024 states and D = 12, by measurement: the autodiff
/// call with gradients against the same call on the plain device; peak against Q (16, 64, 256);
/// peak against the slot programs' rows (no gap constraint and no absent set, the gap constraint
/// alone, the gap constraint with 20 absent sets); every run after the previous one's output is
/// dropped and the pool cleaned, and the memory the output's graph holds once the run is done.
#[test]
#[ignore = "CUDA memory breakdown at 1,024 states; requires DRE_TEST_GPU=1"]
fn training_memory_breakdown_gpu() {
    let (documents, states, width, relations) = (12, 1024, 513, 100);
    let gb = |bytes: u64| bytes as f64 / 1e9;
    let run = |autodiff: bool, slots: usize, gap: bool, absent: usize, repeats: usize| {
        let device = if autodiff { gpu().autodiff() } else { gpu() };
        let mut call = large_call(&device, documents, states, slots, width, relations);
        if autodiff {
            call.potentials = call.potentials.map(|p| p.require_grad());
            call.gates = call.gates.require_grad();
        }
        let (mut target, mut condition) = training_evidence(slots, absent);
        if !gap { target.gap_constraint = None; condition.gap_constraint = None; }
        let (target, condition) = (vec![target; documents], vec![condition; documents]);
        let joint: Vec<ChainEvidence> = target.iter().zip(&condition).map(|(t, c)| conjunction(t, c)).collect();
        let rows: Vec<usize> = call.inputs(&joint, &condition).programs.iter().flatten().map(|p| p.sources.len()).collect();
        let base = committed_after_cleanup(&device);
        for pass in 0..repeats {
            reset_peak();
            let start = std::time::Instant::now();
            let nll = call.event_nll(&target, &condition);
            assert!(host(nll.clone().detach()).iter().all(|v| v.is_finite()));
            let seconds = start.elapsed().as_secs_f64();
            let peak = peak_bytes().0.saturating_sub(base);
            let held = committed_after_cleanup(&device).saturating_sub(base);
            drop(nll);
            let after = committed_after_cleanup(&device).saturating_sub(base);
            eprintln!("MEMORY autodiff {autodiff} Q {slots} gap {gap} absent {absent} run {pass}: {seconds:.1} s, peak {:.2} GB, \
                held by the output {:.2} GB, after drop {:.2} GB; joint program slots {}, rows per program max {} mean {:.1}",
                gb(peak), gb(held), gb(after), rows.len(), rows.iter().max().copied().unwrap_or(0),
                rows.iter().sum::<usize>() as f64 / rows.len().max(1) as f64);
        }
    };
    // DRE_MEMORY_CASE runs one case in a fresh process: memory an earlier case's graph keeps is
    // not released, so later cases in the same process start on it.
    let case = std::env::var("DRE_MEMORY_CASE").ok();
    let wanted = |name: &str| case.as_deref().is_none_or(|case| case == name);
    if wanted("autodiff") { run(true, 256, true, 20, 2); }
    if wanted("plain") { run(false, 256, true, 20, 1); }
    for slots in [16, 64] { if wanted(&format!("q{slots}")) { run(true, slots, true, 20, 1); } }
    if wanted("absent0") { run(true, 256, true, 0, 1); }
    if wanted("nogap") { run(true, 256, false, 0, 1); }
}

#[cfg(feature = "cuda")]
fn peak_bytes() -> (u64, u64) {
    let usage = burn::cubecl::cuda::cuda_memory_usage();
    (usage.peak_committed_bytes as u64, usage.peak_reserved_bytes as u64)
}

#[cfg(not(feature = "cuda"))]
fn peak_bytes() -> (u64, u64) { (0, 0) }

#[cfg(feature = "cuda")]
fn reset_peak() { burn::cubecl::cuda::reset_cuda_memory_peaks(); }

#[cfg(not(feature = "cuda"))]
fn reset_peak() {}

/// labelled_subsequence at 1,024 states: by slot count and absent sets, one document and a
/// batch of 12, cold and warm, with the device's peak memory.
#[test]
#[ignore = "CUDA cost check of labelled_subsequence at 1,024 states; requires DRE_TEST_GPU=1"]
fn subsequence_cost_at_1024_states_gpu() {
    let device = gpu().autodiff();
    let (states, width, relations) = (1024, 513, 100);
    let run = |documents: usize, slots: usize, absent: usize| {
        let call = large_call(&device, documents, states, slots, width, relations);
        let (facts, absent_sets) = cost_labels(absent);
        let (facts, absent_sets) = (vec![facts; documents], vec![absent_sets; documents]);
        let uniforms = ChainUniforms::from_seed(2, call.documents());
        for pass in ["cold", "warm"] {
            reset_peak();
            let start = std::time::Instant::now();
            let draw = call.labelled_subsequence(&facts, &absent_sets, &uniforms).unwrap();
            let seconds = start.elapsed().as_secs_f64();
            let (committed, reserved) = peak_bytes();
            eprintln!("labelled_subsequence (D = {documents}, Q = {slots}, L = 5, {absent} absent) {pass}: {seconds:.3} s, peak committed {:.1} MB, reserved {:.1} MB, log P {:.4}, positions {:?}",
                committed as f64 / 1e6, reserved as f64 / 1e6, draw.log_probability[0], draw.positions[0]);
            assert!(draw.log_probability.iter().all(|p| p.is_finite()));
        }
    };
    for (slots, absent) in [(16, 0), (16, 20), (64, 20), (256, 0), (256, 20)] { run(1, slots, absent); }
    run(12, 256, 20);
}

/// The training event query's cost against the documents' absent sets at 1,024 states × 256
/// slots. `DRE_COST_SETS` lists each document's absent-set count (one document per entry);
/// a document's sets are shaped like source judgements after `disjoint_absence`: four subject
/// pairs per relation, three object pairs each. Prints, per run, the seconds of the forward
/// (value read back) and of the backward with the flows, the peak committed memory, and the
/// joint term's program rows per slot summed over documents and as documents × the largest.
#[test]
#[ignore = "CUDA cost check of event_nll_with_flows by absent sets; requires DRE_TEST_GPU=1 and DRE_COST_SETS"]
fn event_cost_by_absent_sets_gpu() {
    let device = gpu().autodiff();
    let counts: Vec<usize> = std::env::var("DRE_COST_SETS").expect("DRE_COST_SETS").split(',').map(|n| n.trim().parse().unwrap()).collect();
    let (documents, states, slots, width, relations) = (counts.len(), 1024, 256, 513, 100);
    let mut call = large_call(&device, documents, states, slots, width, relations);
    call.potentials = call.potentials.map(|p| p.require_grad());
    call.tables = call.tables.map(|t| t.require_grad());
    call.gates = call.gates.require_grad();
    call.stop_gates = call.stop_gates.require_grad();
    let (target, condition): (Vec<_>, Vec<_>) = counts.iter().map(|&count| {
        let (mut target, mut condition) = training_evidence(slots, 0);
        let absent: Vec<TupleSet> = (0..count).map(|k| TupleSet { relations: vec![10 + k / 4], subjects: vec![[60 + k % 4, 61 + k % 4]],
            objects: (0..3).map(|o| [80 + 2 * o, 81 + 2 * o]).collect() }).collect();
        target.absent = absent.clone();
        condition.absent = absent;
        (target, condition)
    }).unzip();
    let joint: Vec<ChainEvidence> = target.iter().zip(&condition).map(|(t, c)| conjunction(t, c)).collect();
    let programs = call.inputs(&joint, &condition).programs;
    let (mut total, mut padded, mut slots_with) = (0usize, 0usize, 0usize);
    for program in programs.iter().flatten() {
        let mut per_document = vec![0usize; documents];
        for &d in &program.gates { per_document[d] += 1; }
        total += program.gates.len();
        padded += documents * per_document.iter().copied().max().unwrap_or(0);
        slots_with += 1;
    }
    eprintln!("COST sets {counts:?}: program slots {slots_with}, rows per slot summed {:.1}, documents × largest {:.1}",
        total as f64 / slots_with.max(1) as f64, padded as f64 / slots_with.max(1) as f64);
    for pass in ["cold", "warm"] {
        reset_peak();
        let start = std::time::Instant::now();
        let (nll, leaves) = call.event_nll_with_flows(&target, &condition);
        let values = host(nll.clone().detach());
        let forward = start.elapsed().as_secs_f64();
        let gradients = nll.sum().backward();
        let flows = leaves.extract(&gradients);
        assert!(host(flows.positive.transition.clone().sum()).iter().all(|v| v.is_finite()));
        let seconds = start.elapsed().as_secs_f64();
        let (committed, reserved) = peak_bytes();
        eprintln!("COST sets {counts:?} {pass}: forward {forward:.2} s, forward and backward {seconds:.2} s, peak committed {:.2} GB, reserved {:.2} GB, nll[0] {:.4}",
            committed as f64 / 1e9, reserved as f64 / 1e9, values[0]);
        drop((gradients, flows));
        device.memory_cleanup();
    }
}

/// The gated product (and its transpose) against the dense gated matrix, and the gate and W
/// derivatives from Σ xᵀδ against autodiff through the dense matrix.
#[test]
fn gated_transfer_and_its_derivatives_match_the_dense_gate() {
    let plain = device();
    let x0 = float((0..16).map(|i| (i as f32 - 7.0) / 9.0).collect(), [2, 2, 4], &plain);
    let w0 = float((0..16).map(|i| (i as f32 + 1.0) / 17.0).collect(), [4, 4], &plain);
    let e0 = float(vec![0.8, 1.2, 0.7, 1.1, 1.3, 0.6, 1.4, 0.9], [2, 2, 2], &plain);
    let dense = |w: Tensor<2>, e: Tensor<3>| {
        let [d, groups, _] = e.dims(); let states = w.dims()[0]; let width = states / groups;
        (w.reshape([1, groups, width, groups, width]).expand([d, groups, width, groups, width])
            * e.reshape([d, groups, 1, groups, 1]).expand([d, groups, width, groups, width])).reshape([d, states, states])
    };
    let close = |a: Vec<f64>, b: Vec<f64>| {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.into_iter().zip(b) { assert!((a - b).abs() < 1e-5, "{a} vs {b}"); }
    };
    let matrix = dense(w0.clone(), e0.clone());
    close(host(crate::chain_gated::gated_product(x0.clone(), w0.clone(), e0.clone(), false)), host(x0.clone().matmul(matrix.clone())));
    close(host(crate::chain_gated::gated_product(x0.clone(), w0.clone(), e0.clone(), true)),
        host(x0.clone().matmul(matrix.clone().swap_dims(1, 2))));
    // Loss Σ y², y = x (W ⊙ E): δ = 2y.
    let w = w0.clone().autodiff().require_grad();
    let e = e0.clone().autodiff().require_grad();
    let y = x0.clone().autodiff().matmul(dense(w.clone(), e.clone()));
    let grads = (y.clone() * y.clone()).sum().backward();
    let products = x0.clone().swap_dims(1, 2).matmul(y.inner() * 2.0);
    let (gates, transition) = crate::chain_gated::gated_derivatives(products, w0, e0, true);
    close(host(gates), host(e.grad(&grads).unwrap()));
    close(host(transition.unwrap().sum_dim(0).reshape([4, 4])), host(w.grad(&grads).unwrap()));
}

// H054: the open canvas end against enumeration of the capped chain. The toy of 3 slots is the
// cap; a canvas of Q slots holds positions 0..edge (slot·5 + field) and leaves the rest of the
// cap unobserved: the reference is the capped toy with no soft evidence from the edge on.

/// (slots, edge) canvases inside the 3-slot cap: an edge inside slot 0, an edge at a slot boundary
/// (the next relation field off the canvas) and an edge inside slot 1's fact (after its s₀).
const CANVASES: [(usize, usize); 3] = [(1, 3), (1, 5), (2, 7)];

fn canvas_call(toy: &Toy, slots: usize, edge: usize, copies: usize) -> ChainCall {
    toy.truncated(slots).call_repeated(&device(), copies).with_ends(vec![CanvasEnd::Open { edge }; copies])
}

/// A canvas evidence of `slots` slots read on the cap: the slots past the canvas hidden.
fn on_cap(evidence: &ChainEvidence, cap: usize) -> ChainEvidence {
    let mut out = evidence.clone();
    out.fields.resize(cap, std::array::from_fn(|_| FieldEvidence::Hidden));
    out
}

/// The evidences of `evidences` that reveal nothing from `edge` on, cut to `slots` slots.
fn canvas_evidences(slots: usize, edge: usize) -> Vec<ChainEvidence> {
    evidences(3).into_iter().filter(|e| e.fields.iter().enumerate().all(|(slot, fields)| fields.iter().enumerate()
        .all(|(field, value)| slot * CHAIN_FIELDS + field < edge || *value == FieldEvidence::Hidden))
        && e.stopped_by.is_none_or(|s| s < slots) && e.continues_through.is_none_or(|s| s < slots))
        .map(|mut e| { e.fields.truncate(slots); e }).collect()
}

#[test]
fn canvas_sizes_follow_blocks_up_to_the_cap() {
    assert_eq!(CanvasEnd::canvas(1, BLOCK_POSITIONS, 256), (7, CanvasEnd::Open { edge: 32 }));
    assert_eq!(CanvasEnd::canvas(5, BLOCK_POSITIONS, 256), (32, CanvasEnd::Open { edge: 160 }));
    assert_eq!(CanvasEnd::canvas(39, BLOCK_POSITIONS, 256), (250, CanvasEnd::Open { edge: 1248 }));
    assert_eq!(CanvasEnd::canvas(40, BLOCK_POSITIONS, 256), (256, CanvasEnd::Cap));
    assert_eq!(CanvasEnd::cap_blocks(BLOCK_POSITIONS, 256), 40);
    assert!(CanvasEnd::Open { edge: 32 }.holds(6, 1) && !CanvasEnd::Open { edge: 32 }.holds(6, 2));
}

/// Unobserved suffix and an edge inside a fact: log P(canvas evidence) on the canvas is the capped
/// chain's, with and without soft evidence (the soft evidence past the edge is removed by the call).
#[test]
fn canvas_event_masses_are_the_capped_chains() {
    for soft in [false, true] {
        for seed in 0..3 {
            let toy = toy(300 + seed, soft);
            for (slots, edge) in CANVASES {
                let reference = toy.unobserved_from(edge);
                let call = canvas_call(&toy, slots, edge, 1);
                for evidence in canvas_evidences(slots, edge) {
                    let cap = on_cap(&evidence, 3);
                    let expected = reference.log_mass(&cap, &cap);
                    let got = host(call.log_evidence(std::slice::from_ref(&evidence)))[0];
                    assert!((got - expected).abs() < TOLERANCE, "soft {soft} seed {seed} canvas {slots}/{edge}: {got} vs {expected} for {evidence:?}");
                }
            }
        }
    }
}

/// Marginals on a canvas: every computed field's law is the capped chain's; the stop law is
/// P(count = c) below the slot count and P(count ≥ slot count) at it (the open outcome).
#[test]
fn canvas_marginals_and_open_mass_are_the_capped_chains() {
    for soft in [false, true] {
        let toy = toy(310, soft);
        for (slots, edge) in CANVASES {
            let reference = toy.unobserved_from(edge);
            let call = canvas_call(&toy, slots, edge, 1);
            let mut condition = ChainEvidence::hidden(slots);
            condition.fields[0][0] = values(&[1]);
            if edge > 6 { condition.fields[1][1] = values(&[1]); }
            let marginals = call.marginals(std::slice::from_ref(&condition));
            let law = law(&reference, &on_cap(&condition, 3));
            let mass = |event: &dyn Fn(&[Tuple]) -> bool| law.iter().filter(|(s, _)| event(s)).map(|(_, p)| p).sum::<f64>();
            let (relation, empty, stop) = (host(marginals.relation.clone()), host(marginals.empty.clone()), host(marginals.stop.clone()));
            let endpoints: Vec<Vec<f64>> = marginals.endpoints.iter().map(|t| host(t.clone())).collect();
            for slot in 0..slots {
                for r in 0..3 {
                    let p = mass(&|s| s.len() > slot && s[slot][0] == r);
                    assert!((relation[slot * 3 + r] - p).abs() < 1e-4, "soft {soft} {slots}/{edge} relation {slot} {r}: {} vs {p}", relation[slot * 3 + r]);
                }
                for field in 1..CHAIN_FIELDS {
                    for v in 0..2 {
                        let p = mass(&|s| s.len() > slot && s[slot][field] == v);
                        let got = endpoints[field - 1][slot * 2 + v];
                        assert!((got - p).abs() < 1e-4, "soft {soft} {slots}/{edge} field {field} slot {slot}: {got} vs {p}");
                    }
                }
                let p = mass(&|s| s.len() <= slot);
                assert!((empty[slot] - p).abs() < 1e-4, "soft {soft} {slots}/{edge} empty {slot}: {} vs {p}", empty[slot]);
            }
            for c in 0..=slots {
                let p = if c < slots { mass(&|s| s.len() == c) } else { mass(&|s| s.len() >= slots) };
                assert!((stop[c] - p).abs() < 1e-4, "soft {soft} {slots}/{edge} stop law {c}: {} vs {p}", stop[c]);
            }
        }
    }
}

/// At the cap the stop is forced and nothing is open: the same toy as a capped call keeps
/// P(count = 3) as a stop, and a canvas of 3 blocks of 5 positions over 3 slots is the cap.
#[test]
fn the_stop_is_forced_only_at_the_cap() {
    assert_eq!(CanvasEnd::canvas(3, 5, 3), (3, CanvasEnd::Cap));
    let toy = toy(320, true);
    let stop = host(toy.call(&device()).marginals(&[ChainEvidence::hidden(3)]).stop);
    let law = law(&toy, &ChainEvidence::hidden(3));
    let p: f64 = law.iter().filter(|(s, _)| s.len() == 3).map(|(_, p)| p).sum();
    assert!((stop[3] - p).abs() < 1e-4, "P(count = cap) {} vs {p}", stop[3]);
}

/// Reach on a canvas (2 states, the 3-slot cap enumerated by state paths): the expected count of
/// every edge inside the computed slots and of every stop decision before the last boundary is the
/// capped chain's; the open boundary carries no stop or continue flow.
#[test]
fn canvas_reach_is_the_capped_traversals_expected_edge_counts() {
    for seed in 0..2 {
        let toy = Toy::random(330 + seed, 3, 2, 2, 3, 2, false);
        let states = toy.states;
        let (stop0, cont0) = toy.stop_first();
        let law = toy.initial_law();
        for (slots, edge) in CANVASES {
            let (mut initial, mut transition, mut stop, mut cont) = (vec![0.0; states], vec![0.0; states * states], vec![0.0; states], vec![0.0; states]);
            for count in 1..=toy.slots {
                let length = CHAIN_FIELDS * count;
                for code in 0..states.pow(length as u32) {
                    let path: Vec<usize> = (0..length).map(|i| code / states.pow(i as u32) % states).collect();
                    let mut p = cont0 * law[path[0]];
                    for i in 1..length { p *= toy.transfer(i / CHAIN_FIELDS, path[i - 1], path[i]); }
                    for boundary in 1..count { p *= toy.stop_at(boundary, path[CHAIN_FIELDS * boundary - 1]).1; }
                    p *= toy.stop_at(count, path[length - 1]).0;
                    initial[path[0]] += p;
                    for i in 1..length.min(CHAIN_FIELDS * slots) { transition[path[i - 1] * states + path[i]] += p; }
                    for boundary in 1..count.min(slots) { cont[path[CHAIN_FIELDS * boundary - 1]] += p; }
                    if count < slots { stop[path[length - 1]] += p; }
                }
            }
            let reach = canvas_call(&toy, slots, edge, 1).reach(&[ChainEvidence::hidden(slots)], &[1.0]);
            let check = |got: Vec<f64>, expected: &[f64], what: &str| for (g, e) in got.iter().zip(expected) {
                assert!((g - e).abs() < 1e-5, "seed {seed} canvas {slots}/{edge} {what}: {g} vs {e}");
            };
            check(host(reach.initial), &initial, "initial");
            check(host2(reach.transition), &transition, "transition");
            check(host(reach.stop), &stop, "stop");
            check(host(reach.cont), &cont, "continue");
            check(host(reach.stop_initial), &[stop0, cont0], "slot-0 stop");
        }
    }
}

/// Joint draws on a canvas follow the capped law cut to the canvas: a drawn count equal to the slot
/// count is the open outcome (no EMPTY drawn), and the last slot's fields past the edge follow
/// their capped marginals.
#[test]
fn canvas_draws_follow_the_capped_law() {
    let toy = toy(340, true);
    let (slots, edge) = (2, 7);
    let draws = 3000;
    let call = canvas_call(&toy, slots, edge, draws);
    let mut condition = ChainEvidence::hidden(slots);
    condition.fields[0][0] = values(&[1]);
    condition.fields[1][1] = values(&[1]);
    let sample = call.sample(&call.condition_pass(&vec![condition.clone(); draws]), &ChainUniforms::from_seed(5, call.documents()));
    let law = law(&toy.unobserved_from(edge), &on_cap(&condition, 3));
    let check = |event: &dyn Fn(&[Tuple]) -> bool, drawn: &dyn Fn(&DocumentSample) -> bool| {
        let p: f64 = law.iter().filter(|(s, _)| event(s)).map(|(_, p)| p).sum();
        let q = sample.documents.iter().filter(|d| drawn(d)).count() as f64 / draws as f64;
        assert!((p - q).abs() < 4.0 * (p * (1.0 - p) / draws as f64).max(0.0).sqrt() + 0.005, "{p} vs {q}");
    };
    for c in 0..slots { check(&|s: &[Tuple]| s.len() == c, &|d: &DocumentSample| d.count == c); }
    check(&|s: &[Tuple]| s.len() >= slots, &|d: &DocumentSample| d.count == slots && d.facts.len() == slots);
    for slot in 0..slots { for r in 1..3 {
        check(&|s: &[Tuple]| s.len() > slot && s[slot][0] == r, &|d: &DocumentSample| d.count > slot && d.facts[slot][0] == r);
    } }
    for field in 1..CHAIN_FIELDS {
        check(&|s: &[Tuple]| s.len() > 1 && s[1][field] == 1, &|d: &DocumentSample| d.count > 1 && d.facts[1][field] == 1);
    }
}

/// Scores on a canvas: c_i of a hidden positive field is the capped P(x_i = v), existence included,
/// on and past the edge; an EMPTY below the slot count scores the capped stop hazard; a proposal
/// whose count is the slot count (the open outcome) has no EMPTY to score.
#[test]
fn canvas_scores_are_the_capped_chains() {
    for soft in [false, true] {
        let toy = toy(350, soft);
        let (slots, edge) = (2, 7);
        let call = canvas_call(&toy, slots, edge, 1);
        let canvas = toy.truncated(slots);
        let mut condition = ChainEvidence::hidden(slots);
        condition.fields[0][0] = values(&[1]);
        let law = law(&toy.unobserved_from(edge), &on_cap(&condition, 3));
        let mass = |event: &dyn Fn(&[Tuple]) -> bool| law.iter().filter(|(s, _)| event(s)).map(|(_, p)| p).sum::<f64>();
        let pass = call.condition_pass(std::slice::from_ref(&condition));
        for proposal in [DocumentSample { count: 1, facts: vec![[1, 0, 1, 1, 0]] }, DocumentSample { count: 2, facts: vec![[1, 0, 1, 1, 0], [2, 1, 0, 0, 1]] }] {
            let count = proposal.count;
            let scores = call.scores(&pass, &ChainSample { documents: vec![proposal.clone()] }, &held_rows(&device(), &canvas, &[]));
            for slot in 0..slots {
                for field in 0..CHAIN_FIELDS {
                    let got = scores.confidence[0][slot][field];
                    if condition.fields[slot][field] != FieldEvidence::Hidden { assert!(got.is_none()); continue; }
                    let p = if slot < count {
                        let v = proposal.facts[slot][field];
                        mass(&|s| s.len() > slot && s[slot][field] == v)
                    } else { mass(&|s| s.len() == count) / mass(&|s| s.len() >= count) };
                    assert!((got.unwrap() - p.ln()).abs() < 2e-4, "soft {soft} count {count} c {slot} {field}: {} vs {}", got.unwrap(), p.ln());
                }
            }
        }
    }
}

// H054 training: the attached loss −log P(target | condition) on the canvas that holds the drawn
// placement and the next relation field (`CanvasEnd::holding`), here in blocks of 4 positions on
// the 3-slot cap, against enumeration of the capped chain.
const LOSS_BLOCK: usize = 4;

/// The labelled fact [1, 0, 1, 1, 0] as a tuple set, and its five field values.
fn labelled_fact() -> TupleSet { TupleSet { relations: vec![1], subjects: vec![[0, 1]], objects: vec![[1, 0]] } }
const FACT: [usize; CHAIN_FIELDS] = [1, 0, 1, 1, 0];

fn cut(evidence: &ChainEvidence, slots: usize) -> ChainEvidence { let mut out = evidence.clone(); out.fields.truncate(slots); out }

/// The canvas holding slot `next` for a 3-slot cap; (canvas loss, enumerated loss of the capped
/// chain with no soft evidence past the edge, loss of the capped call).
fn canvas_loss(toy: &Toy, next: usize, target: &ChainEvidence, condition: &ChainEvidence) -> (f64, f64, f64) {
    let (slots, end) = CanvasEnd::holding(next, LOSS_BLOCK, toy.slots);
    let CanvasEnd::Open { edge } = end else { panic!("the canvas is shorter than the cap") };
    let got = host(canvas_call(toy, slots, edge, 1).event_nll(&[cut(target, slots)], &[cut(condition, slots)]))[0];
    let reference = toy.unobserved_from(edge);
    let joint = conjunction(target, condition);
    let expected = reference.log_mass(condition, condition) - reference.log_mass(&joint, condition);
    let cap = host(toy.call(&device()).event_nll(std::slice::from_ref(target), std::slice::from_ref(condition)))[0];
    (got, expected, cap)
}

#[test]
fn training_canvas_holds_the_placement_and_the_next_relation() {
    assert_eq!(CanvasEnd::holding(0, LOSS_BLOCK, 3), (1, CanvasEnd::Open { edge: 4 }));
    assert_eq!(CanvasEnd::holding(1, LOSS_BLOCK, 3), (2, CanvasEnd::Open { edge: 8 }));
    assert_eq!(CanvasEnd::holding(2, LOSS_BLOCK, 3), (3, CanvasEnd::Open { edge: 12 }));
    assert_eq!(CanvasEnd::holding(3, LOSS_BLOCK, 3), (3, CanvasEnd::Cap));
    // 256 slots of 32-position blocks: no fact (END at R₀) one block, six facts one block, the
    // seventh fact's END at position 35 two blocks, a full exhaustive list the cap.
    assert_eq!(CanvasEnd::holding(0, BLOCK_POSITIONS, 256), (7, CanvasEnd::Open { edge: 32 }));
    assert_eq!(CanvasEnd::holding(6, BLOCK_POSITIONS, 256), (7, CanvasEnd::Open { edge: 32 }));
    assert_eq!(CanvasEnd::holding(7, BLOCK_POSITIONS, 256), (13, CanvasEnd::Open { edge: 64 }));
    assert_eq!(CanvasEnd::holding(256, BLOCK_POSITIONS, 256), (256, CanvasEnd::Cap));
}

/// Exhaustive documents: L facts at slots 0..L−1 and END at R_L, some fields revealed. The canvas
/// loss is the enumerated capped loss; without soft evidence it is the capped call's loss itself.
#[test]
fn training_canvas_loss_of_an_exhaustive_document_matches_enumeration() {
    for soft in [false, true] {
        for seed in 0..3 {
            let toy = toy(360 + seed, soft);
            // L = 0: END at slot 0 hidden; L = 1: the fact with its relation revealed, END hidden.
            let mut empty = ChainEvidence::hidden(3);
            empty.stopped_by = Some(0);
            let mut one = ChainEvidence::hidden(3);
            for field in 0..CHAIN_FIELDS { one.fields[0][field] = values(&[FACT[field]]); }
            one.continues_through = Some(0);
            one.stopped_by = Some(1);
            let mut one_condition = ChainEvidence::hidden(3);
            one_condition.fields[0][0] = values(&[FACT[0]]);
            one_condition.continues_through = Some(0);
            for (next, target, condition) in [(0, &empty, ChainEvidence::hidden(3)), (1, &one, one_condition)] {
                let (got, expected, cap) = canvas_loss(&toy, next, target, &condition);
                assert!((got - expected).abs() < TOLERANCE, "soft {soft} seed {seed} L {next}: {got} vs {expected}");
                if !soft { assert!((got - cap).abs() < TOLERANCE, "seed {seed} L {next}: canvas {got} vs cap {cap}"); }
            }
        }
    }
}

/// Partial documents: the labelled fact drawn at slot 0 or at slot 1 (a gap slot before it that
/// avoids it), the variable c hidden (in the target only) or revealed (in both). The open edge is
/// not an END: the list may continue past the canvas.
#[test]
fn training_canvas_loss_of_a_partial_document_with_a_gap_matches_enumeration() {
    for soft in [false, true] {
        for seed in 0..3 {
            let toy = toy(370 + seed, soft);
            for position in [0, 1] {
                let gap = GapConstraint { facts: vec![labelled_fact()], positions: vec![position] };
                let mut condition = ChainEvidence::hidden(3);
                condition.fields[position][0] = values(&[FACT[0]]);
                condition.fields[position][3] = values(&[FACT[3]]);
                condition.continues_through = Some(position);
                let mut target = condition.clone();
                for field in 0..CHAIN_FIELDS { target.fields[position][field] = values(&[FACT[field]]); }
                target.gap_constraint = Some(gap.clone());
                let mut revealed = condition.clone();
                revealed.gap_constraint = Some(gap);
                for condition in [condition, revealed] {
                    let (got, expected, cap) = canvas_loss(&toy, position + 1, &target, &condition);
                    assert!((got - expected).abs() < TOLERANCE, "soft {soft} seed {seed} fact at {position}: {got} vs {expected}");
                    if !soft { assert!((got - cap).abs() < TOLERANCE, "seed {seed} fact at {position}: canvas {got} vs cap {cap}"); }
                }
            }
        }
    }
}

/// A partial document with a known negative: absence covers every slot, also those past the
/// canvas, so the canvas would score a coarser observation (absence on the canvas only). Training
/// keeps such a document at its cap, where the loss is the enumerated one.
#[test]
fn training_keeps_the_cap_for_a_known_negative_beyond_the_canvas() {
    let all = vec![[0, 0], [0, 1], [1, 0], [1, 1]];
    let negative = TupleSet { relations: vec![2], subjects: all.clone(), objects: all };
    for seed in 0..3 {
        let toy = toy(380 + seed, false);
        let mut condition = ChainEvidence::hidden(3);
        condition.fields[0][0] = values(&[FACT[0]]);
        condition.continues_through = Some(0);
        let mut target = condition.clone();
        for field in 0..CHAIN_FIELDS { target.fields[0][field] = values(&[FACT[field]]); }
        target.gap_constraint = Some(GapConstraint { facts: vec![labelled_fact()], positions: vec![0] });
        target.absent = vec![negative.clone()];
        let (canvas, _, cap) = canvas_loss(&toy, 1, &target, &condition);
        let expected = toy.log_mass(&condition, &condition) - toy.log_mass(&conjunction(&target, &condition), &condition);
        assert!((cap - expected).abs() < TOLERANCE, "seed {seed}: cap {cap} vs {expected}");
        assert!((canvas - expected).abs() > 1e-3, "seed {seed}: the canvas {canvas} should miss the absence past its edge ({expected})");
    }
}

/// The CUDA twin of `canvas_event_masses_are_the_capped_chains` and of the exhaustive training
/// loss on a canvas: the device kernels give the enumerated capped values with an open end.
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn canvas_event_masses_and_training_loss_match_enumeration_gpu() {
    let device = gpu();
    let toy = toy(390, true);
    for (slots, edge) in CANVASES {
        let reference = toy.unobserved_from(edge);
        let call = toy.truncated(slots).call_repeated(&device, 1).with_ends(vec![CanvasEnd::Open { edge }]);
        for evidence in canvas_evidences(slots, edge) {
            let cap = on_cap(&evidence, 3);
            let expected = reference.log_mass(&cap, &cap);
            let got = host(call.log_evidence(std::slice::from_ref(&evidence)))[0];
            assert!((got - expected).abs() < 1e-3, "canvas {slots}/{edge}: {got} vs {expected} for {evidence:?}");
        }
    }
    let mut target = ChainEvidence::hidden(3);
    for field in 0..CHAIN_FIELDS { target.fields[0][field] = values(&[FACT[field]]); }
    target.continues_through = Some(0);
    target.stopped_by = Some(1);
    let mut condition = ChainEvidence::hidden(3);
    condition.fields[0][0] = values(&[FACT[0]]);
    condition.continues_through = Some(0);
    let (slots, end) = CanvasEnd::holding(1, LOSS_BLOCK, 3);
    let CanvasEnd::Open { edge } = end else { panic!("the canvas is shorter than the cap") };
    let got = host(toy.truncated(slots).call_repeated(&device, 1).with_ends(vec![end])
        .event_nll(&[cut(&target, slots)], &[cut(&condition, slots)]))[0];
    let reference = toy.unobserved_from(edge);
    let expected = reference.log_mass(&condition, &condition) - reference.log_mass(&conjunction(&target, &condition), &condition);
    assert!((got - expected).abs() < 1e-3, "exhaustive training loss on the canvas: {got} vs {expected}");
}

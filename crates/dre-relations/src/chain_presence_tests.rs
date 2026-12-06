//! H107 candidate 1 (an extra adaptation: per-slot presence, not fact identity, is exempt from
//! S2 §5 tempering) against independent f64 enumeration (`chain_oracle::Toy`), checks C1-a to
//! C1-e of the entry's build admission. Each check runs on the CPU and, with DRE_TEST_GPU=1,
//! on the GPU.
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

/// Four relations (EMPTY and three positive ones), so γ visibly reshapes which fact.
fn toy(seed: u64, soft: bool, temperature: f64) -> Toy { Toy::random(seed, 2, 4, 2, 4, 2, soft).at_temperature(temperature) }

/// P₁(E|s): the temperature-1 split from the untempered relation potential γ·(log ψ/γ).
fn unit_empty(toy: &Toy, slot: usize, state: usize) -> f64 {
    let unit = |v: usize| (toy.potential[0][slot][v] * toy.temperature + toy.table[0][v][state]).exp();
    unit(0) / (0..toy.relations()).map(unit).sum::<f64>()
}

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

/// C1-a: the base joint and every per-state relation leaf sum to one at γ ∈ {0.1, 0.5}; the device
/// matches enumeration with hidden and revealed evidence.
fn split_presence_is_normalised(device: &Device) {
    for temperature in [0.1, 0.5] { for soft in [false, true] {
        let toy = toy(1071, soft, temperature);
        let what = format!("gamma {temperature} soft {soft}");
        near(toy.sequences().iter().map(|s| toy.tree_probability(s)).sum(), 1.0, 1e-12, &format!("{what}: enumerated joint"));
        for slot in 0..toy.slots { for state in 0..toy.states {
            near((0..toy.relations()).map(|v| toy.leaf(slot, 0, state, v)).sum(), 1.0, 1e-12, &format!("{what}: oracle leaf {slot} {state}"));
        }}
        let call = toy.call(device);
        let hidden = ChainEvidence::hidden(2);
        if !soft {
            // Device leaves: the positive branch's mass log(1 − P₁(E|s)) and the EMPTY leaf sum to one per state.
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
    }}
}

/// Run `f` with the relation leaf as it was before the split (`TEMPERED_PRESENCE`).
fn tempered<T>(reference: bool, f: impl FnOnce() -> T) -> T {
    TEMPERED_PRESENCE.with(|flag| flag.set(reference));
    let result = f();
    TEMPERED_PRESENCE.with(|flag| flag.set(false));
    result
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

/// C1-b: at γ = 1 leaves, marginals, draws under fixed uniforms, likelihoods and derivatives
/// equal those of the relation leaf before the split, at 1e-6.
fn split_presence_equals_tempered_presence_at_temperature_one(device: &Device) {
    let toy = toy(1072, true, 1.0);
    let (targets, conditions) = cases();
    let call = toy.call_repeated(device, targets.len());
    let run = |reference: bool| tempered(reference, || {
        let inputs = call.inputs(&targets, &conditions);
        let mut tensors: Vec<(String, Vec<f64>)> = (0..CHAIN_FIELDS).map(|f| (format!("leaf {f}"), host(inputs.leaves[f].clone()))).collect();
        tensors.push(("empty leaf".into(), host(inputs.empty.clone())));
        let marginal = call.marginals(&conditions);
        tensors.push(("relation marginal".into(), host(marginal.relation)));
        for (f, t) in marginal.endpoints.into_iter().enumerate() { tensors.push((format!("endpoint marginal {f}"), host(t))); }
        tensors.push(("log evidence".into(), host(call.log_evidence(&conditions))));
        tensors.push(("event nll".into(), host(call.event_nll(&targets, &conditions))));
        let autodiff = toy.call_repeated(&device.clone().autodiff(), targets.len());
        tensors.extend(gradients(&autodiff, &targets, &conditions));
        let pass = call.condition_pass(&conditions);
        let draws = (0..16).map(|seed| call.sample(&pass, &ChainUniforms::from_seed(seed, call.documents())).documents
            .into_iter().map(|d| d.facts).collect::<Vec<_>>()).collect::<Vec<_>>();
        (tensors, draws)
    });
    let (split, split_draws) = run(false);
    let (reference, reference_draws) = run(true);
    for ((name, a), (_, b)) in split.iter().zip(&reference) {
        assert_eq!(a.len(), b.len(), "{name}");
        for (index, (a, b)) in a.iter().zip(b).enumerate() { near(*a, *b, 1e-6 * b.abs().max(1.0), &format!("{name}[{index}]")); }
    }
    assert_eq!(split_draws, reference_draws, "draws under the same uniforms");
}

/// C1-c: at γ = 0.1 the EMPTY leaf is P₁(E|s) per state; all hidden without soft evidence, each
/// slot's P(EMPTY) is the temperature-1 marginal; with revealed fields both match enumeration.
/// The leaf before the split gives a different EMPTY marginal there (the check can fail).
fn split_presence_is_the_temperature_one_split(device: &Device) {
    for soft in [false, true] {
        let toy = toy(1073, soft, 0.1);
        let call = toy.call(device);
        let hidden = ChainEvidence::hidden(2);
        let empty = host(call.inputs(&[hidden.clone()], &[hidden.clone()]).empty);
        if !soft {
            for slot in 0..toy.slots { for state in 0..toy.states {
                near(empty[slot * toy.states + state].exp(), unit_empty(&toy, slot, state), 1e-6, &format!("P(E|s) slot {slot} state {state}"));
            }}
            let split = host(call.marginals(&[hidden.clone()]).empty);
            let unit = host(call.untempered().marginals(&[hidden.clone()]).empty);
            let reference = tempered(true, || host(call.marginals(&[hidden.clone()]).empty));
            // The same toy at temperature 1 (every potential read as log ψ), enumerated.
            let mut unit_toy = toy.clone().at_temperature(1.0);
            unit_toy.potential = toy.potential.clone().map(|rows| rows.into_iter().map(|row| row.into_iter().map(|v| v * toy.temperature).collect()).collect());
            let unit_law = law(&unit_toy, &hidden, &hidden);
            for slot in 0..toy.slots {
                let expected = unit_law.iter().filter(|(s, _)| s[slot][0] == 0).map(|(_, p)| p).sum::<f64>();
                near(split[slot], expected, 3e-5, &format!("all hidden: EMPTY {slot} against the enumerated temperature-1 law"));
                near(split[slot], unit[slot], 1e-6, &format!("all hidden: EMPTY {slot} against the call at temperature 1"));
                assert!((reference[slot] - split[slot]).abs() > 1e-3, "slot {slot}: tempered presence {} is not distinguished from {}", reference[slot], split[slot]);
            }
        }
        marginals_match(&call, &toy, &revealed(), &format!("revealed, soft {soft}"));
        marginals_match(&call, &toy, &hidden, &format!("hidden, soft {soft}"));
    }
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

/// C1-d: event-NLL derivatives at γ = 0.3 (plain chain and slot programs: checked negatives and
/// supplied mentions) equal central differences of the independent enumeration.
fn split_presence_gradients_match_enumeration(device: &Device) {
    let (targets, conditions) = cases();
    for soft in [false, true] {
        gradients_match_enumeration(device, &toy(1074, soft, 0.3), &targets, &conditions, &format!("gamma 0.3 soft {soft}"));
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

/// C1-e: a real slot whose only legal relation is EMPTY beside a mixed-support slot, and a
/// padded slot. Its base EMPTY mass is one and its positive mass zero, with no NaN anywhere; at
/// γ = 1 it equals the leaf before the split; at γ = 0.3 conditional probabilities, relation
/// posteriors and the potential, table and soft-evidence derivatives each equal enumeration.
fn split_presence_on_empty_only_support(device: &Device) {
    for soft in [false, true] {
        let base = toy(1075, soft, 1.0);
        let mut only = base.clone();
        for value in 1..only.relations() { only.potential[0][1][value] = f64::NEG_INFINITY; }
        // γ = 1: the split equals the leaf before it.
        let hidden = ChainEvidence::hidden(2);
        let call = only.call(device);
        let at_one = |reference: bool| tempered(reference, || {
            let inputs = call.inputs(&[hidden.clone()], &[hidden.clone()]);
            let marginal = call.marginals(&[hidden.clone()]);
            [host(inputs.leaves[RELATION].clone()), host(inputs.empty.clone()), host(marginal.relation), host(call.log_evidence(&[hidden.clone()]))]
        });
        for (a, b) in at_one(false).iter().zip(&at_one(true)) {
            for (x, y) in a.iter().zip(b) { near(*x, *y, 1e-6 * y.abs().max(1.0), "EMPTY-only support at gamma 1"); }
        }
        let only = only.at_temperature(0.3);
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
fn split_presence_is_normalised_cpu() { split_presence_is_normalised(&Device::ndarray()); }
#[test]
fn split_presence_equals_tempered_presence_at_temperature_one_cpu() { split_presence_equals_tempered_presence_at_temperature_one(&Device::ndarray()); }
#[test]
fn split_presence_is_the_temperature_one_split_cpu() { split_presence_is_the_temperature_one_split(&Device::ndarray()); }
#[test]
fn split_presence_gradients_match_enumeration_cpu() { split_presence_gradients_match_enumeration(&Device::ndarray()); }
#[test]
fn split_presence_on_empty_only_support_cpu() { split_presence_on_empty_only_support(&Device::ndarray()); }

fn gpu() -> Device { assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1")); dre_core::gpu_device() }
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn split_presence_is_normalised_gpu() { split_presence_is_normalised(&gpu()); }
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn split_presence_equals_tempered_presence_at_temperature_one_gpu() { split_presence_equals_tempered_presence_at_temperature_one(&gpu()); }
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn split_presence_is_the_temperature_one_split_gpu() { split_presence_is_the_temperature_one_split(&gpu()); }
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn split_presence_gradients_match_enumeration_gpu() { split_presence_gradients_match_enumeration(&gpu()); }
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn split_presence_on_empty_only_support_gpu() { split_presence_on_empty_only_support(&gpu()); }

#[test]
fn unit_temperature_single_total_matches_split_with_empty_only_support_cpu() {
    let device=Device::ndarray();
    let mut toy=toy(1072,true,1.0);
    toy.potential[RELATION][1][1..].fill(f64::NEG_INFINITY);
    let call=toy.call(&device);
    let condition=vec![ChainEvidence::hidden(2)];
    let bank=call.bank(&condition,RELATION);
    let scores=&bank.potential;
    let table=&bank.table;
    let unit=crate::chain_log_product::log_product(scores.clone(),table.clone());
    let positive=crate::chain_log_product::log_product(call.without_empty(scores.clone()),table.clone());
    let shift=crate::chain_kernels::finite_shift(positive);
    let split=shift.clone()-shift+unit.clone();
    assert_eq!(host(bank.normaliser),host(split));
    assert_eq!(host(bank.empty_normaliser.unwrap()),host(unit));
    let marginal=call.marginals(&condition);
    near(host(marginal.empty)[1],1.0,1e-6,"EMPTY-only slot");
}

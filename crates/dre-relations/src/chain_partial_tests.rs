//! Plan §B3 T2 (tuple-set constraints, supplied mentions), T3 (partial labels and
//! absence events) and T5 (Fisher identity) on the toy against enumeration.
use burn::prelude::*;

use crate::chain_circuit::*;
use crate::chain_oracle::Toy;

#[allow(deprecated)]
fn device() -> Device { Device::ndarray() }

fn host(tensor: Tensor<1>) -> Vec<f64> {
    tensor.into_data().convert::<f32>().try_into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()
}

fn toy(seed: u64, soft: bool) -> Toy { Toy::random(seed, 3, 4, 2, 3, 2, soft) }

fn set(relations: &[usize], subjects: &[[usize; 2]], objects: &[[usize; 2]]) -> TupleSet {
    TupleSet { relations: relations.to_vec(), subjects: subjects.to_vec(), objects: objects.to_vec() }
}

#[test]
fn t2_absence_gap_and_supplied_mentions_match_enumeration() { t2(&device()) }

fn t2(device: &Device) {
    for soft in [false, true] {
        let toy = toy(50, soft);
        let call = toy.call(device);
        let mut cases = Vec::new();
        let mut absent = ChainEvidence::hidden(3);
        absent.absent = vec![set(&[1], &[[0, 1], [1, 1]], &[[0, 0]]), set(&[2], &[[1, 0]], &[[1, 1], [0, 1]])];
        cases.push(absent.clone());
        absent.fields[1][0] = FieldEvidence::Values(vec![1]);
        cases.push(absent);
        // Relations with equal exclusions and subject pairs with equal objects share rows.
        let mut grouped = ChainEvidence::hidden(3);
        grouped.absent = vec![set(&[1, 2], &[[0, 1], [1, 1]], &[[0, 0], [1, 0]]), set(&[0], &[[0, 1]], &[[1, 1]])];
        cases.push(grouped.clone());
        grouped.fields[2][1] = FieldEvidence::Values(vec![1]);
        cases.push(grouped);
        let mut gap = ChainEvidence::hidden(3);
        gap.gap_constraint = Some(GapConstraint { facts: vec![set(&[1, 2], &[[0, 1]], &[[1, 0]]), set(&[2], &[[1, 1]], &[[0, 0]])],
            positions: vec![1, 2] });
        gap.fields[1] = [FieldEvidence::Values(vec![1, 2]), FieldEvidence::Values(vec![0]), FieldEvidence::Values(vec![1]),
            FieldEvidence::Values(vec![1]), FieldEvidence::Values(vec![0])];
        cases.push(gap);
        let mut supplied = ChainEvidence::hidden(3);
        supplied.supplied_mentions = Some(vec![[0, 0], [0, 1], [1, 1]]);
        cases.push(supplied.clone());
        supplied.fields[0][1] = FieldEvidence::Values(vec![0]);
        supplied.absent = vec![set(&[1], &[[0, 1]], &[[1, 1]])];
        cases.push(supplied);
        for evidence in cases {
            let expected = toy.log_mass(&evidence, &evidence);
            let got = host(call.log_evidence(std::slice::from_ref(&evidence)))[0];
            assert!((got - expected).abs() < 2e-4, "soft {soft}: {got} vs {expected} for {evidence:?}");
        }
    }
}

#[test]
fn t3_partial_labels_likelihood_and_alignment_posterior_match_enumeration() { t3_partial(&device()) }

fn t3_partial(device: &Device) {
    let toy = toy(60, true);
    // A gap slot equal to the next labelled fact is matched once (leftmost).
    let first = set(&[1], &[[0, 1]], &[[1, 0], [1, 1]]);
    let second = set(&[1, 2], &[[0, 1], [1, 1]], &[[1, 0]]);
    let negative = set(&[2], &[[0, 0]], &[[0, 0], [1, 0]]);
    for (facts, absent) in [(vec![first.clone()], vec![]), (vec![first.clone()], vec![negative.clone()]),
        (vec![first.clone(), second.clone()], vec![]), (vec![first.clone(), first.clone()], vec![negative.clone()])] {
        let event = toy.subsequence_event(&facts, &absent);
        let total: f64 = event.iter().map(|(_, _, p)| p).sum();
        let draws = 300;
        let call = toy.call_repeated(device, draws);
        let uniforms = ChainUniforms::from_seed(7, call.documents());
        let draw = call.labelled_subsequence(&vec![facts.clone(); draws], &vec![absent.clone(); draws], &uniforms).unwrap();
        for d in 0..draws { assert!((draw.log_probability[d] - total.ln()).abs() < 2e-4, "{} vs {}", draw.log_probability[d], total.ln()); }
        // Alignment posterior: P(positions | E) against draw frequencies.
        let mut exact = std::collections::BTreeMap::new();
        for (_, positions, p) in &event { *exact.entry(positions.clone()).or_insert(0.0) += p / total; }
        let mut seen = std::collections::BTreeMap::new();
        for positions in &draw.positions { *seen.entry(positions.clone()).or_insert(0.0) += 1.0 / draws as f64; }
        for (positions, p) in &exact {
            let q = seen.get(positions).copied().unwrap_or(0.0);
            assert!((p - q).abs() < 4.0 * (p * (1.0 - p) / draws as f64).max(0.0).sqrt() + 0.01, "{positions:?}: {p} vs {q}");
        }
        assert!(seen.keys().all(|k| exact.contains_key(k)));
        // Each drawn alternative lies in its labelled set.
        for (alternatives, _) in draw.alternatives.iter().zip(&draw.positions) {
            for (tuple, fact) in alternatives.iter().zip(&facts) { assert!(Toy::holds(fact, tuple)); }
        }
    }
}

#[test]
fn t5_fisher_identity_over_alignments() {
    let toy = toy(70, false);
    let facts = vec![set(&[1], &[[0, 1]], &[[1, 0]])];
    let absent = vec![set(&[2], &[[1, 1]], &[[0, 0]])];
    let event = toy.subsequence_event(&facts, &absent);
    let total: f64 = event.iter().map(|(_, _, p)| p).sum();
    // ∇ log P(E) in one relation potential by finite differences of the enumeration.
    let (slot, value) = (1, 1);
    let log_event = |toy: &Toy| toy.subsequence_event(&facts, &absent).iter().map(|(_, _, p)| p).sum::<f64>().ln();
    let step = 1e-5;
    let moved = |delta: f64| { let mut t = toy.clone(); t.potential[0][slot][value] += delta; log_event(&t) };
    let exact = (moved(step) - moved(-step)) / (2.0 * step);
    // E_{a ~ P(a|E)} ∇ log P(E_a), each E_a as fields + gap constraint + absence, by autodiff.
    let mut alignments = std::collections::BTreeMap::new();
    for (_, positions, p) in &event { *alignments.entry(positions.clone()).or_insert(0.0) += p / total; }
    let device = device().autodiff();
    let mut expected = 0.0;
    for (positions, weight) in alignments {
        let mut call = toy.call(&device);
        call.potentials[0] = call.potentials[0].clone().require_grad();
        let mut evidence = ChainEvidence::hidden(3);
        let p = positions[0];
        evidence.fields[p] = [FieldEvidence::Values(vec![1]), FieldEvidence::Values(vec![0]), FieldEvidence::Values(vec![1]),
            FieldEvidence::Values(vec![1]), FieldEvidence::Values(vec![0])];
        evidence.gap_constraint = Some(GapConstraint { facts: facts.clone(), positions });
        evidence.absent = absent.clone();
        let log_p = call.log_evidence(std::slice::from_ref(&evidence));
        let grads = log_p.sum().backward();
        let gradient = call.potentials[0].grad(&grads).unwrap();
        let g = gradient.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        expected += weight * g[slot * 3 + value] as f64;
    }
    assert!((expected - exact).abs() < 2e-3, "{expected} vs {exact}");
}

#[test]
fn t3_exhaustive_documents_draw_alternatives_from_the_exact_posterior() { t3_exhaustive(&device()) }

fn t3_exhaustive(device: &Device) {
    let toy = toy(130, true);
    let facts = vec![set(&[1, 2], &[[0, 1], [1, 1]], &[[1, 0]]), set(&[2], &[[0, 0]], &[[0, 1], [1, 1]])];
    let hidden = ChainEvidence::hidden(3);
    let event: Vec<(Vec<crate::chain_oracle::Tuple>, f64)> = toy.sequences().into_iter()
        .filter(|s| s.len() == facts.len() && s.iter().zip(&facts).all(|(t, f)| Toy::holds(f, t)))
        .map(|s| { let p = toy.probability(&s) * toy.soft_weight(&s, &hidden); (s, p) }).collect();
    let total: f64 = event.iter().map(|(_, p)| p).sum();
    let draws = 300;
    let call = toy.call_repeated(device, draws);
    let draw = call.exhaustive_alternatives(&vec![facts.clone(); draws], &ChainUniforms::from_seed(11, call.documents())).unwrap();
    for d in 0..draws {
        assert!((draw.log_probability[d] - total.ln()).abs() < 2e-4);
        assert_eq!(draw.positions[d], vec![0, 1]);
    }
    for (sequence, p) in &event {
        let p = p / total;
        let q = draw.alternatives.iter().filter(|a| a.as_slice() == sequence.as_slice()).count() as f64 / draws as f64;
        assert!((p - q).abs() < 4.0 * (p * (1.0 - p) / draws as f64).max(0.0).sqrt() + 0.01, "{sequence:?}: {p} vs {q}");
    }
}

/// Inputs the draw cannot use are errors that the training update retries or skips, not panics.
#[test]
fn subsequence_refuses_inputs_it_cannot_draw_from_with_an_error() {
    let toy = toy(130, true);
    let facts = vec![set(&[1, 2], &[[0, 1], [1, 1]], &[[1, 0]])];
    let call = toy.call_repeated(&device(), 2);
    let short = ChainUniforms::from_seed(11, &call.documents()[..1]);
    assert!(call.exhaustive_alternatives(&vec![facts.clone(); 2], &short).is_err());
    assert!(call.exhaustive_alternatives(&[facts.clone()], &ChainUniforms::from_seed(11, call.documents())).is_err());
    assert!(call.exhaustive_alternatives(&vec![facts; 2], &ChainUniforms::from_seed(11, call.documents())).is_ok());
}

/// On a document whose slots are all labelled (L = Q, no absent sets) the labelled-subsequence
/// event is the exhaustive one: facts at slots 0..L−1, END at L. Both queries then give the same
/// exact log P and the same law of the alternatives (draw frequencies from the same uniforms;
/// the subsequence's gap rows, M(F) − M(A), are zero only up to rounding, so a draw near a
/// boundary may differ).
#[test]
fn exhaustive_and_subsequence_alternatives_agree_when_every_slot_is_labelled() { agreement(&device()) }

fn agreement(device: &Device) {
    let toy = toy(140, true);
    let facts = vec![set(&[1, 2], &[[0, 1], [1, 1]], &[[1, 0]]), set(&[2], &[[0, 0]], &[[0, 1], [1, 1]]),
        set(&[1, 2], &[[1, 0], [0, 0]], &[[0, 1], [1, 0]])];
    let draws = 400;
    let call = toy.call_repeated(device, draws);
    let uniforms = ChainUniforms::from_seed(13, call.documents());
    let exhaustive = call.exhaustive_alternatives(&vec![facts.clone(); draws], &uniforms).unwrap();
    let subsequence = call.labelled_subsequence(&vec![facts.clone(); draws], &vec![Vec::new(); draws], &uniforms).unwrap();
    for d in 0..draws {
        assert!(exhaustive.log_probability[d].is_finite());
        assert!((exhaustive.log_probability[d] - subsequence.log_probability[d]).abs() < 2e-4,
            "{} vs {}", exhaustive.log_probability[d], subsequence.log_probability[d]);
        assert_eq!(subsequence.positions[d], vec![0, 1, 2]);
    }
    let law = |draw: &SubsequenceDraw| {
        let mut law = std::collections::BTreeMap::new();
        for alternatives in &draw.alternatives { *law.entry(alternatives.clone()).or_insert(0.0) += 1.0 / draws as f64; }
        law
    };
    let (exhaustive, subsequence) = (law(&exhaustive), law(&subsequence));
    assert!(exhaustive.len() > 1, "the draws differ");
    for sequence in exhaustive.keys().chain(subsequence.keys()) {
        let (p, q) = (exhaustive.get(sequence).copied().unwrap_or(0.0), subsequence.get(sequence).copied().unwrap_or(0.0));
        assert!((p - q).abs() < 4.0 * (2.0 * p * (1.0 - p) / draws as f64).sqrt() + 0.01, "{sequence:?}: {p} vs {q}");
    }
}

/// Random small cases, several in one call (labelled and exhaustive documents, absent sets,
/// different fact counts): log P(E) and the law of the alignment with the alternatives
/// against enumeration. Absent sets are disjoint from the facts and from each other (the
/// gap row subtracts each once): facts carry relation 1 when a case has absent sets, which
/// carry relation 2 and one distinct subject pair each.
#[test]
fn random_cases_in_one_call_match_enumeration() { random_cases(&device()) }

fn random_cases(device: &Device) {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let mut rng = StdRng::seed_from_u64(5);
    let pairs = [[0, 0], [0, 1], [1, 0], [1, 1]];
    let random_set = |rng: &mut StdRng, relations: &[usize]| {
        let mut pick = |all: &[usize]| { let chosen: Vec<usize> = all.iter().copied().filter(|_| rng.random::<f64>() < 0.5).collect();
            if chosen.is_empty() { vec![all[rng.random_range(0..all.len())]] } else { chosen } };
        let relations = pick(relations);
        let subjects = pick(&[0, 1, 2, 3]).into_iter().map(|i| pairs[i]).collect();
        let objects = pick(&[0, 1, 2, 3]).into_iter().map(|i| pairs[i]).collect();
        TupleSet { relations, subjects, objects }
    };
    for seed in 0..3u64 {
        let toy = toy(200 + seed, seed % 2 == 0);
        let (cases, copies) = (4, 150);
        let call = toy.call_repeated(device, cases * copies);
        let mut facts = Vec::new();
        let mut absent = Vec::new();
        let mut exhaustive = Vec::new();
        let mut exact = Vec::new();
        for case in 0..cases {
            let labelled = rng.random_range(0..=3);
            let is_exhaustive = case == 0;
            let absent_count = if is_exhaustive { 0 } else { rng.random_range(0..=2) };
            let fact_relations: &[usize] = if absent_count > 0 { &[1] } else { &[1, 2] };
            let case_facts: Vec<TupleSet> = (0..labelled).map(|_| random_set(&mut rng, fact_relations)).collect();
            let case_absent: Vec<TupleSet> = (0..absent_count).map(|j| TupleSet { subjects: vec![pairs[j]], ..random_set(&mut rng, &[2]) }).collect();
            // (positions, alternatives) → probability, unnormalised.
            let mut law = std::collections::BTreeMap::new();
            if is_exhaustive {
                let hidden = ChainEvidence::hidden(3);
                for s in toy.sequences().into_iter().filter(|s| s.len() == labelled && s.iter().zip(&case_facts).all(|(t, f)| Toy::holds(f, t))) {
                    *law.entry(((0..labelled).collect::<Vec<_>>(), s.clone())).or_insert(0.0) += toy.probability(&s) * toy.soft_weight(&s, &hidden);
                }
            } else {
                for (s, positions, p) in toy.subsequence_event(&case_facts, &case_absent) {
                    let alternatives: Vec<_> = positions.iter().map(|&slot| s[slot]).collect();
                    *law.entry((positions, alternatives)).or_insert(0.0) += p;
                }
            }
            exact.push(law);
            for _ in 0..copies { facts.push(case_facts.clone()); absent.push(case_absent.clone()); exhaustive.push(is_exhaustive); }
        }
        let uniforms = ChainUniforms::from_seed(17 + seed, call.documents());
        let draw = call.subsequence(&facts, &absent, &exhaustive, &uniforms).unwrap();
        for (case, law) in exact.iter().enumerate() {
            let total: f64 = law.values().sum();
            let mut seen = std::collections::BTreeMap::new();
            for d in case * copies..(case + 1) * copies {
                let got = draw.log_probability[d];
                assert!(got == total.ln() || (got - total.ln()).abs() < 2e-4, "seed {seed} case {case}: {got} vs {}", total.ln());
                if total > 0.0 { *seen.entry((draw.positions[d].clone(), draw.alternatives[d].clone())).or_insert(0.0) += 1.0 / copies as f64; }
            }
            for key in law.keys().chain(seen.keys()) {
                let p = law.get(key).map_or(0.0, |p| p / total);
                let q = seen.get(key).copied().unwrap_or(0.0);
                let spread = (p * (1.0 - p) / copies as f64).max(0.0).sqrt();
                assert!((p - q).abs() < 4.0 * spread + 0.02, "seed {seed} case {case} {key:?}: {p} vs {q}");
            }
        }
    }
}

/// Excluded tuples that carry nearly all of each slot's mass (their values' ψ raised by 20,
/// so the allowed rest is about e⁻²⁰ of the slot, below the f32 resolution of the slot's
/// total): log P and every Eq. (9) flow match the enumeration (the flow as the gradient in
/// log ω with every normaliser held), and no flow is negative; with disjoint absent sets and
/// with two that overlap (the exclusion is of their union). Formed as M(F) − Σ M(X), the
/// rest of such a slot is rounding noise: log P came out −∞ here with the disjoint sets.
#[test]
fn excluded_tuples_carrying_the_mass_give_exact_nonnegative_flows() { excluded_mass(&device()) }

fn excluded_mass(device: &Device) {
    let mut toy = toy(80, true);
    for slot in 0..toy.slots {
        toy.potential[0][slot][2] += 20.0;
        toy.potential[1][slot][1] += 20.0;
        toy.potential[2][slot][1] += 20.0;
    }
    let call = toy.call(device);
    let all = [[0, 0], [0, 1], [1, 0], [1, 1]];
    for second in [set(&[0], &[[1, 1], [0, 1]], &[[0, 0]]), set(&[2, 0], &[[1, 1], [0, 1]], &[[0, 0]]),
        set(&[0, 1], &[[1, 1], [0, 1]], &[[0, 0]])] {
        let mut evidence = ChainEvidence::hidden(3);
        evidence.absent = vec![set(&[2], &[[1, 1]], &all), second];
        evidence.gap_constraint = Some(GapConstraint { facts: vec![set(&[1], &[[0, 1]], &[[1, 0]])], positions: vec![1] });
        evidence.fields[1] = [FieldEvidence::Values(vec![1]), FieldEvidence::Values(vec![0]), FieldEvidence::Values(vec![1]),
            FieldEvidence::Values(vec![1]), FieldEvidence::Values(vec![0])];
        let expected = toy.log_mass(&evidence, &evidence);
        let got = host(call.log_evidence(std::slice::from_ref(&evidence)))[0];
        assert!((got - expected).abs() < 2e-4, "log P {got} vs {expected}");
        let flows = call.flows(std::slice::from_ref(&evidence), std::slice::from_ref(&evidence), &[1.0]).negative;
        let moved = |change: &dyn Fn(&mut Toy, f64)| {
            let step = 1e-5;
            let value = |sign: f64| { let mut moved = toy.clone(); change(&mut moved, (sign * step).exp()); moved.log_mass(&evidence, &evidence) };
            (value(1.0) - value(-1.0)) / (2.0 * step)
        };
        let transition = host(flows.transition.reshape([toy.states * toy.states]));
        let (initial, stop, cont, first) = (host(flows.initial), host(flows.stop), host(flows.cont), host(flows.stop_initial));
        for value in transition.iter().chain(&initial).chain(&stop).chain(&cont).chain(&first) {
            assert!(*value >= 0.0, "negative flow {value}");
        }
        let check = |got: f64, expected: f64, what: &str| assert!((got - expected).abs() < 1e-3, "{what}: {got} vs {expected}");
        for a in 0..toy.states {
            for b in 0..toy.states { check(transition[a * toy.states + b], moved(&|t, f| t.transition[a][b] *= f), "transition"); }
            check(initial[a], moved(&|t, f| t.initial[a] *= f), "initial");
            check(stop[a], moved(&|t, f| t.stop[a] *= f), "stop");
            check(cont[a], moved(&|t, f| t.cont[a] *= f), "continue");
        }
        check(first[0], moved(&|t, f| t.stop_initial[0] *= f), "slot-0 stop");
        check(first[1], moved(&|t, f| t.stop_initial[1] *= f), "slot-0 continue");
    }
}

/// c revealed (the r19 step-7994 failure): the condition and the target both carry the absent
/// sets and the gap constraint, so their conjunction lists every absent set twice. A tuple
/// avoids a set listed twice as it avoids it once, so −log P(target | condition) and the flows
/// of both recursions match enumeration, and no flow is negative. The difference form
/// subtracted the listed sets one by one, i.e. the absent mass twice: on klue-re-v1_train_00017
/// (56 sets listed twice) the joint's slot-0 continue flow was −5.32, and −5.32 again in f64.
#[test]
fn revealed_c_lists_absent_sets_twice_without_changing_the_event() { revealed_c(&device()) }

fn revealed_c(device: &Device) {
    let mut toy = toy(81, true);
    for slot in 0..toy.slots { toy.potential[0][slot][2] += 3.0; toy.potential[1][slot][1] += 3.0; }
    let call = toy.call(device);
    let mut condition = ChainEvidence::hidden(3);
    condition.absent = vec![set(&[2], &[[1, 1]], &[[0, 0], [0, 1], [1, 0], [1, 1]]), set(&[0], &[[0, 1]], &[[0, 0]])];
    condition.gap_constraint = Some(GapConstraint { facts: vec![set(&[1], &[[0, 1]], &[[1, 0]])], positions: vec![1] });
    let mut target = condition.clone();
    target.fields[1] = [FieldEvidence::Values(vec![1]), FieldEvidence::Values(vec![0]), FieldEvidence::Values(vec![1]),
        FieldEvidence::Values(vec![1]), FieldEvidence::Values(vec![0])];
    let joint = crate::chain_circuit::conjunction(&target, &condition);
    assert_eq!(joint.absent.len(), 4, "the conjunction lists each absent set twice");
    let log_conditional = |toy: &Toy| toy.log_mass(&joint, &condition) - toy.log_mass(&condition, &condition);
    let got = host(call.event_nll(std::slice::from_ref(&target), std::slice::from_ref(&condition)))[0];
    assert!((got + log_conditional(&toy)).abs() < 2e-4, "−log P {got} vs {}", -log_conditional(&toy));
    let flows = call.flows(std::slice::from_ref(&target), std::slice::from_ref(&condition), &[1.0]);
    let parts = |set: &FlowSet| [host(set.transition.clone().reshape([toy.states * toy.states])), host(set.initial.clone()),
        host(set.stop.clone()), host(set.cont.clone()), host(set.stop_initial.clone())];
    let (positive, negative) = (parts(&flows.positive), parts(&flows.negative));
    for value in positive.iter().chain(&negative).flatten() { assert!(*value >= 0.0, "negative flow {value}"); }
    let moved = |change: &dyn Fn(&mut Toy, f64)| {
        let step = 1e-5;
        let value = |sign: f64| { let mut moved = toy.clone(); change(&mut moved, (sign * step).exp()); log_conditional(&moved) };
        (value(1.0) - value(-1.0)) / (2.0 * step)
    };
    let check = |part: usize, index: usize, expected: f64, what: &str| {
        let got = positive[part][index] - negative[part][index];
        assert!((got - expected).abs() < 1e-3, "{what}: {got} vs {expected}");
    };
    for a in 0..toy.states {
        for b in 0..toy.states { check(0, a * toy.states + b, moved(&|t, f| t.transition[a][b] *= f), "transition"); }
        check(1, a, moved(&|t, f| t.initial[a] *= f), "initial");
        check(2, a, moved(&|t, f| t.stop[a] *= f), "stop");
        check(3, a, moved(&|t, f| t.cont[a] *= f), "continue");
    }
    check(4, 0, moved(&|t, f| t.stop_initial[0] *= f), "slot-0 stop");
    check(4, 1, moved(&|t, f| t.stop_initial[1] *= f), "slot-0 continue");
}

/// The same enumeration checks with the call on the GPU device.
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn partial_labels_and_exhaustive_events_match_enumeration_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device();
    t2(&device);
    excluded_mass(&device);
    revealed_c(&device);
    t3_partial(&device);
    t3_exhaustive(&device);
    agreement(&device);
    random_cases(&device);
}

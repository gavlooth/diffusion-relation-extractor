use super::*;

fn span(start: usize, end: usize) -> RawSpan { RawSpan { start, end } }
fn fact(relation: usize, start: usize) -> TripletValue {
    TripletValue::Fact { subject: span(start, start + 1), relation, object: span(start + 2, start + 3) }
}
fn candidate(value: TripletValue, probability: f64) -> TripletCandidate {
    TripletCandidate { value, probability, tokens: [0, 1, 2, 3], byte_offsets: [0, 1, 0, 1] }
}
fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance, "{a} != {b}");
}

#[test]
fn raw_spans_validate_nonempty_exact_utf8_grounding() {
    let source = "aé東京𐀀z";
    assert_eq!(RawSpan::new(source, 1, 3).unwrap(), span(1, 3));
    assert_eq!(&source[RawSpan::new(source, 3, 9).unwrap().start..9], "東京");
    for (start, end) in [(2, 3), (1, 2), (3, 3), (4, 3), (0, 100)] {
        assert!(RawSpan::new(source, start, end).is_err());
    }
}

#[test]
fn whole_tuple_topk_deduplicates_events_without_counting_draw_frequency() {
    let a = candidate(fact(1, 0), 0.35); let b = candidate(fact(2, 4), 0.25);
    let empty = candidate(TripletValue::Empty, 0.3);
    let feedback = TripletFeedback::from_candidates(&[a, a, empty, b, a], 2).unwrap();
    assert_eq!(feedback.candidates.len(), 2);
    assert_eq!(feedback.candidates[0].value, a.value);
    assert_eq!(feedback.candidates[1].value, TripletValue::Empty);
    assert_eq!(feedback.candidates[1].tokens, [0; 4]);
    close(feedback.retained_mass, 0.65, 1e-14);
    close(feedback.weights[0], 7.0 / 13.0, 1e-14);
    close(feedback.weights.iter().sum(), 1.0, 1e-14);
    close(feedback.entropy, -(7.0f64 / 13.0).ln() * 7.0 / 13.0 - (6.0f64 / 13.0).ln() * 6.0 / 13.0, 1e-14);
    let reordered = TripletFeedback::from_candidates(&[b, a, empty, a], 2).unwrap();
    assert_eq!(feedback, reordered);
    assert_eq!(TripletFeedback::from_candidates(&[a, b, empty], 8).unwrap().candidates.len(), 3);
    let absent = TripletFeedback::from_candidates(&[], 8).unwrap();
    assert!(absent.weights.is_empty()); assert_eq!(absent.retained_mass, 0.0); assert_eq!(absent.entropy, 0.0);
}

#[test]
fn feedback_ties_are_stable_and_invalid_masses_are_not_silently_normalized() {
    let a = candidate(fact(1, 0), 0.25); let b = candidate(fact(1, 4), 0.25);
    assert_eq!(TripletFeedback::from_candidates(&[b, a], 1).unwrap().candidates[0].value, a.value);
    for mass in [-0.1, f64::NAN, f64::INFINITY, 1.1] {
        assert!(TripletFeedback::from_candidates(&[candidate(a.value, mass)], 8).is_err());
    }
    assert!(TripletFeedback::from_candidates(&[candidate(a.value, 0.8), candidate(b.value, 0.8)], 8).is_err());
    assert!(TripletFeedback::from_candidates(&[a], 0).is_err());
}

#[test]
fn soft_evidence_keeps_unretained_values_possible_and_empty_is_relation_only() {
    let mut a = candidate(fact(1, 0), 0.4); a.tokens = [1, 1, 2, 3];
    let mut b = candidate(fact(1, 4), 0.2); b.tokens = [0, 1, 3, 3];
    let feedback = TripletFeedback::from_candidates(&[a, b, candidate(TripletValue::Empty, 0.3)], 8).unwrap();
    let evidence = feedback.soft_log_evidence(5, 5, 4, 0.05).unwrap();
    close(f64::from(evidence[0][1].exp()), 1.0, 1e-7);
    close(f64::from(evidence[0][4].exp()), 0.525, 1e-7);
    close(f64::from(evidence[0][0].exp()), 0.05, 1e-7);
    close(f64::from(evidence[1][1].exp()), 1.0, 1e-7);
    close(f64::from(evidence[1][0].exp()), 0.525, 1e-7);
    close(f64::from(evidence[1][4].exp()), 0.05, 1e-7); // NONE remains possible, never a hard cutoff.
    assert!(evidence.iter().flatten().all(|value| value.is_finite() && *value <= 0.0));
    let empty = TripletFeedback::from_candidates(&[candidate(TripletValue::Empty, 0.9)], 8).unwrap()
        .soft_log_evidence(5, 5, 4, 0.05).unwrap();
    assert_eq!(empty[0][4], 0.0);
    assert!(empty[1..].iter().flatten().all(|&value| value == 0.0));
    let initial = TripletFeedback::default().soft_log_evidence(5, 5, 4, 0.05).unwrap();
    assert!(initial.iter().flatten().all(|&value| value == 0.0));
    assert!(feedback.soft_log_evidence(5, 5, 4, 0.0).is_err());
    assert!(feedback.soft_log_evidence(5, 5, 1, 0.05).is_err()); // Positive NR is not a fact.
}

#[test]
fn tiny_absolute_tuple_mass_still_gives_finite_relative_feedback() {
    let feedback = TripletFeedback::from_candidates(&[candidate(fact(1, 0), 1e-200)], 8).unwrap();
    let evidence = feedback.soft_log_evidence(3, 5, 0, 0.05).unwrap();
    assert_eq!(evidence[0][1], 0.0);
    assert!(evidence.iter().flatten().all(|value| value.is_finite()));
    assert_eq!(feedback.weights, vec![1.0]);
}

#[test]
fn slerp_preserves_directional_geometry_and_interpolates_norm_separately() {
    let output = slerp(&[2.0, 0.0], &[0.0, 4.0], 0.5, 0).unwrap();
    close(f64::from(output[0]), 3.0 / 2.0f64.sqrt(), 2e-7);
    close(f64::from(output[1]), 3.0 / 2.0f64.sqrt(), 2e-7);
    let parallel = slerp(&[2.0, 0.0], &[5.0, 0.0], 0.4, 0).unwrap();
    close(f64::from(parallel[0]), 3.2, 2e-7); assert_eq!(parallel[1], 0.0);
    assert_eq!(slerp(&[2.0, 0.0], &[0.0, 4.0], 0.0, 0).unwrap(), vec![2.0, 0.0]);
    assert_eq!(slerp(&[2.0, 0.0], &[0.0, 4.0], 1.0, 0).unwrap(), vec![0.0, 4.0]);
}

#[test]
fn slerp_zero_near_parallel_and_antipodal_cases_are_finite_replayable() {
    assert_eq!(slerp(&[0.0, 0.0], &[2.0, 0.0], 0.25, 0).unwrap(), vec![0.5, 0.0]);
    assert_eq!(slerp(&[2.0, 0.0], &[0.0, 0.0], 0.25, 0).unwrap(), vec![1.5, 0.0]);
    assert_eq!(slerp(&[0.0, 0.0], &[0.0, 0.0], 0.25, 0).unwrap(), vec![0.0, 0.0]);
    let antipodal = slerp(&[2.0, 0.0, 0.0], &[-2.0, 0.0, 0.0], 0.5, 7).unwrap();
    assert_eq!(antipodal, slerp(&[2.0, 0.0, 0.0], &[-2.0, 0.0, 0.0], 0.5, 7).unwrap());
    close(antipodal.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt(), 2.0, 1e-7);
    close(f64::from(antipodal[0]), 0.0, 1e-7);
    for right in [[-1.0, 1e-8], [1.0, 1e-6]] {
        assert!(slerp(&[1.0, 0.0], &right, 0.5, 1).unwrap().iter().all(|value| value.is_finite()));
    }
    assert!(slerp(&[1.0], &[-1.0], 0.5, 0).is_err());
    assert!(slerp(&[f32::NAN], &[0.0], 0.5, 0).is_err());
    assert!(slerp(&[1.0], &[1.0], -0.1, 0).is_err());
    assert!(slerp(&[f32::MAX, f32::MAX], &[f32::MAX, -f32::MAX], 0.5, 0).is_err());
}

#[test]
fn complete_event_matching_reuses_rectangular_assignment_and_reports_overflow() {
    let costs = vec![vec![3.0, 1.0, 9.0], vec![1.0, 7.0, 8.0]];
    let matching = match_triplet_costs(&costs, 3).unwrap();
    assert_eq!(matching.matches, vec![(0, 1), (1, 0)]);
    assert_eq!(matching.unmatched_slots, vec![2]); assert!(matching.unmatched_gold.is_empty());
    let overflow = match_triplet_costs(&[vec![1.0, 100.0], vec![100.0, 1.0], vec![3.0, 3.0]], 2).unwrap();
    assert_eq!(overflow.matches, vec![(0, 0), (1, 1)]); assert_eq!(overflow.unmatched_gold, vec![2]);
    assert_eq!(match_triplet_costs(&[], 3).unwrap().unmatched_slots, vec![0, 1, 2]);
    assert_eq!(match_triplet_costs(&[vec![], vec![]], 0).unwrap().unmatched_gold, vec![0, 1]);
    assert!(match_triplet_costs(&[vec![f64::INFINITY]], 1).is_err());
    assert!(match_triplet_costs(&[vec![1.0]], 2).is_err());
    assert_eq!(match_triplet_costs(&[vec![-2.0, -2.0, 3.0]], 3).unwrap().matches, vec![(0, 0)]);
}

fn subsets(n: usize, r: usize) -> Vec<Vec<usize>> {
    (0..1usize << n).filter(|mask| mask.count_ones() as usize == r)
        .map(|mask| (0..n).filter(|&index| mask & (1 << index) != 0).collect()).collect()
}

#[test]
fn unary_remask_probabilities_and_partition_match_fp64_enumeration() {
    let energy = [0.7, -0.3, 1.5, -1.2, 0.0]; let sets = subsets(5, 2);
    let scores: Vec<_> = sets.iter().map(|set| -set.iter().map(|&index| energy[index]).sum::<f64>()).collect();
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = scores.iter().map(|score| (score - maximum).exp()).sum();
    let sampler = UnaryRemask::new(&energy, 2).unwrap();
    close(sampler.log_partition(), maximum + total.ln(), 1e-13);
    for exploration in [0.0, 0.1, 1.0] {
        let mut sum = 0.0;
        for (set, score) in sets.iter().zip(&scores) {
            let expected = exploration / sets.len() as f64 + (1.0 - exploration) * (score - maximum).exp() / total;
            let actual = sampler.log_probability(set, exploration).unwrap().exp();
            close(actual, expected, 1e-13); sum += actual;
        }
        close(sum, 1.0, 1e-13);
    }
}

#[test]
fn unary_sampler_real_draws_match_the_fixed_cardinality_mixture() {
    let energy = [0.0, 0.5, -0.8, 1.2]; let sampler = UnaryRemask::new(&energy, 2).unwrap();
    let sets = subsets(4, 2); let mut counts = vec![0usize; sets.len()]; let trials = 20_000;
    for trial in 0..trials {
        let uniforms: Vec<_> = (0..4).map(|slot| f64::from(indexed_uniform(19, 7, 0, slot, trial, 1))).collect();
        let mixture = f64::from(indexed_uniform(19, 7, 0, 0, trial, 2));
        let selected = sampler.sample(&[0, 1, 2, 3], mixture, &uniforms, 0.1).unwrap();
        assert_eq!(selected.slots.len(), 2);
        counts[sets.iter().position(|set| *set == selected.slots).unwrap()] += 1;
    }
    for (set, count) in sets.iter().zip(counts) {
        close(count as f64 / trials as f64, sampler.log_probability(set, 0.1).unwrap().exp(), 0.02);
    }
}

#[test]
fn unary_remask_scales_to_256_and_preserves_extreme_energy_residuals() {
    let energy = vec![1e30; 256]; let sampler = UnaryRemask::new(&energy, 128).unwrap();
    let selected: Vec<_> = (0..128).collect();
    let log_choose: f64 = (1..=128).map(|i| ((128 + i) as f64).ln() - (i as f64).ln()).sum();
    close(sampler.log_probability(&selected, 0.0).unwrap(), -log_choose, 1e-10);
    let eligible: Vec<_> = (0..256).map(|index| index * 2).collect();
    let draws: Vec<_> = (0..256).map(|slot| f64::from(indexed_uniform(7, 3, 4, slot, 0, 1))).collect();
    for mixture in [0.0, 0.9] {
        let mask = sampler.sample(&eligible, mixture, &draws, 0.1).unwrap();
        assert_eq!(mask.slots.len(), 128);
        assert!(mask.slots.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(mask.slots.iter().all(|slot| slot % 2 == 0));
    }
    for r in [0, 256] {
        let forced = UnaryRemask::new(&energy, r).unwrap().sample(&eligible, 0.7, &draws, 0.1).unwrap();
        assert_eq!(forced.slots.len(), r);
    }
    assert!(sampler.sample(&eligible, 1.0, &draws, 0.1).is_err());
    assert!(sampler.sample(&eligible, 0.5, &draws[..255], 0.1).is_err());
    assert!(UnaryRemask::new(&[f64::NAN], 1).is_err());
    assert!(UnaryRemask::new(&[0.0], 2).is_err());
}

#[test]
fn cosine_schedule_counts_whole_slots_and_finalizes_only_after_ten_calls() {
    let expected = [256, 253, 244, 229, 208, 182, 151, 117, 80, 41];
    assert_eq!((0..10).map(|round| remask_count(256, round, 10).unwrap()).collect::<Vec<_>>(), expected);
    assert_eq!(remask_count(256, 10, 10).unwrap(), 0);
    assert!(remask_count(256, 11, 10).is_err()); assert!(remask_count(256, 0, 0).is_err());
}

#[test]
fn equal_work_rank_labels_require_actual_comparable_known_outcomes() {
    let work = BranchWork { state_identity: 1, schedule_identity: 2, random_identity: 3,
        calls: 2, mask_size: 8, allocated_query_calls: 512 };
    let left = BranchOutcome { work, known_loss: Some(0.4) }; let right = BranchOutcome { work, known_loss: Some(0.9) };
    assert_eq!(equal_work_preference(left, right).unwrap(), Some(BranchPreference::Left));
    assert_eq!(equal_work_preference(right, left).unwrap(), Some(BranchPreference::Right));
    assert_eq!(equal_work_preference(left, left).unwrap(), None);
    assert_eq!(equal_work_preference(left, BranchOutcome { known_loss: None, ..right }).unwrap(), None);
    assert!(equal_work_preference(left, BranchOutcome { work: BranchWork { calls: 3, ..work }, ..right }).is_err());
    assert!(equal_work_preference(left, BranchOutcome { known_loss: Some(f64::NAN), ..right }).is_err());
}

#[test]
fn logical_rng_is_replayable_padding_independent_and_never_rounds_up_to_one() {
    let slots = [7, 1, 12, 3];
    let forward: Vec<_> = slots.iter().map(|&slot| indexed_uniform(4, 77, 2, slot, 9, 1)).collect();
    let reverse: Vec<_> = slots.iter().rev().map(|&slot| indexed_uniform(4, 77, 2, slot, 9, 1)).collect();
    assert_eq!(forward.iter().copied().rev().collect::<Vec<_>>(), reverse);
    let baseline = indexed_uniform(4, 77, 2, 7, 9, 1);
    for other in [indexed_uniform(5, 77, 2, 7, 9, 1), indexed_uniform(4, 78, 2, 7, 9, 1),
        indexed_uniform(4, 77, 3, 7, 9, 1), indexed_uniform(4, 77, 2, 8, 9, 1),
        indexed_uniform(4, 77, 2, 7, 10, 1), indexed_uniform(4, 77, 2, 7, 9, 2)] { assert_ne!(baseline, other); }
    for slot in 0..4096 { let value = indexed_uniform(4, 77, 2, slot, 9, 1); assert!((0.0..1.0).contains(&value)); }
}

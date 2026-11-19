use super::*;

/// A law over (z, C) for two roots and counts 0..=3, normalised.
fn law(weights: [[f64; 4]; 2]) -> CountPosterior {
    let total: f64 = weights.iter().flatten().sum();
    CountPosterior { log_mass: 0.0, log_probability: weights.iter().map(|row| row.iter().map(|w| (w / total).ln()).collect()).collect() }
}

/// P(g ∈ X, C = c) for each count c by enumerating every document: root z, count C, and each
/// slot i < C's value from `leaves[i][z]` (probabilities of the values; value 0 is g).
fn enumerated(weights: [[f64; 4]; 2], leaves: &[[[f64; 3]; 2]; 3]) -> [f64; 4] {
    let total: f64 = weights.iter().flatten().sum();
    let mut inside = [0.0; 4];
    for (z, row) in weights.iter().enumerate() {
        for (count, &weight) in row.iter().enumerate() {
            for code in 0..3usize.pow(count as u32) {
                let (mut probability, mut rest, mut holds) = (weight / total, code, false);
                for leaf in leaves.iter().take(count) {
                    let value = rest % 3; rest /= 3;
                    probability *= leaf[z][value];
                    holds |= value == 0;
                }
                if holds { inside[count] += probability; }
            }
        }
    }
    inside
}

#[test]
fn inclusion_equals_enumeration_with_two_roots_and_several_counts_cpu() {
    let weights = [[0.05, 0.2, 0.1, 0.15], [0.1, 0.05, 0.25, 0.1]];
    let leaves:[[[f64;3];2];3]=[[[0.3,0.5,0.2],[0.05,0.15,0.8]],[[0.6,0.1,0.3],[0.2,0.2,0.6]],[[0.1,0.1,0.8],[0.7,0.2,0.1]]];
    let slot_log_p = leaves.iter().map(|leaf| leaf.iter().map(|values| values[0].ln()).collect()).collect::<Vec<Vec<f64>>>();
    let inclusion = log_inclusion(&law(weights), &slot_log_p);
    let by_count = enumerated(weights, &leaves);
    let expected = by_count.iter().sum::<f64>();
    assert!((inclusion.log_probability.exp() - expected).abs() < 1e-14, "{} != {expected}", inclusion.log_probability.exp());
    assert_eq!(inclusion.log_joint.len(), 4);
    for (joint, expected) in inclusion.log_joint.iter().zip(by_count) {
        assert!((joint.exp() - expected).abs() < 1e-15, "P(g ∈ X, C) by count: {} != {expected}", joint.exp());
    }
    assert_eq!(inclusion.log_joint[0], f64::NEG_INFINITY, "an empty document holds no fact");
    assert_eq!(inclusion.log_omitted, f64::NEG_INFINITY, "every count is covered by the three computed slots");
    // Two computed slots: count 3 is omitted and its third slot is taken not to hold g.
    let truncated = log_inclusion(&law(weights), &slot_log_p[..2]);
    let omitted: f64 = (weights[0][3] + weights[1][3]) / weights.iter().flatten().sum::<f64>();
    assert!((truncated.log_omitted.exp() - omitted).abs() < 1e-14);
    assert!(truncated.log_probability.exp() <= expected && expected <= truncated.log_probability.exp() + omitted + 1e-15);
}

/// The old rule's failure case: in every slot another tuple is more probable than g, so the
/// per-slot maximum never picks g, but g is in the document with probability 1 − 0.7³.
#[test]
fn a_fact_plausible_in_several_slots_gets_the_summed_chance_cpu() {
    let weights = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]];
    let leaves:[[[f64;3];2];3]=[[[0.3,0.35,0.35];2];3];
    let slot_log_p = leaves.iter().map(|leaf| leaf.iter().map(|values| values[0].ln()).collect()).collect::<Vec<Vec<f64>>>();
    let probability = log_inclusion(&law(weights), &slot_log_p).log_probability.exp();
    assert!((probability - (1.0 - 0.7f64.powi(3))).abs() < 1e-14);
    assert!(probability > 0.5, "the summed chance passes the Bayes threshold while no slot's top tuple is g");
}

/// An early prefix slot that is almost surely positive (EMPTY ≈ e^-40) with a spread leaf: its
/// top tuple has odds e^37 against EMPTY under the old rule, but occurs with probability 0.05.
#[test]
fn an_almost_surely_positive_slot_with_a_rare_top_tuple_is_not_emitted_cpu() {
    let empty = (-40.0f64).exp();
    let posterior = CountPosterior { log_mass: 0.0, log_probability: vec![vec![empty.ln(), (1.0 - empty).ln()]] };
    let top = 0.05f64;
    let inclusion = log_inclusion(&posterior, &[vec![top.ln()]]);
    assert!(top.ln() - empty.ln() > 30.0, "the old slot rule would emit it");
    assert!((inclusion.log_probability.exp() - top * (1.0 - empty)).abs() < 1e-15);
    assert!(inclusion.log_probability.exp() < 0.5);
}

#[test]
fn trajectories_are_averaged_in_probability_space_cpu() {
    let values = [0.9f64.ln(), 0.1f64.ln()];
    assert!((log_mean_probability(&values).exp() - 0.5).abs() < 1e-15);
    let geometric = (values[0] + values[1]) / 2.0;
    assert!(geometric.exp() < 0.31, "a log-space mean would give 0.3, not the probability 0.5");
    assert!((log1mexp((0.25f64).ln()) - 0.75f64.ln()).abs() < 1e-15);
    assert!((log1mexp(-1e-12) - (1e-12f64).ln()).abs() < 1e-9);
}

#[test]
fn covering_slots_reach_the_omitted_mass_tolerance_cpu() {
    let posterior = law([[0.5, 0.25, 0.125, 0.125], [0.0, 0.0, 0.0, 0.0]]);
    assert_eq!(covering_slots(&posterior, 0, 0.3f64.ln()), 1, "P(C > 0) = 0.5, P(C > 1) = 0.25");
    assert_eq!(covering_slots(&posterior, 2, 0.3f64.ln()), 2, "never fewer than the minimum");
    assert_eq!(covering_slots(&posterior, 0, f64::NEG_INFINITY), 3, "zero tolerance covers the whole support");
}

//! Fact readout as inclusion probability (review finding 2; design §24.3).
//!
//! Under the count node, given root z and count C the slots i < C are independent positive
//! leaves and the slots at or above C are EMPTY. A canonical fact g therefore occurs anywhere
//! in the document with probability
//!   P(g ∈ X | s) = 1 − Σ_{z,C} P(z, C | s) Π_{i<C} [1 − p_i(g | z, s)],
//! where p_i(g | z, s) is slot i's positive-leaf probability of the union of g's disjoint
//! alternatives. Everything is host f64 in the log domain.
use crate::count_field::log_sum_exp;
use crate::count_node::CountPosterior;

/// log(1 − e^x) for x ≤ 0, accurate on both sides of −ln 2; −∞ at x = 0.
pub fn log1mexp(x: f64) -> f64 {
    if x > -std::f64::consts::LN_2 { (-x.exp_m1()).ln() } else { (-x.exp()).ln_1p() }
}

/// Inclusion of one fact under one count-node law.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Inclusion {
    /// log P(g ∈ X | s), over the computed slots 0..S.
    pub log_probability: f64,
    /// log P(C > S | s): counts reaching beyond the computed slots. Their slots i ≥ S are taken
    /// not to hold g, so the true probability lies in [e^log_probability, e^log_probability + e^this].
    pub log_omitted: f64,
}

/// `posterior` is the unconstrained law P(z, C | s), `[Z][Q+1]` in logs; `slot_log_p[i][z]` is
/// log p_i(g | z, s) for the computed slots i < S (S ≤ Q).
pub fn log_inclusion(posterior: &CountPosterior, slot_log_p: &[Vec<f64>]) -> Inclusion {
    let computed = slot_log_p.len();
    let mut excluded = Vec::with_capacity(posterior.log_probability.len() * (computed + 1));
    let mut omitted = Vec::new();
    for (z, row) in posterior.log_probability.iter().enumerate() {
        // absent[c] = Σ_{i<c} log(1 − p_i(g | z)) for c ≤ S.
        let mut absent = 0.0;
        for (count, &log_weight) in row.iter().enumerate() {
            if count > computed { omitted.push(log_weight); }
            excluded.push(log_weight + absent);
            if count < computed { absent += log1mexp(slot_log_p[count][z].min(0.0)); }
        }
    }
    Inclusion { log_probability: log1mexp(log_sum_exp(excluded).min(0.0)), log_omitted: log_sum_exp(omitted) }
}

/// log of the mean probability over independent trajectories: averaging happens in probability
/// space, before any log, ranking or threshold.
pub fn log_mean_probability(log_probabilities: &[f64]) -> f64 {
    log_sum_exp(log_probabilities.iter().copied()) - (log_probabilities.len() as f64).ln()
}

/// Smallest slot count S ≥ `minimum` whose omitted count mass P(C > S | s) is at most `tolerance`.
pub fn covering_slots(posterior: &CountPosterior, minimum: usize, log_tolerance: f64) -> usize {
    let support = posterior.log_probability.first().map_or(1, Vec::len);
    let mut tail = vec![f64::NEG_INFINITY; support + 1];
    for count in (0..support).rev() {
        tail[count] = crate::count_node::log_add(tail[count + 1],
            log_sum_exp(posterior.log_probability.iter().map(|row| row[count])));
    }
    // tail[S + 1] = log P(C > S).
    (minimum..support).find(|&slots| tail[slots + 1] <= log_tolerance).unwrap_or(support - 1)
}

#[cfg(test)]
#[path = "fact_inclusion_tests.rs"]
mod tests;

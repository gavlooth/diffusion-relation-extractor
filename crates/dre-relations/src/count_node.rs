//! Count node at the document root (H049, docs/true_soft_diffusion_design.md §23; soft-masked
//! form docs/soft_masked_diffusion_design.md §B6, §A9).
//!
//! P(X | s) ∝ Σ_z π(z) κ_z(C) L_c(C) Π_{i<C} p⁺_i(x_i | z) L_i(x_i) Π_{C≤i<M} L_i(EMPTY), with
//! L_c the count limits of the revealed relation fields (`limit_evidence`) and L_i a slot's
//! revealed fields as indicators.
//! Slot i's positive leaf is its Codpula chain conditioned on R ≠ EMPTY and normalised on the
//! slot's legal inventory. The caller supplies, per materialised slot and root, `positive` =
//! log Σ_{x≠EMPTY} p⁺_i(x|z) L_i(x) and `empty` = log L_i(EMPTY) on one common per-slot scale
//! (the per-slot offset is the same in every (z, C) term and cancels). An unmaterialised slot
//! (i ≥ M) carries no evidence, so its factor is the mass of its normalised leaf: one when a
//! legal positive assignment exists, zero when none does (then C = 0).
//!
//! Everything here is host f64: one document costs O(Z (M + Q)).
use crate::count_field::log_sum_exp;

/// The count evidence of revealed fields `[Q+1]` (design §A9): log 1 on `lower..=upper`
/// (`upper` clamped to the capacity, `None` = no revealed EMPTY), -∞ elsewhere.
pub fn limit_evidence(capacity:usize,lower:usize,upper:Option<usize>)->Vec<f64> {
    let upper=upper.map_or(capacity,|upper|upper.min(capacity));
    (0..=capacity).map(|count|if (lower..=upper).contains(&count) {0.0} else {f64::NEG_INFINITY}).collect()
}
/// One document's count-node inputs. Slot vectors are in logical (prefix) order.
#[derive(Debug, Clone, PartialEq)]
pub struct CountInputs {
    /// log π(z), normalised over roots.
    pub root: Vec<f64>,
    /// log κ_z(C), `[Z][Q+1]`, normalised over C for every root.
    pub kappa: Vec<Vec<f64>>,
    /// log L_c(C), `[Q+1]`: the revealed fields' count limits (`limit_evidence`).
    pub count_evidence: Vec<f64>,
    /// `[M][Z]` positive masses of materialised slots.
    pub positive: Vec<Vec<f64>>,
    /// `[M][Z]` EMPTY masses of materialised slots.
    pub empty: Vec<Vec<f64>>,
    /// log factor of an unmaterialised slot: 0 when the document has a legal positive
    /// assignment, -infinity when it has none.
    pub unmaterialised: f64,
}

/// An observed event: C in `min..=max`, and the first `prefix.len()` slots restricted to
/// the matched gold alternatives. `prefix[i][z]` replaces slot i's positive factor: the
/// event mass with evidence when i < M, the bare leaf probability of the event when i ≥ M.
#[derive(Debug, Clone, PartialEq)]
pub struct CountEvent { pub min: usize, pub max: usize, pub prefix: Vec<Vec<f64>> }
impl CountEvent {
    pub fn unconstrained(capacity: usize) -> Self { Self { min: 0, max: capacity, prefix: Vec::new() } }
}

/// Normalised joint law over (z, C) for one event, with its log normaliser. The law is kept
/// in the log domain: every tail below is accumulated from these logs directly, so a rare
/// tail such as P(C ≤ i) = e^-45 next to P(C > i) ≈ 1 keeps its exact log value, and -∞ means
/// structurally impossible (every (z, C) term in it has an impossible input), never underflow.
#[derive(Debug, Clone, PartialEq)]
pub struct CountPosterior { pub log_mass: f64, pub log_probability: Vec<Vec<f64>> }

impl CountInputs {
    pub fn roots(&self) -> usize { self.root.len() }
    pub fn capacity(&self) -> usize { self.count_evidence.len() - 1 }
    pub fn materialised(&self) -> usize { self.positive.len() }
    pub fn validate(&self) -> Result<(), String> {
        let (roots, support) = (self.roots(), self.count_evidence.len());
        if roots == 0 || support == 0 || self.kappa.len() != roots || self.kappa.iter().any(|row| row.len() != support)
            || self.empty.len() != self.positive.len() || self.positive.len() > support - 1
            || self.positive.iter().chain(&self.empty).any(|row| row.len() != roots) {
            return Err("count node input shapes differ".into());
        }
        if self.root.iter().chain(self.kappa.iter().flatten()).chain(&self.count_evidence)
            .chain(self.positive.iter().flatten()).chain(self.empty.iter().flatten()).any(|v| v.is_nan() || *v == f64::INFINITY) {
            return Err("count node inputs must be finite log masses or -infinity".into());
        }
        if self.unmaterialised != 0.0 && self.unmaterialised != f64::NEG_INFINITY {
            return Err("an unmaterialised slot's factor is one or zero".into());
        }
        Ok(())
    }
    /// log w(z, C) under `event`; -infinity outside it. `[Z][Q+1]`.
    pub fn log_weights(&self, event: &CountEvent) -> Vec<Vec<f64>> {
        let (capacity, materialised, gold) = (self.capacity(), self.materialised(), event.prefix.len());
        (0..self.roots()).map(|z| {
            // prefix[k] = Σ_{i<k} slot factor; empty_suffix[k] = Σ_{k≤i<M} EMPTY factor.
            let mut prefix = vec![0.0; capacity + 2];
            for i in 0..=capacity {
                let factor = if i < gold { event.prefix[i][z] } else if i < materialised { self.positive[i][z] } else { self.unmaterialised };
                prefix[i + 1] = prefix[i] + factor;
            }
            let mut suffix = vec![0.0; materialised + 1];
            for i in (0..materialised).rev() { suffix[i] = suffix[i + 1] + self.empty[i][z]; }
            (0..=capacity).map(|count| {
                if count < event.min || count > event.max || count < gold { return f64::NEG_INFINITY; }
                self.root[z] + self.kappa[z][count] + self.count_evidence[count] + prefix[count] + suffix[count.min(materialised)]
            }).collect()
        }).collect()
    }
    pub fn posterior(&self, event: &CountEvent) -> CountPosterior {
        let weights = self.log_weights(event);
        let log_mass = log_sum_exp(weights.iter().flatten().copied());
        let log_probability = weights.iter().map(|row| row.iter().map(|w|
            if log_mass == f64::NEG_INFINITY { f64::NEG_INFINITY } else { w - log_mass }).collect()).collect();
        CountPosterior { log_mass, log_probability }
    }
    /// log P(B | s) = log mass(B) - log mass(all).
    pub fn event_log_probability(&self, event: &CountEvent) -> f64 {
        self.posterior(event).log_mass - self.posterior(&CountEvent::unconstrained(self.capacity())).log_mass
    }
}

/// log(e^a + e^b) without allocation; -∞ when both are.
pub fn log_add(a: f64, b: f64) -> f64 {
    let maximum = a.max(b);
    if maximum == f64::NEG_INFINITY { maximum } else { maximum + (-(a - b).abs()).exp().ln_1p() }
}
fn exp_rows(rows: Vec<Vec<f64>>) -> Vec<Vec<f64>> { rows.into_iter().map(|row| row.into_iter().map(f64::exp).collect()).collect() }

impl CountPosterior {
    /// P(z, C | B), `[Z][Q+1]`.
    pub fn probability(&self) -> Vec<Vec<f64>> { exp_rows(self.log_probability.clone()) }
    /// log P(z | B).
    pub fn log_roots(&self) -> Vec<f64> { self.log_probability.iter().map(|row| log_sum_exp(row.iter().copied())).collect() }
    /// Root marginal P(z | B).
    pub fn roots(&self) -> Vec<f64> { self.log_roots().into_iter().map(f64::exp).collect() }
    /// Count marginal P(C | B).
    pub fn counts(&self) -> Vec<f64> {
        (0..self.log_probability[0].len()).map(|c| log_sum_exp(self.log_probability.iter().map(|row| row[c])).exp()).collect()
    }
    /// log ω_i(z) = log P(z, C > i | B) for slots `0..slots`, by suffix log-sum-exp over C.
    pub fn log_positive_roots(&self, slots: usize) -> Vec<Vec<f64>> {
        let mut tail = vec![vec![f64::NEG_INFINITY; self.log_probability.len()]; slots];
        for (z, row) in self.log_probability.iter().enumerate() {
            let mut above = f64::NEG_INFINITY; // log Σ_{C > i}
            for i in (0..row.len()).rev() {
                if i < slots { tail[i][z] = above; }
                above = log_add(above, row[i]);
            }
        }
        tail
    }
    /// log P(z, C ≤ i | B) for slots `0..slots` (slot i is EMPTY), by prefix log-sum-exp over C.
    pub fn log_empty_roots(&self, slots: usize) -> Vec<Vec<f64>> {
        let mut tail = vec![vec![f64::NEG_INFINITY; self.log_probability.len()]; slots];
        for (z, row) in self.log_probability.iter().enumerate() {
            let mut below = f64::NEG_INFINITY; // log Σ_{C ≤ i}
            for (i, cell) in tail.iter_mut().enumerate() {
                below = log_add(below, row.get(i).copied().unwrap_or(f64::NEG_INFINITY));
                cell[z] = below;
            }
        }
        tail
    }
    /// ω_i(z) = P(z, C > i | B): the root weight of slot i being positive.
    pub fn positive_roots(&self, slots: usize) -> Vec<Vec<f64>> { exp_rows(self.log_positive_roots(slots)) }
    /// P(z, C ≤ i | B): the root weight of slot i being EMPTY.
    pub fn empty_roots(&self, slots: usize) -> Vec<Vec<f64>> { exp_rows(self.log_empty_roots(slots)) }
    /// Draw (z, C) by inverse CDF in (z-major, C-minor) order. `uniform` in [0, 1).
    pub fn draw(&self, uniform: f64) -> Option<(usize, usize)> {
        let mut remaining = uniform;
        let mut last = None;
        for (z, row) in self.log_probability.iter().enumerate() {
            for (count, &log_p) in row.iter().enumerate() {
                if log_p == f64::NEG_INFINITY { continue; }
                last = Some((z, count));
                remaining -= log_p.exp();
                if remaining < 0.0 { return last; }
            }
        }
        last // cumulative roundoff only; None when the event has no mass
    }
}

/// Gradient of -log P(B | s) with respect to every count-node input, from the
/// responsibilities of B and of the unconstrained law (no sampled target enters).
#[derive(Debug, Clone, PartialEq)]
pub struct CountGradient {
    pub root: Vec<f64>,
    pub kappa: Vec<Vec<f64>>,
    pub count_evidence: Vec<f64>,
    pub positive: Vec<Vec<f64>>,
    pub empty: Vec<Vec<f64>>,
    pub prefix: Vec<Vec<f64>>,
}

impl CountInputs {
    pub fn event_gradient(&self, event: &CountEvent) -> CountGradient {
        let observed = self.posterior(event);
        let all = self.posterior(&CountEvent::unconstrained(self.capacity()));
        let (roots, support, materialised, gold) = (self.roots(), self.count_evidence.len(), self.materialised(), event.prefix.len());
        let (observed_probability, all_probability) = (observed.probability(), all.probability());
        let difference: Vec<Vec<f64>> = (0..roots).map(|z| (0..support)
            .map(|c| all_probability[z][c] - observed_probability[z][c]).collect()).collect();
        // Both tails come from their own log-sum-exp, never as the root marginal minus the other.
        let (observed_positive, all_positive) = (observed.positive_roots(materialised), all.positive_roots(materialised));
        let (observed_empty, all_empty) = (observed.empty_roots(materialised), all.empty_roots(materialised));
        let positive = (0..materialised).map(|i| (0..roots).map(|z|
            all_positive[i][z] - if i < gold { 0.0 } else { observed_positive[i][z] }).collect()).collect();
        let empty = (0..materialised).map(|i| (0..roots).map(|z| all_empty[i][z] - observed_empty[i][z]).collect()).collect();
        // A gold slot is positive for every feasible C, so its factor enters with P(z | B).
        let (observed_roots, all_roots) = (observed.roots(), all.roots());
        let prefix = (0..gold).map(|_| (0..roots).map(|z| -observed_roots[z]).collect()).collect();
        CountGradient {
            root: (0..roots).map(|z| all_roots[z] - observed_roots[z]).collect(),
            count_evidence: (0..support).map(|c| (0..roots).map(|z| difference[z][c]).sum()).collect(),
            kappa: difference, positive, empty, prefix,
        }
    }
}

#[cfg(test)]
#[path = "count_node_tests.rs"]
mod tests;

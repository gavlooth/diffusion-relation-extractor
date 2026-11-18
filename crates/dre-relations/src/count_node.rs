//! Count node at the document root (H049, docs/true_soft_diffusion_design.md §23).
//!
//! P(X | s) ∝ Σ_z π(z) κ_z(C) L_c(C) Π_{i<C} p⁺_i(x_i | z) L_i(x_i) Π_{C≤i<M} L_i(EMPTY).
//! Slot i's positive leaf is its Codpula chain conditioned on R ≠ EMPTY. The caller supplies,
//! per materialised slot and root, `positive` = log Σ_{x≠EMPTY} p⁺_i(x|z) L_i(x) and
//! `empty` = log L_i(EMPTY) on one common per-slot scale (the per-slot offset is the same in
//! every (z, C) term and cancels). Unmaterialised slots (i ≥ M) contribute one.
//!
//! Everything here is host f64: one document costs O(Z (M + Q)).
use crate::count_field::log_sum_exp;

/// One document's count-node inputs. Slot vectors are in logical (prefix) order.
#[derive(Debug, Clone, PartialEq)]
pub struct CountInputs {
    /// log π(z), normalised over roots.
    pub root: Vec<f64>,
    /// log κ_z(C), `[Z][Q+1]`, normalised over C for every root.
    pub kappa: Vec<Vec<f64>>,
    /// log L_c(C) from the count state, `[Q+1]`.
    pub count_evidence: Vec<f64>,
    /// `[M][Z]` positive masses of materialised slots.
    pub positive: Vec<Vec<f64>>,
    /// `[M][Z]` EMPTY masses of materialised slots.
    pub empty: Vec<Vec<f64>>,
}

/// An observed event: C in `min..=max`, and the first `prefix.len()` slots restricted to
/// the matched gold alternatives. `prefix[i][z]` replaces slot i's positive factor: the
/// event mass with evidence when i < M, the bare leaf probability of the event when i ≥ M.
#[derive(Debug, Clone, PartialEq)]
pub struct CountEvent { pub min: usize, pub max: usize, pub prefix: Vec<Vec<f64>> }
impl CountEvent {
    pub fn unconstrained(capacity: usize) -> Self { Self { min: 0, max: capacity, prefix: Vec::new() } }
}

/// Normalised joint law over (z, C) for one event, with its log normaliser.
#[derive(Debug, Clone, PartialEq)]
pub struct CountPosterior { pub log_mass: f64, pub probability: Vec<Vec<f64>> }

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
        Ok(())
    }
    /// log w(z, C) under `event`; -infinity outside it. `[Z][Q+1]`.
    pub fn log_weights(&self, event: &CountEvent) -> Vec<Vec<f64>> {
        let (capacity, materialised, gold) = (self.capacity(), self.materialised(), event.prefix.len());
        (0..self.roots()).map(|z| {
            // prefix[k] = Σ_{i<k} slot factor; empty_suffix[k] = Σ_{k≤i<M} EMPTY factor.
            let mut prefix = vec![0.0; capacity + 2];
            for i in 0..=capacity {
                let factor = if i < gold { event.prefix[i][z] } else if i < materialised { self.positive[i][z] } else { 0.0 };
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
        let probability = weights.iter().map(|row| row.iter().map(|w|
            if log_mass == f64::NEG_INFINITY { 0.0 } else { (w - log_mass).exp() }).collect()).collect();
        CountPosterior { log_mass, probability }
    }
    /// log P(B | s) = log mass(B) - log mass(all).
    pub fn event_log_probability(&self, event: &CountEvent) -> f64 {
        self.posterior(event).log_mass - self.posterior(&CountEvent::unconstrained(self.capacity())).log_mass
    }
}

impl CountPosterior {
    /// Root marginal P(z | B).
    pub fn roots(&self) -> Vec<f64> { self.probability.iter().map(|row| row.iter().sum()).collect() }
    /// Count marginal P(C | B).
    pub fn counts(&self) -> Vec<f64> {
        (0..self.probability[0].len()).map(|c| self.probability.iter().map(|row| row[c]).sum()).collect()
    }
    /// ω_i(z) = P(z, C > i | B) for slots `0..slots`: the root weight of slot i being positive.
    pub fn positive_roots(&self, slots: usize) -> Vec<Vec<f64>> {
        let roots = self.probability.len();
        let mut tail = vec![vec![0.0; roots]; slots];
        for (z, row) in self.probability.iter().enumerate() {
            let mut above = 0.0; // Σ_{C > i}
            for i in (0..row.len()).rev() {
                if i < slots { tail[i][z] = above; }
                above += row[i];
            }
        }
        tail
    }
    /// Draw (z, C) by inverse CDF in (z-major, C-minor) order. `uniform` in [0, 1).
    pub fn draw(&self, uniform: f64) -> Option<(usize, usize)> {
        let mut remaining = uniform;
        let mut last = None;
        for (z, row) in self.probability.iter().enumerate() {
            for (count, &p) in row.iter().enumerate() {
                if p <= 0.0 { continue; }
                last = Some((z, count));
                remaining -= p;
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
        let difference: Vec<Vec<f64>> = (0..roots).map(|z| (0..support)
            .map(|c| all.probability[z][c] - observed.probability[z][c]).collect()).collect();
        let tail = |posterior: &CountPosterior, slots: usize| posterior.positive_roots(slots);
        let (observed_tail, all_tail) = (tail(&observed, materialised.max(gold)), tail(&all, materialised.max(gold)));
        let positive = (0..materialised).map(|i| (0..roots).map(|z|
            all_tail[i][z] - if i < gold { 0.0 } else { observed_tail[i][z] }).collect()).collect();
        // EMPTY at slot i iff C <= i: P(z, C <= i) = P(z) - ω_i(z).
        let (observed_roots, all_roots) = (observed.roots(), all.roots());
        let empty = (0..materialised).map(|i| (0..roots).map(|z|
            (all_roots[z] - all_tail[i][z]) - (observed_roots[z] - observed_tail[i][z])).collect()).collect();
        // A gold slot is positive for every feasible C, so its factor enters with P(z | B).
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

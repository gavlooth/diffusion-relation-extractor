//! The output set by expected-F1 maximisation over the pooled final samples (owner rule of
//! 2026-11-19; Dembczyński, Waegeman, Cheng, Hüllermeier, "An Exact Algorithm for F-Measure
//! Maximization", NeurIPS 2011, Algorithm 1, "GFM").
//!
//! Each trajectory supplies a document size `s` and candidates. The probability of a candidate
//! in that document is shrunk by its support under the draw's normalized circuit law at the drawn slot. The rest of
//! that fact's mass is assigned to an alternate fact outside the candidate list at the same
//! size. The sampled size and empty mass stay exact. For an output h of size k ≥ 1,
//!   E[F1(h)] = 2 Σ_{i∈h} Σ_s p_is / (s + k),   p_is = P(i ∈ Y, |Y| = s),
//! and E[F1(∅)] = P(Y = ∅) (F1(∅, ∅) = 1). For each k the best h of size k is the top k of the
//! column f_·k = Σ_s p_·s / (s + k) (paper Eq.(6)–(8)). Only legal facts may be output.
//! The largest sampled document supplies the maximum output size. Four disjoint documents
//! of equal size would otherwise make every proposed fact improve expected F1, however low
//! its common probability. The maximum uses circuit draws and adds no tuned size.
//!
//! Ranking m facts for each size through s_max takes O(s_max · m · (s_max + log m)) work.

/// The chosen output (fact indices, ascending) and its expected F1 under the readout law.
#[derive(Debug,Clone,PartialEq)]
pub(super) struct Decision {pub chosen:Vec<usize>,pub expected_f1:f64}

/// Readout weights by candidate and sampled set size, with a separate exact sampled EMPTY mass.
#[derive(Debug,Clone,PartialEq)]
pub(super) struct SizeJoint {
    pub joint: Vec<Vec<f64>>,
    pub empty: f64,
    pub max_output_size: usize,
}

impl SizeJoint {
    /// Shrink each empirical inclusion contribution by its per-slot circuit probability.
    /// Restrict the decision to list sizes reached by the circuit draws.
    pub(super) fn from_scored_samples(samples: &[Vec<(usize, f32)>], facts: usize) -> Self {
        let largest = samples.iter().map(Vec::len).max().unwrap_or(0);
        let weight = 1.0 / samples.len().max(1) as f64;
        let mut joint = vec![vec![0.0; largest + 1]; facts];
        let mut empty = 0.0;
        for sample in samples {
            if sample.is_empty() {
                empty += weight;
            }
            for &(fact, probability) in sample {
                joint[fact][sample.len()] += weight * f64::from(probability);
            }
        }
        Self { joint, empty, max_output_size: largest }
    }

    /// Unrestricted empirical law for comparing GFM with brute force.
    #[cfg(test)]
    pub(super) fn from_samples(samples:&[Vec<usize>],facts:usize)->Self {
        let largest=samples.iter().map(Vec::len).max().unwrap_or(0);
        let mut joint=vec![vec![0.0;largest+1];facts];
        let weight=1.0/samples.len().max(1) as f64;
        let mut empty=0.0;
        for sample in samples {
            if sample.is_empty() {empty+=weight;}
            for &fact in sample {joint[fact][sample.len()]+=weight;}
        }
        Self {joint,empty,max_output_size:facts}
    }
    /// P(i ∈ Y) under the readout law.
    pub(super) fn probability(&self,fact:usize)->f64 {self.joint[fact].iter().sum()}
    /// Equal expected-F1 contributions prefer a higher marginal, then canonical fact order.
    pub(super) fn tie_ranks(&self)->Vec<usize> {
        let mut order=self.joint.iter().enumerate().map(|(i,row)|(i,row.iter().sum::<f64>())).collect::<Vec<_>>();
        order.sort_by(|(a,p),(b,q)|q.total_cmp(p).then(a.cmp(b)));
        let mut ranks=vec![0;order.len()];
        for (rank,(fact,_)) in order.into_iter().enumerate() {ranks[fact]=rank;}
        ranks
    }
    /// f_ik = Σ_s p_is / (s + k), k ≥ 1.
    pub(super) fn column(&self,fact:usize,size:usize)->f64 {
        self.joint[fact].iter().enumerate().skip(1).map(|(s,p)|p/(s+size) as f64).sum()
    }
    /// E[F1(h)] of an arbitrary output h (distinct indices); the tests' check of the decision.
    #[cfg(test)]
    pub(super) fn expected_f1(&self,output:&[usize])->f64 {
        if output.is_empty() {return self.empty;}
        2.0*output.iter().map(|&fact|self.column(fact,output.len())).sum::<f64>()
    }
}

/// GFM restricted to the facts in `allowed` and sizes supported by the readout law.
/// An exact utility tie keeps the smaller output.
pub(super) fn decide(law:&SizeJoint,allowed:&[bool])->Decision {
    // A fact no sample holds has f_ik = 0 for every k: it never raises E[F1], so it is never chosen.
    let pool=(0..law.joint.len()).filter(|&fact|allowed[fact]&&law.probability(fact)>0.0).collect::<Vec<_>>();
    let ranks=law.tie_ranks();
    let mut best=Decision {chosen:Vec::new(),expected_f1:law.empty};
    let mut column=Vec::with_capacity(pool.len());
    for size in 1..=pool.len().min(law.max_output_size) {
        column.clear();
        column.extend(pool.iter().map(|&fact|(law.column(fact,size),fact)));
        column.sort_by(|a,b|b.0.total_cmp(&a.0).then(ranks[a.1].cmp(&ranks[b.1])));
        let value=2.0*column[..size].iter().map(|(f,_)|f).sum::<f64>();
        if value>best.expected_f1 {
            let mut chosen=column[..size].iter().map(|&(_,fact)|fact).collect::<Vec<_>>();
            chosen.sort_unstable();
            best=Decision {chosen,expected_f1:value};
        }
    }
    best
}

#[cfg(test)]
#[path="decision_tests.rs"]
mod tests;

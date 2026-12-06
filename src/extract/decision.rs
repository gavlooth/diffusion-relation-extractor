//! The output set by exact expected-F1 maximisation over the pooled final samples (owner rule of
//! 2026-11-19; Dembczyński, Waegeman, Cheng, Hüllermeier, "An Exact Algorithm for F-Measure
//! Maximization", NeurIPS 2011, Algorithm 1, "GFM").
//!
//! The law is the empirical law of the R trajectories' final documents: Y = X_r with probability
//! 1/R, X_r the set of distinct canonical facts of trajectory r. For an output h of size k ≥ 1,
//!   E[F1(h)] = 2 Σ_{i∈h} Σ_s p_is / (s + k),   p_is = P(i ∈ Y, |Y| = s),
//! and E[F1(∅)] = P(Y = ∅) (F1(∅, ∅) = 1). For each k the best h of size k is the top k of the
//! column f_·k = Σ_s p_·s / (s + k) (paper Eq.(6)–(8)); the best k is chosen among k = 0..m.
//! Exact for any joint law, so no independence between facts is assumed. `s` counts every fact of
//! a sample, also facts the output may not hold; only facts in `allowed` may be output.
//!
//! The cost is O(m · m · s_max) for m pooled facts: small next to one network pass.

/// The chosen output (fact indices, ascending) and its expected F1 under the empirical law.
#[derive(Debug,Clone,PartialEq)]
pub(super) struct Decision {pub chosen:Vec<usize>,pub expected_f1:f64}

/// The GFM input counted from the samples: `joint[i][s]` = P(fact i ∈ Y, |Y| = s), `empty` = P(Y = ∅).
#[derive(Debug,Clone,PartialEq)]
pub(super) struct SizeJoint {pub joint:Vec<Vec<f64>>,pub empty:f64}

impl SizeJoint {
    /// `samples[r]` holds trajectory r's distinct fact indices, each below `facts`.
    pub(super) fn from_samples(samples:&[Vec<usize>],facts:usize)->Self {
        let largest=samples.iter().map(Vec::len).max().unwrap_or(0);
        let mut joint=vec![vec![0.0;largest+1];facts];
        let weight=1.0/samples.len().max(1) as f64;
        let mut empty=0.0;
        for sample in samples {
            if sample.is_empty() {empty+=weight;}
            for &fact in sample {joint[fact][sample.len()]+=weight;}
        }
        Self {joint,empty}
    }
    /// P(i ∈ Y): the fact's trajectory frequency.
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

/// GFM restricted to the facts in `allowed`; an exact utility tie keeps the smaller output.
// Simplification X15 (paper rule/task adaptation): GFM is exact for the finite empirical trajectory law, not an analytic integration over the model's full document distribution.
pub(super) fn decide(law:&SizeJoint,allowed:&[bool])->Decision {
    // A fact no sample holds has f_ik = 0 for every k: it never raises E[F1], so it is never chosen.
    let pool=(0..law.joint.len()).filter(|&fact|allowed[fact]&&law.probability(fact)>0.0).collect::<Vec<_>>();
    let ranks=law.tie_ranks();
    let mut best=Decision {chosen:Vec::new(),expected_f1:law.empty};
    let mut column=Vec::with_capacity(pool.len());
    for size in 1..=pool.len() {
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

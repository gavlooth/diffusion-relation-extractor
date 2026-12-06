//! The output set by expected-F1 maximisation over the pooled final samples (owner rule of
//! 2026-11-19; Dembczyński, Waegeman, Cheng, Hüllermeier, "An Exact Algorithm for F-Measure
//! Maximization", NeurIPS 2011, Algorithm 1, "GFM").
//!
//! Each trajectory supplies a document size `s` and candidates. The probability of a candidate
//! in that document is shrunk by its untempered circuit support at the drawn slot. The rest of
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

use dre_relations::{
    chain_circuit::{CHAIN_FIELDS, ChainCall, ChainEvidence, FieldEvidence, RELATION, SlotQuery},
    field_state::FieldReference,
};

/// Untempered exact canonical tuple mass at the draw's own slot under the draw's condition.
/// Each requested document's queries share the same chain messages. The condition keeps
/// supplied pairs and all other slots, and each hidden endpoint is restricted to every
/// token-byte alias of the sampled raw boundary.
pub(super) fn score_draws(
    call: &ChainCall,
    evidence: &[ChainEvidence],
    draws: &[(usize, &[[usize; CHAIN_FIELDS]])],
    reference: &FieldReference,
    no_relation: usize,
) -> Result<Vec<(usize, Vec<f32>)>, String> {
    let queries_per_row = reference.positions().dims()[1];
    let mut scores = Vec::with_capacity(draws.len());
    for &(d, values) in draws {
        let document = call.documents().get(d).ok_or("draw scores address no chain document")?;
        let condition = evidence.get(d).ok_or("draw scores lack the sampled condition")?;
        if values.len() != document.slots.len() || values.len() != condition.fields.len() {
            return Err("draw scores differ from the sampled slots".into());
        }
        let mut probabilities = vec![0.0; values.len()];
        let mut queries = Vec::new();
        for (slot, (value, fields)) in values.iter().zip(&condition.fields).enumerate() {
            let owner = document.row * queries_per_row + document.slots[slot];
            let boundaries = reference.boundaries(owner);
            if value[RELATION] == no_relation || value[1..].iter().any(|&v| v >= boundaries.len())
                || value[1] >= value[2] || value[3] >= value[4] {
                continue;
            }
            let event = std::array::from_fn(|field| {
                let fixed = &fields[field];
                if field == RELATION {
                    let relation = value[field];
                    let allowed = match fixed {
                        FieldEvidence::Hidden => true,
                        FieldEvidence::Values(labels) => labels.contains(&relation),
                        FieldEvidence::EndpointValues(_) => false,
                    };
                    FieldEvidence::Values(allowed.then_some(relation).into_iter().collect())
                } else {
                    let points = reference.aliases(owner, value[field]).iter().copied().filter(|point| {
                        match fixed {
                            FieldEvidence::Hidden => true,
                            FieldEvidence::Values(tokens) => tokens.contains(&point.token),
                            FieldEvidence::EndpointValues(points) => points.contains(point),
                        }
                    }).collect();
                    FieldEvidence::EndpointValues(points)
                }
            });
            if &event == fields {
                probabilities[slot] = 1.0;
            } else {
                queries.push(SlotQuery { slot, evidence: event, condition: fields.clone() });
            }
        }
        if !queries.is_empty() {
            let scored = call.documents_subset(&[d]).untempered()
                .slot_queries(std::slice::from_ref(condition), 0, &queries, &[]);
            let total = scored.log_condition[0];
            let events = scored.log_evidence;
            if !total.is_finite() {
                return Err("the draw's untempered condition has zero or invalid mass".into());
            }
            for (query, event) in queries.into_iter().zip(events) {
                let log_probability = event - total;
                let rounding = f64::from(f32::EPSILON) * (1.0 + event.abs().max(total.abs()))
                    * (values.len() * CHAIN_FIELDS) as f64;
                if event == f64::INFINITY || log_probability.is_nan() || log_probability > rounding {
                    return Err(format!("invalid untempered fact probability at slot {}", query.slot));
                }
                probabilities[query.slot] = log_probability.min(0.0).exp() as f32;
            }
        }
        scores.push((d, probabilities));
    }
    Ok(scores)
}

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

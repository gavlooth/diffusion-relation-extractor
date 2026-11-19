//! Output size by expected F1 (design §24.3).
//!
//! The candidates are ranked by their trajectory-mean inclusion probability p_1 ≥ p_2 ≥ … and the
//! decision outputs the top k, with the k ≥ 0 that maximises the expected F1 of the output under
//! the model:
//!   E[F1(S)] = P(C = 0)                                       for S = ∅,
//!   E[F1(S)] = Σ_{c≥1} 2 Σ_{g∈S} P(g ∈ X, C = c) / (|S| + c)   otherwise,
//! with C the count node's count and both laws averaged over the trajectories.
//!
//! Derivation and its one assumption: the true facts T of the document are its positive slots,
//! so |T| = C (no fact on two slots, every positive slot a valid fact). Then
//! F1(S, T) = 2|S ∩ T| / (|S| + C) has a fixed denominator given C, and its expectation is linear
//! in the indicators [g ∈ X]: no independence between facts is needed and none is assumed. An
//! empty output scores 1 against an empty document and 0 otherwise; a fact of a non-empty output
//! scores nothing in an empty document (P(g ∈ X, C = 0) = 0). Where slots repeat a fact or hold an
//! invalid one, |T| < C and the expression is a lower bound on the model's expected F1 of every
//! non-empty output (the denominator is too large); it favours slightly larger outputs then.
//!
//! The cost is O(candidates × counts). The rule maximises F1; a precision-weighted goal would give
//! a higher effective cut-off and is not implemented.

/// The chosen output size and its expected F1.
#[derive(Debug,Clone,Copy,PartialEq)]
pub(super) struct Decision {pub size:usize,pub expected_f1:f64}

/// E[F1] of the top k of `ranked` for k = 0..=len: `ranked[j]` holds P(g ∈ X, C = c) by c of the
/// j-th fact in output order, `count` holds P(C = c); counts beyond a vector's end carry zero.
pub(super) fn expected_f1_by_size(count:&[f64],ranked:&[&[f64]])->Vec<f64> {
    let mut inside=vec![0.0;count.len()];
    let mut values=Vec::with_capacity(ranked.len()+1);
    values.push(count.first().copied().unwrap_or(0.0));
    for (index,joint) in ranked.iter().enumerate() {
        for (total,value) in inside.iter_mut().zip(joint.iter()) {*total+=value;}
        let size=index+1;
        values.push(2.0*inside.iter().enumerate().skip(1).map(|(c,total)|total/(size+c) as f64).sum::<f64>());
    }
    values
}

/// The size k of the top-k of `ranked` with the largest expected F1; a tie keeps the smaller output.
pub(super) fn decide(count:&[f64],ranked:&[&[f64]])->Decision {
    expected_f1_by_size(count,ranked).into_iter().enumerate().fold(Decision{size:0,expected_f1:f64::NEG_INFINITY},
        |best,(size,value)|if value>best.expected_f1 {Decision{size,expected_f1:value}} else {best})
}

#[cfg(test)]
#[path="decision_tests.rs"]
mod tests;

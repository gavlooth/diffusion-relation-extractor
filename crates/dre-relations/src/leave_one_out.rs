//! Exact leave-one-out conditionals of revealed fields (docs/soft_masked_diffusion_design.md
//! §B4 step 4; S2 App. D.1 Eq.(15)).
use super::*;

impl TripletStep {
    /// log P(v_f | every other revealed and supplied field, soft masks) under this call's
    /// circuit and count node, for every predicted reveal of `state`; `None` for hidden and
    /// supplied fields and padding. Call it on the plain step of `state` (not a count view);
    /// `kappa[row][document]` is the count network's log κ_z(C), `[Z][Q+1]`.
    pub fn leave_one_out_log_probabilities(&self,state:&MaskedState,reference:&FieldReference,logical_ids:&[usize],
        kappa:&[Vec<Vec<Vec<f64>>>])->Result<Vec<[Option<f64>;5]>,String> {
        let _=(state,reference,logical_ids,kappa);
        todo!("WP2 leave-one-out")
    }
}

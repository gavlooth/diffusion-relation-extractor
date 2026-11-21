//! State copying of the circuit (plan §B4): each stored state z becomes the copies z·f, …,
//! z·f + f − 1, with ρ′ = ρ/f per copy and W′[(z,a),(z′,b)] = W[z,z′]/f. Copies are exchangeable
//! and their mass sums back, so the copied chain has the stored law exactly (T9); with the copies
//! of a state contiguous, a gate group of width 2f holds the copies of one stored group of width
//! 2, so the stored gate grid keeps its meaning.

/// log ρ `[S]` → `[S·f]`.
pub(crate) fn split_initial(log:&[f64],copies:usize)->Vec<f64> {
    let shift=(copies as f64).ln();
    log.iter().flat_map(|&value|std::iter::repeat_n(value-shift,copies)).collect()
}

/// log W `[S,S]` (row-major) → `[S·f,S·f]`.
pub(crate) fn split_transition(log:&[f64],states:usize,copies:usize)->Vec<f64> {
    let shift=(copies as f64).ln();
    let mut out=Vec::with_capacity(log.len()*copies*copies);
    for row in log.chunks(states) {
        let widened=row.iter().flat_map(|&value|std::iter::repeat_n(value-shift,copies)).collect::<Vec<_>>();
        for _ in 0..copies {out.extend_from_slice(&widened);}
    }
    out
}

/// Standard deviations measured by `copy_noise_moves_the_stored_slot_law` (review item 8).
#[cfg(test)]
pub(crate) const COPY_NOISE_SWEEP:[f64;5]=[2e-4,2e-3,5e-3,0.01,0.02];
/// Std of each copy's own Normal noise on its projection column (plan §B4, review item 8):
/// copies with equal columns get equal flows and gradients forever. Rule: the largest σ of
/// `COPY_NOISE_SWEEP` whose change of the stored slot law (mean KL per fact) stays below the
/// spread of −log P(gold) per fact across documents, measured on start-7992's stored chain: all
/// five pass (0.02: KL 9.5e-4 nats against a spread of 0.205), and at 0.02 two copies of a state
/// differ by 0.97 of a column's rms.
pub(crate) const COPY_NOISE_STD:f64=0.02;

/// A leaf projection `[H,S]` (row-major) → `[H,S·f]`: each copy's column is the stored column plus
/// `noise` `[H,S·f]`, its own draw, which breaks the copies' symmetry.
pub(crate) fn split_projection(weight:&[f64],states:usize,copies:usize,noise:&[f64])->Vec<f64> {
    weight.chunks(states).zip(noise.chunks(states*copies)).flat_map(|(row,noise)|
        row.iter().flat_map(move |&value|std::iter::repeat_n(value,copies)).zip(noise).map(|(value,noise)|value+noise)).collect()
}

#[cfg(test)]
#[path="state_copy_tests.rs"]
mod tests;

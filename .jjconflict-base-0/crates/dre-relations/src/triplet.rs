//! Whole-triplet host state, positive feedback evidence and fixed-work remasking.
//!
//! Tuple IDs, matching, top-k and mask sets are discrete. Persistent probabilities
//! are detached rollout data; attached gold likelihood and neural SLERP belong in
//! the denoiser. No helper here turns a retained list into a legal output domain.
use serde::{Deserialize, Serialize};

/// A nonempty half-open interval into one immutable document's UTF-8 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RawSpan { pub start: usize, pub end: usize }
impl RawSpan {
    pub fn new(source: &str, start: usize, end: usize) -> Result<Self, String> {
        let span = Self { start, end };
        span.check(source)?;
        Ok(span)
    }
    pub fn check(self, source: &str) -> Result<(), String> {
        if self.start >= self.end || source.get(self.start..self.end).is_none() {
            return Err(format!("invalid nonempty UTF-8 source span [{},{})", self.start, self.end));
        }
        Ok(())
    }
}

/// EMPTY is R=NO_RELATION with endpoints integrated out, not a fake NONE fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TripletValue {
    Empty,
    Fact { subject: RawSpan, relation: usize, object: RawSpan },
}

/// Probability is the complete raw-tuple event mass, not draw frequency or a
/// latent-path probability. Token/byte coordinates are canonical addressing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TripletCandidate {
    pub value: TripletValue,
    pub tokens: [usize; 4],
    pub byte_offsets: [usize; 4],
    pub probability: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TripletFeedback {
    pub candidates: Vec<TripletCandidate>,
    pub weights: Vec<f64>,
    pub retained_mass: f64,
    /// Entropy conditional on this retained list; NOT full tuple entropy.
    pub entropy: f64,
}
impl TripletFeedback {
    /// Deterministic top-k among supplied exact joint draws. Repeated values are
    /// one event: never sum their probability once per draw. Small differences
    /// between rescored copies select their maximum, then canonical coordinates.
    pub fn from_candidates(samples: &[TripletCandidate], k: usize) -> Result<Self, String> {
        if k == 0 { return Err("triplet feedback width must be positive".into()); }
        let mut candidates = Vec::with_capacity(samples.len());
        for &sample in samples {
            if !sample.probability.is_finite() || !(0.0..=1.0).contains(&sample.probability) {
                return Err("triplet probability must be finite and in [0,1]".into());
            }
            if let TripletValue::Fact { subject, object, .. } = sample.value {
                if subject.start >= subject.end || object.start >= object.end {
                    return Err("feedback facts require nonempty raw spans".into());
                }
            }
            if sample.probability == 0.0 { continue; }
            candidates.push(if sample.value == TripletValue::Empty {
                TripletCandidate { tokens: [0; 4], byte_offsets: [0; 4], ..sample }
            } else { sample });
        }
        candidates.sort_by(|a, b| a.value.cmp(&b.value)
            .then_with(|| b.probability.total_cmp(&a.probability))
            .then(a.tokens.cmp(&b.tokens)).then(a.byte_offsets.cmp(&b.byte_offsets)));
        candidates.dedup_by(|a, b| a.value == b.value);
        let all_mass: f64 = candidates.iter().map(|candidate| candidate.probability).sum();
        if all_mass > 1.0 + 1e-5 { return Err("distinct tuple-event probabilities exceed one".into()); }
        candidates.sort_by(|a, b| b.probability.total_cmp(&a.probability).then(a.value.cmp(&b.value)));
        candidates.truncate(k);
        let mass: f64 = candidates.iter().map(|candidate| candidate.probability).sum();
        let weights: Vec<_> = candidates.iter().map(|candidate| candidate.probability / mass).collect();
        let entropy = weights.iter().map(|&weight| -weight * weight.ln()).sum();
        Ok(Self { candidates, weights, retained_mass: mass.min(1.0), entropy })
    }

    /// Log L for R, SS, SE, OS, OE. `token_values` INCLUDES the final NONE value.
    /// EMPTY contributes R only. Unlisted legal values retain epsilon likelihood;
    /// field/domain masking remains the caller's immutable source/schema mask.
    pub fn soft_log_evidence(&self, relations: usize, token_values: usize,
        no_relation: usize, epsilon: f64) -> Result<[Vec<f32>; 5], String> {
        if relations == 0 || token_values == 0 || no_relation >= relations
            || !epsilon.is_finite() || epsilon <= 0.0 || epsilon > 1.0 {
            return Err("invalid triplet evidence dimensions or likelihood floor".into());
        }
        for candidate in &self.candidates {
            if !candidate.probability.is_finite() || candidate.probability <= 0.0 {
                return Err("retained tuple probabilities must be positive and finite".into());
            }
            if let TripletValue::Fact { relation, .. } = candidate.value {
                if relation >= relations || relation == no_relation
                    || candidate.tokens.iter().any(|&token| token >= token_values - 1) {
                    return Err("positive feedback tuple is outside relation/source support".into());
                }
            }
        }
        let mut result = std::array::from_fn(|field| vec![0.0; if field == 0 { relations } else { token_values }]);
        let mut masses: Vec<(usize, f64)> = Vec::with_capacity(self.candidates.len());
        for (field, likelihood) in result.iter_mut().enumerate() {
            masses.clear();
            for candidate in &self.candidates {
                let value = match candidate.value {
                    TripletValue::Empty if field == 0 => no_relation,
                    TripletValue::Empty => continue,
                    TripletValue::Fact { relation, .. } if field == 0 => relation,
                    TripletValue::Fact { .. } => candidate.tokens[field - 1],
                };
                if let Some((_, mass)) = masses.iter_mut().find(|(index, _)| *index == value) {
                    *mass += candidate.probability;
                } else { masses.push((value, candidate.probability)); }
            }
            let maximum = masses.iter().map(|(_, mass)| *mass).fold(0.0, f64::max);
            if maximum == 0.0 { continue; }
            likelihood.fill(epsilon.ln() as f32);
            for &(value, mass) in &masses {
                likelihood[value] = (epsilon + (1.0 - epsilon) * (mass / maximum).min(1.0)).ln() as f32;
            }
        }
        Ok(result)
    }
}

/// Host/reference spherical interpolation. Interpolate norms separately from
/// directions; the tensor implementation must retain embedding/confidence grads.
/// The identity fixes the otherwise ambiguous antipodal great-circle direction.
pub fn slerp(left: &[f32], right: &[f32], fraction: f64, identity: u64) -> Result<Vec<f32>, String> {
    if left.is_empty() || left.len() != right.len() || !fraction.is_finite()
        || !(0.0..=1.0).contains(&fraction) || left.iter().chain(right).any(|x| !x.is_finite()) {
        return Err("SLERP requires equal nonempty finite vectors and a fraction in [0,1]".into());
    }
    if fraction == 0.0 { return Ok(left.to_vec()); }
    if fraction == 1.0 { return Ok(right.to_vec()); }
    let norm = |values: &[f32]| values.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    let a = norm(left); let b = norm(right);
    if a == 0.0 || b == 0.0 {
        let (values, weight) = if a == 0.0 { (right, fraction) } else { (left, 1.0 - fraction) };
        return Ok(values.iter().map(|&value| (f64::from(value) * weight) as f32).collect());
    }
    let cosine = left.iter().zip(right).map(|(&x, &y)| (f64::from(x) / a) * (f64::from(y) / b))
        .sum::<f64>().clamp(-1.0, 1.0);
    let radius = a * (1.0 - fraction) + b * fraction;
    let mut output = Vec::with_capacity(left.len());
    if cosine > 1.0 - 1e-10 {
        let direction_norm = left.iter().zip(right).map(|(&x, &y)|
            ((1.0 - fraction) * f64::from(x) / a + fraction * f64::from(y) / b).powi(2)).sum::<f64>().sqrt();
        for (&x, &y) in left.iter().zip(right) {
            output.push((radius * ((1.0 - fraction) * f64::from(x) / a + fraction * f64::from(y) / b) / direction_norm) as f32);
        }
    } else {
        let tangent_norm = left.iter().zip(right).map(|(&x, &y)|
            (f64::from(y) / b - cosine * f64::from(x) / a).powi(2)).sum::<f64>().sqrt();
        let axis = if tangent_norm <= 1e-12 {
            if left.len() < 2 { return Err("antipodal SLERP requires at least two dimensions".into()); }
            let start = (identity % left.len() as u64) as usize;
            (0..left.len()).map(|offset| (start + offset) % left.len())
                .min_by(|&i, &j| left[i].abs().total_cmp(&left[j].abs())).unwrap()
        } else { 0 };
        let axis_value = f64::from(left[axis]) / a;
        let orthogonal_norm = (1.0 - axis_value.powi(2)).max(0.0).sqrt();
        let (sin_angle, cos_angle) = (fraction * cosine.acos()).sin_cos();
        let sign = if identity & 1 == 0 { 1.0 } else { -1.0 };
        for (index, (&x, &y)) in left.iter().zip(right).enumerate() {
            let u = f64::from(x) / a;
            let tangent = if tangent_norm > 1e-12 { (f64::from(y) / b - cosine * u) / tangent_norm }
                else { sign * ((if index == axis { 1.0 } else { 0.0 }) - axis_value * u) / orthogonal_norm };
            output.push((radius * (cos_angle * u + sin_angle * tangent)) as f32);
        }
    }
    if output.iter().any(|value| !value.is_finite()) { return Err("SLERP result exceeds finite f32 range".into()); }
    Ok(output)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TripletMatching {
    /// (logical slot, gold triplet), ordered by logical slot.
    pub matches: Vec<(usize, usize)>,
    pub unmatched_gold: Vec<usize>,
    pub unmatched_slots: Vec<usize>,
}
/// Complete-event costs: gold rows × logical-slot columns. Capacity overflow is
/// returned explicitly, never hidden by removing unmatched positives from losses.
pub fn match_triplet_costs(cost: &[Vec<f64>], slots: usize) -> Result<TripletMatching, String> {
    if cost.iter().any(|row| row.len() != slots) { return Err("triplet cost columns must equal slot count".into()); }
    let assignment = hungarian(cost)?;
    let mut result = TripletMatching::default(); let mut used = vec![false; slots];
    for (gold, slot) in assignment.into_iter().enumerate() {
        if let Some(slot) = slot { used[slot] = true; result.matches.push((slot, gold)); }
        else { result.unmatched_gold.push(gold); }
    }
    result.matches.sort_unstable();
    result.unmatched_slots = used.iter().enumerate().filter_map(|(slot, &used)| (!used).then_some(slot)).collect();
    Ok(result)
}

/// Rectangular solver relocated from the previous query training implementation.
/// The smaller side is matched, with stable ascending-index tie breaks.
fn hungarian(cost: &[Vec<f64>]) -> Result<Vec<Option<usize>>, String> {
    let original_rows = cost.len();
    if original_rows == 0 { return Ok(Vec::new()); }
    let original_columns = cost[0].len();
    if cost.iter().any(|row| row.len() != original_columns || row.iter().any(|x| !x.is_finite())) {
        return Err("matching requires a rectangular finite cost matrix".into());
    }
    if original_columns == 0 { return Ok(vec![None; original_rows]); }
    let transposed = original_rows > original_columns;
    let (rows, columns) = if transposed { (original_columns, original_rows) } else { (original_rows, original_columns) };
    let mut u = vec![0.0; rows + 1]; let mut v = vec![0.0; columns + 1];
    let mut p = vec![0usize; columns + 1]; let mut way = vec![0usize; columns + 1];
    let mut minimum = vec![0.0; columns + 1]; let mut used = vec![false; columns + 1];
    for row in 1..=rows {
        p[0] = row; minimum.fill(f64::INFINITY); used.fill(false); let mut column = 0;
        loop {
            used[column] = true; let current = p[column]; let mut delta = f64::INFINITY; let mut next = 0;
            for candidate in 1..=columns {
                if used[candidate] { continue; }
                let value = if transposed { cost[candidate - 1][current - 1] } else { cost[current - 1][candidate - 1] };
                let reduced = value - u[current] - v[candidate];
                if !reduced.is_finite() { return Err("matching cost range exceeds finite arithmetic".into()); }
                if reduced < minimum[candidate] { minimum[candidate] = reduced; way[candidate] = column; }
                if minimum[candidate] < delta { delta = minimum[candidate]; next = candidate; }
            }
            for candidate in 0..=columns {
                if used[candidate] { u[p[candidate]] += delta; v[candidate] -= delta; }
                else { minimum[candidate] -= delta; }
            }
            column = next;
            if p[column] == 0 { break; }
        }
        loop {
            let previous = way[column]; p[column] = p[previous]; column = previous;
            if column == 0 { break; }
        }
    }
    let mut assignment = vec![None; original_rows];
    for column in 1..=columns {
        if p[column] == 0 { continue; }
        if transposed { assignment[column - 1] = Some(p[column] - 1); }
        else { assignment[p[column] - 1] = Some(column - 1); }
    }
    Ok(assignment)
}

/// Number of whole slots remasked at the INPUT of this round. The final
/// post-episode round has zero masks; all other counts round upward.
pub fn remask_count(slots: usize, round: usize, rounds: usize) -> Result<usize, String> {
    if rounds == 0 || round > rounds { return Err("invalid triplet remask round".into()); }
    if round == rounds { return Ok(0); }
    Ok(((slots as f64 * (std::f64::consts::FRAC_PI_2 * round as f64 / rounds as f64).cos()).ceil() as usize).min(slots))
}

fn log_add(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY { return b; }
    if b == f64::NEG_INFINITY { return a; }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}
fn check_uniform(value: f64) -> Result<(), String> {
    if !value.is_finite() || !(0.0..1.0).contains(&value) { return Err("indexed uniform must be finite and in [0,1)".into()); }
    Ok(())
}

/// Exact fixed-cardinality unary Gibbs sampler, with no sixteen-position cap.
/// Minimum-energy offsets preserve combinatorial residuals at large f32 scales.
/// Memory is O(n*r), not an enumerated power set; energies are borrowed.
pub struct UnaryRemask<'a> {
    energies: &'a [f64],
    cardinality: usize,
    minimum: Vec<f64>,
    residual: Vec<f64>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemaskSelection { pub slots: Vec<usize>, pub uniform_branch: bool }
impl<'a> UnaryRemask<'a> {
    pub fn new(energies: &'a [f64], cardinality: usize) -> Result<Self, String> {
        if cardinality > energies.len() || energies.iter().any(|value| !value.is_finite()) {
            return Err("remask energies must be finite and cardinality no larger than eligibility".into());
        }
        let stride = cardinality.checked_add(1).ok_or("remask cardinality overflow")?;
        let entries = energies.len().checked_add(1).and_then(|n| n.checked_mul(stride)).ok_or("remask DP size overflow")?;
        let mut minimum = vec![f64::INFINITY; entries]; let mut residual = vec![f64::NEG_INFINITY; entries];
        minimum[energies.len() * stride] = 0.0; residual[energies.len() * stride] = 0.0;
        for j in (0..energies.len()).rev() {
            minimum[j * stride] = 0.0; residual[j * stride] = 0.0;
            for count in 1..=cardinality.min(energies.len() - j) {
                let without = (j + 1) * stride + count; let with = without - 1;
                let include = energies[j] + minimum[with]; let exclude = minimum[without];
                let offset = include.min(exclude);
                if !offset.is_finite() { return Err("remask energy sum exceeds finite arithmetic".into()); }
                let left = if residual[without] == f64::NEG_INFINITY { f64::NEG_INFINITY }
                    else { residual[without] - (exclude - offset) };
                let right = residual[with] - (include - offset);
                minimum[j * stride + count] = offset;
                residual[j * stride + count] = log_add(left, right);
            }
        }
        Ok(Self { energies, cardinality, minimum, residual })
    }

    pub fn log_partition(&self) -> f64 { self.residual[self.cardinality] - self.minimum[self.cardinality] }

    /// Normalized mixture probability, useful for exact small-domain oracles.
    /// Positions are LOCAL energy indices, not logical slot IDs.
    pub fn log_probability(&self, selected: &[usize], exploration: f64) -> Result<f64, String> {
        self.check_exploration(exploration)?;
        if selected.len() != self.cardinality || selected.windows(2).any(|pair| pair[0] >= pair[1])
            || selected.iter().any(|&index| index >= self.energies.len()) {
            return Err("remask set must be distinct ascending local indices of the declared cardinality".into());
        }
        let energy: f64 = selected.iter().map(|&index| self.energies[index]).sum();
        let gibbs = -(energy - self.minimum[self.cardinality]) - self.residual[self.cardinality];
        let r = self.cardinality.min(self.energies.len() - self.cardinality);
        let log_choose: f64 = (1..=r).map(|i| ((self.energies.len() - r + i) as f64).ln() - (i as f64).ln()).sum();
        let uniform = if exploration == 0.0 { f64::NEG_INFINITY } else { exploration.ln() - log_choose };
        let learned = if exploration == 1.0 { f64::NEG_INFINITY } else { (-exploration).ln_1p() + gibbs };
        Ok(log_add(uniform, learned))
    }

    fn check_exploration(&self, exploration: f64) -> Result<(), String> {
        if !exploration.is_finite() || !(0.0..=1.0).contains(&exploration) {
            return Err("remask exploration probability must be in [0,1]".into());
        }
        Ok(())
    }

    /// Every eligible logical ID receives its OWN indexed variate, even when an
    /// earlier decision is deterministic. No schedule-dependent RNG consumption.
    pub fn sample(&self, eligible: &[usize], mixture_draw: f64, indexed_uniforms: &[f64],
        exploration: f64) -> Result<RemaskSelection, String> {
        self.check_exploration(exploration)?; check_uniform(mixture_draw)?;
        if eligible.len() != self.energies.len() || indexed_uniforms.len() != eligible.len()
            || eligible.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("remask eligibility must be distinct ascending IDs with one energy and variate each".into());
        }
        for &draw in indexed_uniforms { check_uniform(draw)?; }
        let uniform_branch = mixture_draw < exploration;
        let stride = self.cardinality + 1; let mut remaining = self.cardinality;
        let mut slots = Vec::with_capacity(remaining);
        for j in 0..eligible.len() {
            if remaining == 0 { break; }
            if remaining == eligible.len() - j { slots.extend_from_slice(&eligible[j..]); break; }
            let probability = if uniform_branch { remaining as f64 / (eligible.len() - j) as f64 } else {
                let current = j * stride + remaining;
                let suffix = (j + 1) * stride + remaining - 1;
                let difference = self.energies[j] + self.minimum[suffix] - self.minimum[current];
                (self.residual[suffix] - difference - self.residual[current]).exp().min(1.0)
            };
            if indexed_uniforms[j] < probability { slots.push(eligible[j]); remaining -= 1; }
        }
        Ok(RemaskSelection { slots, uniform_branch })
    }
}

/// Branch labels are valid only for actual equal-work interventions from the
/// same state, future count schedule and random identity. None means unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BranchWork {
    pub state_identity: u64,
    pub schedule_identity: u64,
    pub random_identity: u64,
    pub calls: usize,
    pub mask_size: usize,
    pub allocated_query_calls: usize,
}
#[derive(Debug, Clone, Copy)]
pub struct BranchOutcome { pub work: BranchWork, pub known_loss: Option<f64> }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchPreference { Left, Right }
pub fn equal_work_preference(left: BranchOutcome, right: BranchOutcome) -> Result<Option<BranchPreference>, String> {
    if left.work != right.work { return Err("remask ranking requires equal-work branches from the same state and random identity".into()); }
    let (Some(a), Some(b)) = (left.known_loss, right.known_loss) else { return Ok(None); };
    if !a.is_finite() || !b.is_finite() { return Err("known branch losses must be finite".into()); }
    Ok(if a < b { Some(BranchPreference::Left) } else if b < a { Some(BranchPreference::Right) } else { None })
}

/// Replayable 24-bit variate keyed by logical identities, never by padding or
/// iteration order. Channels: document root 0, fields 1..=5, bytes 8..=11,
/// remask mixture 20 and per-slot remask decisions 21.
pub fn indexed_uniform(seed: u64, document_key: u64, round: usize, slot: usize,
    sample: usize, channel: usize) -> f32 {
    fn mix(mut value: u64) -> u64 {
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }
    let mut key = mix(seed ^ 0x747269706c657431);
    for value in [document_key, round as u64, slot as u64, sample as u64, channel as u64] {
        key = mix(key.wrapping_add(0x9e3779b97f4a7c15) ^ mix(value));
    }
    ((key >> 40) as u32) as f32 / 16_777_216.0
}


#[cfg(test)]
#[path = "triplet_tests.rs"]
mod tests;

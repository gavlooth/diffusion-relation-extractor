//! CPU-friendly count pressure and pre-opening target rules for the slot-born head.
//!
//! These routines are the production decision core; neural residual logits are supplied by the
//! denoiser, while the count law itself is normalized over the remaining canvas capacity.

#[derive(Debug, Clone, PartialEq)]
pub struct MissingCountLaw {
    probabilities: Vec<f64>,
}

impl MissingCountLaw {
    /// Condition total-count log masses on `C >= n_hat`, then restrict to the legal canvas support.
    pub fn from_log_masses(
        total_count_log_mass: &[f64],
        n_hat: usize,
        remaining_capacity: usize,
        residual_logits: Option<&[f64]>,
    ) -> Result<Self, String> {
        let available = total_count_log_mass.len().saturating_sub(n_hat);
        let support = available.min(remaining_capacity.saturating_add(1));
        if support == 0 {
            return Err("count prior has no mass on legal support".into());
        }
        if residual_logits.is_some_and(|residual| residual.len() != support) {
            return Err("residual support differs from legal count support".into());
        }
        let mut logits = Vec::with_capacity(support);
        for m in 0..support {
            let prior = total_count_log_mass[n_hat + m];
            if prior.is_nan() || prior == f64::INFINITY {
                return Err("count prior log mass must be finite or negative infinity".into());
            }
            let residual = residual_logits.map_or(0.0, |values| values[m]);
            if !residual.is_finite() {
                return Err("count residual logit must be finite".into());
            }
            logits.push(prior + residual);
        }
        let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !maximum.is_finite() {
            return Err("count prior has no finite mass on legal support".into());
        }
        let mut probabilities: Vec<_> = logits.iter().map(|logit| (logit - maximum).exp()).collect();
        let normalizer: f64 = probabilities.iter().sum();
        if !(normalizer > 0.0) || !normalizer.is_finite() {
            return Err("count law has an invalid normalizer".into());
        }
        for probability in &mut probabilities {
            *probability /= normalizer;
        }
        Ok(Self { probabilities })
    }

    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    pub fn expected_missing(&self) -> f64 {
        self.probabilities.iter().enumerate().map(|(m, &p)| m as f64 * p).sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpeningKind {
    Open,
    Continue,
    NaturalStop,
    Capacity,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpeningDecision {
    pub expected_missing: f64,
    pub expected_f1: f64,
    pub tail_cut: usize,
    pub openings: usize,
    pub next_level: f64,
    pub kind: OpeningKind,
}

fn list_f1(known: usize, list_size: usize, missing: usize) -> f64 {
    let denominator = 2 * known + list_size + missing;
    if denominator == 0 {
        1.0
    } else {
        2.0 * (known + list_size.min(missing)) as f64 / denominator as f64
    }
}

/// H070's label-free transition from the frozen pre-opening state and four keyed count draws.
pub fn opening_decision(
    law: &MissingCountLaw,
    n_hat: usize,
    existing_slots: usize,
    max_slots: usize,
    level: f64,
    four_count_draws: [usize; 4],
    content_change: f64,
) -> Result<OpeningDecision, String> {
    if existing_slots > max_slots || n_hat > existing_slots {
        return Err("occupied estimate or slot count exceeds the canvas".into());
    }
    let remaining = max_slots - existing_slots;
    if law.probabilities.len() != remaining + 1 {
        return Err("count law support differs from remaining canvas".into());
    }
    if !(level > 0.0 && level <= 1.0) || !level.is_finite() {
        return Err("diffusion level must be finite and in (0,1]".into());
    }
    if !content_change.is_finite() || content_change < 0.0 {
        return Err("content change must be finite and nonnegative".into());
    }
    if law.probabilities.iter().any(|p| !p.is_finite() || *p < 0.0)
        || (law.probabilities.iter().sum::<f64>() - 1.0).abs() > 1e-12
    {
        return Err("count law is not normalized".into());
    }
    if four_count_draws.iter().any(|&m| m >= law.probabilities.len()) {
        return Err("count draw is outside legal support".into());
    }
    let expected_missing = law.expected_missing();
    let expected_f1 = (0..=remaining)
        .map(|list_size| {
            four_count_draws.iter().map(|&missing| list_f1(n_hat, list_size, missing)).sum::<f64>() / 4.0
        })
        .fold(0.0, f64::max);
    let mut tail_cut = 0;
    let mut tail = 0.0;
    for missing in (1..law.probabilities.len()).rev() {
        tail += law.probabilities[missing];
        if tail > expected_f1 / 2.0 {
            tail_cut += 1;
        }
    }
    let (openings, next_level, kind) = if tail_cut > 0 {
        let openings = if expected_missing > n_hat as f64 + 1.0 {
            n_hat.saturating_add(1).min(remaining)
        } else {
            tail_cut.min(remaining)
        };
        let next = if expected_missing > n_hat as f64 + 1.0 {
            level * (1.0 - openings as f64 / expected_missing)
        } else {
            level / 2.0
        };
        (openings, next, if openings == 0 { OpeningKind::Capacity } else { OpeningKind::Open })
    } else if content_change >= 0.5 {
        (0, level / 2.0, OpeningKind::Continue)
    } else {
        (0, 0.0, OpeningKind::NaturalStop)
    };
    Ok(OpeningDecision { expected_missing, expected_f1, tail_cut, openings, next_level, kind })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotTargetState {
    Hidden,
    Empty,
    Fact,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSlot<Identity> {
    pub born_before_decision: bool,
    pub state: SlotTargetState,
    pub possible_identities: Vec<Identity>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingTarget<Identity> {
    pub distinct_reference_count: usize,
    pub covered_identities: Vec<Identity>,
    pub missing_count: usize,
}

fn augment(slot: usize, edges: &[Vec<usize>], owners: &mut [Option<usize>], seen: &mut [bool]) -> bool {
    for &identity in &edges[slot] {
        if seen[identity] {
            continue;
        }
        seen[identity] = true;
        if owners[identity].is_none_or(|previous| augment(previous, edges, owners, seen)) {
            owners[identity] = Some(slot);
            return true;
        }
    }
    false
}

/// Build a distinct missing-fact target only from facts represented before this opening decision.
pub fn pre_opening_missing_target<Identity: Ord + Clone>(
    references: &[Identity],
    slots: &[TargetSlot<Identity>],
) -> MissingTarget<Identity> {
    let identities: Vec<_> = references.iter().cloned().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let candidates: Vec<_> = slots.iter().filter(|slot| slot.born_before_decision && slot.state == SlotTargetState::Fact).collect();
    let edges: Vec<Vec<usize>> = candidates.iter().map(|slot| {
        slot.possible_identities.iter().filter_map(|identity| identities.binary_search(identity).ok()).collect::<std::collections::BTreeSet<_>>().into_iter().collect()
    }).collect();
    let mut owners = vec![None; identities.len()];
    for slot in 0..edges.len() {
        augment(slot, &edges, &mut owners, &mut vec![false; identities.len()]);
    }
    let covered_identities: Vec<_> = owners.iter().enumerate().filter_map(|(index, owner)| owner.map(|_| identities[index].clone())).collect();
    MissingTarget { distinct_reference_count: identities.len(), missing_count: identities.len() - covered_identities.len(), covered_identities }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartialSupervision<Identity> {
    pub known_positive: Vec<Identity>,
    pub checked_negative: Vec<Identity>,
    pub unknown: Vec<Identity>,
    pub missing_count_target: Option<usize>,
}

/// Preserve unknown partial labels as unknown; they never imply EMPTY or a zero-missing target.
pub fn partial_supervision<Identity: Ord + Clone>(
    positives: &[Identity],
    checked_negatives: &[Identity],
    unknown: &[Identity],
) -> Result<PartialSupervision<Identity>, String> {
    let known_positive: std::collections::BTreeSet<_> = positives.iter().cloned().collect();
    let checked_negative: std::collections::BTreeSet<_> = checked_negatives.iter().cloned().collect();
    if known_positive.iter().any(|identity| checked_negative.contains(identity)) {
        return Err("partial label is both positive and checked negative".into());
    }
    let unknown: Vec<_> = unknown.iter().filter(|identity| !known_positive.contains(*identity) && !checked_negative.contains(*identity))
        .cloned().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    Ok(PartialSupervision {
        known_positive: known_positive.into_iter().collect(),
        checked_negative: checked_negative.into_iter().collect(),
        unknown,
        missing_count_target: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn law_conditions_total_count_and_restricts_capacity() {
        let prior = [0.0, 3.0f64.ln(), 6.0f64.ln(), 2.0f64.ln(), f64::NEG_INFINITY];
        let law = MissingCountLaw::from_log_masses(&prior, 1, 2, None).unwrap();
        assert_eq!(law.probabilities().len(), 3);
        for (actual, expected) in law.probabilities().iter().zip([3.0 / 11.0, 6.0 / 11.0, 2.0 / 11.0]) {
            assert!((actual - expected).abs() < 1e-12);
        }
        assert!((law.probabilities().iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(MissingCountLaw::from_log_masses(&prior, 4, 2, None).is_err());
    }

    #[test]
    fn residual_zero_preserves_prior_and_law_has_finite_gradient() {
        let prior = [2.0f64.ln(), 3.0f64.ln(), 0.0];
        let zero = MissingCountLaw::from_log_masses(&prior, 0, 2, None).unwrap();
        let residual = MissingCountLaw::from_log_masses(&prior, 0, 2, Some(&[0.0, 0.0, 0.0])).unwrap();
        assert_eq!(zero, residual);
        let probabilities = MissingCountLaw::from_log_masses(&prior, 0, 2, Some(&[0.2, -0.3, 0.7])).unwrap();
        let gradient: Vec<_> = probabilities.probabilities().iter().enumerate().map(|(i, &p)| if i == 1 { p - 1.0 } else { p }).collect();
        assert!(gradient.iter().all(|value| value.is_finite()));
        let epsilon = 1e-6;
        let nll = |residual: [f64; 3]| -MissingCountLaw::from_log_masses(&prior, 0, 2, Some(&residual)).unwrap().probabilities()[1].ln();
        for i in 0..3 {
            let mut high = [0.2, -0.3, 0.7];
            let mut low = high;
            high[i] += epsilon;
            low[i] -= epsilon;
            let numerical = (nll(high) - nll(low)) / (2.0 * epsilon);
            assert!((gradient[i] - numerical).abs() < 1e-6);
        }
    }

    #[test]
    fn empty_one_fact_and_opening_schedule_are_distinct() {
        let empty = MissingCountLaw::from_log_masses(&[0.0], 0, 0, None).unwrap();
        let stop = opening_decision(&empty, 0, 0, 0, 1.0, [0; 4], 0.0).unwrap();
        assert_eq!(stop.kind, OpeningKind::NaturalStop);
        assert_eq!(stop.openings, 0);
        assert_eq!(stop.next_level, 0.0);
        let one = MissingCountLaw::from_log_masses(&[f64::NEG_INFINITY, 0.0], 0, 1, None).unwrap();
        let opening = opening_decision(&one, 0, 0, 1, 1.0, [1; 4], 0.0).unwrap();
        assert_eq!(opening.kind, OpeningKind::Open);
        assert_eq!(opening.openings, 1);
        assert_eq!(opening.next_level, 0.5);
        let none = MissingCountLaw::from_log_masses(&[f64::NEG_INFINITY, 0.0], 1, 0, None).unwrap();
        let terminal = opening_decision(&none, 1, 1, 1, 0.5, [0; 4], 0.0).unwrap();
        assert_eq!(terminal.kind, OpeningKind::NaturalStop);
        assert_eq!(terminal.next_level, 0.0);
    }

    #[test]
    fn empty_canvas_can_open_and_partial_unknowns_remain_unlabeled() {
        let law = MissingCountLaw::from_log_masses(&[0.0f64.ln(), 1.0f64.ln(), f64::NEG_INFINITY], 0, 2, None).unwrap();
        let opening = opening_decision(&law, 0, 0, 2, 1.0, [1; 4], 0.0).unwrap();
        assert_eq!(opening.kind, OpeningKind::Open);
        assert!(opening.openings > 0);
        let partial = partial_supervision(&["known"], &["checked"], &["unknown", "known"]).unwrap();
        assert_eq!(partial.known_positive, ["known"]);
        assert_eq!(partial.checked_negative, ["checked"]);
        assert_eq!(partial.unknown, ["unknown"]);
        assert_eq!(partial.missing_count_target, None);
        assert!(partial_supervision(&["same"], &["same"], &[]).is_err());
    }

    #[test]
    fn preopening_target_deduplicates_and_ignores_hidden_empty_and_later_slots() {
        let refs = ["a", "b", "a"];
        let slots = [
            TargetSlot { born_before_decision: true, state: SlotTargetState::Fact, possible_identities: vec!["a", "b"] },
            TargetSlot { born_before_decision: true, state: SlotTargetState::Fact, possible_identities: vec!["a"] },
            TargetSlot { born_before_decision: true, state: SlotTargetState::Empty, possible_identities: vec!["b"] },
            TargetSlot { born_before_decision: true, state: SlotTargetState::Hidden, possible_identities: vec!["b"] },
            TargetSlot { born_before_decision: false, state: SlotTargetState::Fact, possible_identities: vec!["b"] },
            TargetSlot { born_before_decision: true, state: SlotTargetState::Fact, possible_identities: vec!["wrong"] },
        ];
        let target = pre_opening_missing_target(&refs, &slots);
        assert_eq!(target.distinct_reference_count, 2);
        assert_eq!(target.covered_identities, ["a", "b"]);
        assert_eq!(target.missing_count, 0);
        let duplicates = [
            TargetSlot { born_before_decision: true, state: SlotTargetState::Fact, possible_identities: vec!["a"] },
            TargetSlot { born_before_decision: true, state: SlotTargetState::Fact, possible_identities: vec!["a"] },
        ];
        assert_eq!(pre_opening_missing_target(&["a", "b"], &duplicates).missing_count, 1);
    }
}

//! CPU-friendly count pressure and pre-opening target rules for the slot-born head.
//!
//! These routines are the production decision core; neural residual logits are supplied by the
//! denoiser. The count law is normalized over the remaining memory capacity.

#[derive(Debug, Clone, PartialEq)]
pub struct MissingCountLaw {
    probabilities: Vec<f64>,
}

impl MissingCountLaw {
    /// Condition total-count log masses on `C >= n_hat`, then restrict to the remaining capacity.
    pub fn from_log_masses(
        total_count_log_mass: &[f64],
        n_hat: usize,
        remaining_capacity: usize,
        residual_logits: Option<&[f64]>,
    ) -> Result<Self, String> {
        let support = remaining_capacity.checked_add(1).ok_or("count support overflows usize")?;
        if total_count_log_mass.len().saturating_sub(n_hat) < support {
            return Err("count prior does not cover the full remaining capacity".into());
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
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpeningDecision {
    pub expected_missing: f64,
    pub expected_f1: f64,
    pub tail_cut: usize,
    pub openings: usize,
    pub next_level: f64,
    pub kind: OpeningKind,
    /// A natural stop by the futility condition (H098), reported apart from the c*/U stop.
    pub futile: bool,
}

fn list_f1(known: usize, list_size: usize, missing: usize) -> f64 {
    let denominator = 2 * known + list_size + missing;
    if denominator == 0 {
        1.0
    } else {
        2.0 * (known + list_size.min(missing)) as f64 / denominator as f64
    }
}

/// Consecutive pre-opening passes without a new best answer expected-correct count after which a
/// row stops (H097; judgement from the H096 Tartu traces: 1 stops at dips, 3 costs 5-20 more slots).
pub const FUTILITY_PATIENCE: usize = 2;

/// H070's label-free transition from the frozen pre-opening state and four keyed count draws.
/// A row whose answer has not improved for `FUTILITY_PATIENCE` passes (`stalled`) stops first
/// (H097); otherwise c* opens, and with c* = 0 the content change U decides Continue or stop.
pub fn opening_decision(
    law: &MissingCountLaw,
    n_hat: usize,
    existing_slots: usize,
    max_slots: usize,
    level: f64,
    four_count_draws: [usize; 4],
    content_change: f64,
    stalled: usize,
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
    let futile = stalled >= FUTILITY_PATIENCE;
    let (openings, next_level, kind) = if futile {
        (0, 0.0, OpeningKind::NaturalStop)
    } else if tail_cut > 0 {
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
        (openings, next, OpeningKind::Open)
    } else if content_change >= 0.5 {
        (0, level / 2.0, OpeningKind::Continue)
    } else {
        (0, 0.0, OpeningKind::NaturalStop)
    };
    Ok(OpeningDecision { expected_missing, expected_f1, tail_cut, openings, next_level, kind, futile })
}
/// Per-call slot growth and diffusion transition shared by training and extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlotBirthPlan {
    pub first_newborn_id: usize,
    pub newborn_count: usize,
    pub birth_level: f64,
    pub next_level: f64,
    pub existing_reveal_probability: f64,
    pub kind: OpeningKind,
    /// A learned natural stop; this is not the caller's operational ceiling.
    pub terminal: bool,
    /// The operational call cap forced completion, not a learned natural stop.
    pub cap_terminal: bool,
    /// The natural stop came from the futility condition (H098), not from c* = 0 and U < 1/2.
    pub futile: bool,
}

impl SlotBirthPlan {
    /// Design §1: on the last permitted call, open the full tail cut before the final joint draw.
    pub fn at_call_cap(mut self, decision: &OpeningDecision) -> Self {
        if !self.terminal {
            self.newborn_count = decision.tail_cut;
            self.next_level = 0.0;
            self.existing_reveal_probability = 1.0;
            self.cap_terminal = true;
        }
        self
    }
}

/// Convert the label-free count decision into one shared growth/refinement transition.
pub fn slot_birth_plan(
    existing_slots: usize,
    level: f64,
    decision: &OpeningDecision,
) -> Result<SlotBirthPlan, String> {
    if !(level > 0.0 && level <= 1.0) || !level.is_finite()
        || !(0.0..level).contains(&decision.next_level)
    {
        return Err("slot birth plan has an invalid diffusion level".into());
    }
    let terminal = match decision.kind {
        OpeningKind::Open if decision.openings > 0 && decision.next_level > 0.0 => false,
        OpeningKind::Continue if decision.openings == 0 && decision.next_level > 0.0 => false,
        OpeningKind::NaturalStop if decision.openings == 0 && decision.next_level == 0.0 => true,
        _ => return Err("opening decision kind and slot count disagree".into()),
    };
    let probability = (level - decision.next_level) / level;
    if !(0.0..=1.0).contains(&probability) {
        return Err("slot birth reveal probability is outside [0,1]".into());
    }
    Ok(SlotBirthPlan {
        first_newborn_id: existing_slots,
        newborn_count: decision.openings,
        birth_level: level,
        next_level: decision.next_level,
        existing_reveal_probability: probability,
        kind: decision.kind,
        terminal,
        cap_terminal: false,
        futile: terminal && decision.futile,
    })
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

/// Prior mass of totals the remaining slots cannot hold: P(C > n_hat + remaining | C >= n_hat).
/// `total_count_log_mass` lists log P(C = c) of a normalized law over all totals from c = 0, so
/// the mass beyond its end is one minus its sum.
pub fn prior_mass_beyond_capacity(total_count_log_mass:&[f64],n_hat:usize,remaining:usize)->Result<f64,String>{
    let last=n_hat.checked_add(remaining).filter(|&last|last<total_count_log_mass.len())
        .ok_or("count prior does not cover the remaining capacity")?;
    let below:f64=total_count_log_mass[..n_hat].iter().map(|mass|mass.exp()).sum();
    let held:f64=total_count_log_mass[n_hat..=last].iter().map(|mass|mass.exp()).sum();
    let at_least=1.0-below;
    Ok(if at_least>0.0 {((at_least-held)/at_least).max(0.0)} else {0.0})
}

/// Pinned H070 document prior: H062 fitted terms for REDFM, SREDFM and Re-DocRED, and the
/// H063 teacher-weighted initialization terms for KLUE and WebRED. `max_count` is the caller's
/// operational safety limit, not a prediction.
pub fn h070_total_count_log_masses(source:&str,language:&str,utf8_bytes:usize,max_count:usize)->Result<Vec<f64>,String>{
    const LANGUAGES:[&str;18]=["ar","ca","de","el","en","es","fr","hi","it","ja","ko","nl","pl","pt","ru","sv","vi","zh"];
    const LANGUAGE_TERMS:[f64;18]=[
        -0.0023641604914946815,0.10505609859977683,0.17445664084764015,-0.262136262831428,
        0.18843272533364938,0.25731758021144824,0.024976004695852972,-0.5119425988304728,
        0.01728496801432882,0.07553758599568842,-0.18493460036757564,0.05974840430749766,
        0.2340517883407406,0.3707071576020317,-0.3536956728711419,-0.2556996598013642,
        0.05775399253831833,0.005450008706419931
    ];
    const BYTE_MEAN:f64=6.571259329415561;
    const BYTE_SCALE:f64=0.7309000592728985;
    const BYTE_SLOPE:f64=0.3541344639073885;
    let language_index=LANGUAGES.iter().position(|&value|value==language)
        .ok_or_else(||format!("H070 count prior has no language {language:?}"))?;
    let (source_mean,log_dispersion,calibration):(f64,f64,f64)=match source {
        "redfm"=>(2.5658692641076377,0.8121482078580676,-0.015330603530144846),
        "sredfm"=>(3.4394604315922774,1.0306011544877407,-0.08637255771493926),
        "redocred"=>(2.9733204268080007,1.3617281788779798,0.0),
        "klue"|"webred"=>(3.147351227225754,1.2407167215436288,0.0),
        _=>return Err(format!("H070 count prior has no source {source:?}")),
    };
    let eta=source_mean+LANGUAGE_TERMS[language_index]+BYTE_SLOPE*((utf8_bytes.max(1) as f64).ln()-BYTE_MEAN)/BYTE_SCALE+calibration;
    let mean=eta.exp();
    let dispersion=log_dispersion.exp();
    let mut masses=Vec::with_capacity(max_count.saturating_add(1));
    let mut log_mass=dispersion*(dispersion/(dispersion+mean)).ln();
    masses.push(log_mass);
    for count in 0..max_count {
        log_mass+=((count as f64+dispersion)/(count as f64+1.0)).ln()+mean.ln()-(dispersion+mean).ln();
        masses.push(log_mass);
    }
    Ok(masses)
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
        assert!(MissingCountLaw::from_log_masses(&prior, 3, 2, None).is_err());
    }

    #[test]
    fn residual_zero_preserves_prior_and_law_has_finite_gradient() {
        let prior = [2.0f64.ln(), 3.0f64.ln(), 0.0];
        let zero = MissingCountLaw::from_log_masses(&prior, 0, 2, None).unwrap();
        let residual = MissingCountLaw::from_log_masses(&prior, 0, 2, Some(&[0.0, 0.0, 0.0])).unwrap();
        assert_eq!(zero, residual);
        let probabilities = MissingCountLaw::from_log_masses(&prior, 0, 2, Some(&[0.2, -0.3, 0.7])).unwrap();
        for (actual,expected) in probabilities.probabilities().iter().zip([0.36574349504561393,0.33275196500343074,0.3015045399509553]) {
            assert!((actual-expected).abs()<1e-12);
        }
        let gradient: Vec<_> = probabilities.probabilities().iter().enumerate().map(|(i,&p)|if i==1{p-1.0}else{p}).collect();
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
        let stop = opening_decision(&empty, 0, 0, 0, 1.0, [0; 4], 0.0, 0).unwrap();
        assert_eq!(stop.kind, OpeningKind::NaturalStop);
        assert_eq!(stop.openings, 0);
        assert_eq!(stop.next_level, 0.0);
        let one = MissingCountLaw::from_log_masses(&[f64::NEG_INFINITY, 0.0], 0, 1, None).unwrap();
        let opening = opening_decision(&one, 0, 0, 1, 1.0, [1; 4], 0.0, 0).unwrap();
        assert_eq!(opening.kind, OpeningKind::Open);
        assert_eq!(opening.openings, 1);
        assert_eq!(opening.next_level, 0.5);
        let none = MissingCountLaw::from_log_masses(&[f64::NEG_INFINITY, 0.0], 1, 0, None).unwrap();
        let terminal = opening_decision(&none, 1, 1, 1, 0.5, [0; 4], 0.0, 0).unwrap();
        assert_eq!(terminal.kind, OpeningKind::NaturalStop);
        assert_eq!(terminal.next_level, 0.0);
    }

    /// H097: a row stops by futility exactly when its answer has not improved for
    /// `FUTILITY_PATIENCE` passes, before c* and U are read; below that it is decided as before.
    #[test]
    fn futility_stops_after_patience_passes_and_not_before() {
        let one = MissingCountLaw::from_log_masses(&[f64::NEG_INFINITY, 0.0], 0, 1, None).unwrap();
        for stalled in 0..FUTILITY_PATIENCE {
            let decision = opening_decision(&one, 0, 0, 1, 1.0, [1; 4], 5.0, stalled).unwrap();
            assert_eq!((decision.kind, decision.openings), (OpeningKind::Open, 1), "stalled {stalled}: c* still opens");
        }
        let none = MissingCountLaw::from_log_masses(&[0.0, f64::NEG_INFINITY], 0, 1, None).unwrap();
        assert_eq!(opening_decision(&none, 0, 0, 1, 0.5, [0; 4], 5.0, 1).unwrap().kind, OpeningKind::Continue, "U governs an improving row");
        assert_eq!(opening_decision(&none, 0, 0, 1, 0.5, [0; 4], 0.1, 1).map(|d|(d.kind, d.futile)).unwrap(), (OpeningKind::NaturalStop, false), "U < 1/2 stops as before, not by futility");
        for stalled in [FUTILITY_PATIENCE, FUTILITY_PATIENCE + 3] {
            let stop = opening_decision(&one, 0, 0, 1, 1.0, [1; 4], 5.0, stalled).unwrap();
            assert_eq!((stop.kind, stop.openings, stop.next_level, stop.futile), (OpeningKind::NaturalStop, 0, 0.0, true), "stalled {stalled}: c* > 0 and U >= 1/2 do not keep it open");
        }
    }

    #[test]
    fn final_call_opens_frozen_tail_cut_not_ordinary_doubling_batch() {
        let law = MissingCountLaw::from_log_masses(&[f64::NEG_INFINITY,f64::NEG_INFINITY,0.0],0,2,None).unwrap();
        let decision = opening_decision(&law,0,0,2,1.0,[2;4],0.0, 0).unwrap();
        let ordinary = slot_birth_plan(0,1.0,&decision).unwrap();
        assert_eq!((ordinary.newborn_count,ordinary.next_level),(1,0.5));
        let capped = ordinary.at_call_cap(&decision);
        assert_eq!((capped.newborn_count,capped.next_level,capped.existing_reveal_probability),(2,0.0,1.0));
        assert!(capped.cap_terminal && !capped.terminal);
    }

    #[test]
    fn empty_canvas_can_open_and_partial_unknowns_remain_unlabeled() {
        let law = MissingCountLaw::from_log_masses(&[0.0f64.ln(), 1.0f64.ln(), f64::NEG_INFINITY], 0, 2, None).unwrap();
        let opening = opening_decision(&law, 0, 0, 2, 1.0, [1; 4], 0.0, 0).unwrap();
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

    #[test]
    fn h070_prior_selects_sources_by_name_and_uses_raw_byte_length() {
        let redfm=h070_total_count_log_masses("redfm","en",100,4).unwrap();
        let sredfm=h070_total_count_log_masses("sredfm","en",100,4).unwrap();
        let redocred=h070_total_count_log_masses("redocred","en",100,4).unwrap();
        let klue=h070_total_count_log_masses("klue","en",100,4).unwrap();
        let webred=h070_total_count_log_masses("webred","en",100,4).unwrap();
        assert_eq!(redfm.len(),5);
        assert_eq!(klue,webred);
        assert_ne!(redfm,sredfm);
        assert_ne!(redfm,redocred);
        assert_ne!(redocred,klue);
        let expected=[-4.908275631904327,-3.944457729648873,-3.4197830673870726,-3.0981950684862394,-2.8960544755198203];
        for (actual,expected) in klue.iter().zip(expected){assert!((actual-expected).abs()<1e-12);}
        assert!(h070_total_count_log_masses("unknown","en",100,4).is_err());
        assert!(h070_total_count_log_masses("klue","xx",100,4).is_err());
    }

    #[test]
    fn prior_mass_beyond_capacity_conditions_on_the_occupied_estimate() {
        let quarter=0.25f64.ln();
        let law=[quarter;3];
        assert!((prior_mass_beyond_capacity(&law,0,2).unwrap()-0.25).abs()<1e-15);
        assert!((prior_mass_beyond_capacity(&law,1,0).unwrap()-2.0/3.0).abs()<1e-15);
        assert_eq!(prior_mass_beyond_capacity(&[0.0,f64::NEG_INFINITY],0,1).unwrap(),0.0);
        assert!(prior_mass_beyond_capacity(&law,2,1).is_err());
        let full=h070_total_count_log_masses("redocred","en",2000,4000).unwrap();
        assert!(prior_mass_beyond_capacity(&full,0,4000).unwrap()<1e-12,"a long support holds nearly all prior mass");
        assert!(prior_mass_beyond_capacity(&full,0,1).unwrap()>0.9);
    }
}

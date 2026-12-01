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
        // Simplification R07 (operational limit): the count law renormalizes only over counts that fit the caller's remaining slot capacity; mass beyond capacity is excluded here (and tracked separately by the extraction path).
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
    /// The call opened n̂ + 1 slots and moved the level to t(1 − openings/μ), the count law's
    /// expected share. False for a call that opened the cut and halved the level, and for a call
    /// that opened nothing.
    pub opened_expected_share: bool,
}

fn list_f1(known: usize, list_size: usize, missing: usize) -> f64 {
    let denominator = 2 * known + list_size + missing;
    if denominator == 0 {
        1.0
    } else {
        2.0 * (known + list_size.min(missing)) as f64 / denominator as f64
    }
}

/// H070's label-free transition from the frozen pre-opening state and four keyed count draws, with
/// H113's end: c* opens; with c* = 0 the call is the last one (next level 0) when every hidden
/// field's stored reveal level is at or above t/2 (`lowest_hidden`, the row's smallest; `None`
/// when no field is hidden), i.e. when the halved level would make every hidden field due, the
/// forward process's own end; otherwise Continue at t/2. The comparison is the due rule's (r >= t').
pub fn opening_decision(
    law: &MissingCountLaw,
    n_hat: usize,
    existing_slots: usize,
    max_slots: usize,
    level: f64,
    four_count_draws: [usize; 4],
    lowest_hidden: Option<f64>,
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
    if lowest_hidden.is_some_and(|r| !(r.is_finite() && r > 0.0)) {
        return Err("a hidden field's reveal level must be finite and positive".into());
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
    // Simplification R08 (design choice): the F1-optimal list-size objective is estimated from four supplied count draws, not integrated exactly over the count law.
    let expected_f1 = (0..=remaining)
        .map(|list_size| {
            four_count_draws.iter().map(|&missing| list_f1(n_hat, list_size, missing)).sum::<f64>() / 4.0
        })
        .fold(0.0, f64::max);
    // Simplification R25 (design choice): c* is the reverse count cutoff where the descending
    // missing-count tail first exceeds F*/2; F* is separately estimated from four supplied draws (R08).
    let mut tail_cut = 0;
    let mut tail = 0.0;
    for missing in (1..law.probabilities.len()).rev() {
        tail += law.probabilities[missing];
        if tail > expected_f1 / 2.0 {
            tail_cut += 1;
        }
    }
    // Simplification R26 (design choice; H126 sets where it applies): an opening call opens n̂ + 1
    // slots and moves the level to t(1 − (n̂ + 1)/μ), the level at which the law's expected births
    // equal the slots opened, only while that level is at or above t/2, the level a halving call
    // leaves (μ ≥ 2(n̂ + 1)). Otherwise the call is the last opening: it opens the cut and halves
    // the level. No opening call lowers the level by more than half (design §1 rejected the
    // "doubling to the end" clock, whose last step opens slots at a level near 0).
    // Heuristic, not exact reverse time.
    // Simplification R11 (design choice): the reverse opening count is a deterministic rounded heuristic (n_hat + 1 or the tail cut), not a draw from the exact missing-count law.
    let halved = level / 2.0;
    let (openings, next_level, kind, opened_expected_share) = if tail_cut > 0 {
        // μ is at most the free slots, so n̂ + 1 slots fit whenever the share is taken.
        let share_openings = n_hat + 1;
        let share_level = level * (1.0 - share_openings as f64 / expected_missing);
        if share_level >= halved {
            (share_openings, share_level, OpeningKind::Open, true)
        } else {
            (tail_cut.min(remaining), halved, OpeningKind::Open, false)
        }
    } else if lowest_hidden.is_none_or(|r| r >= halved) {
        (0, 0.0, OpeningKind::NaturalStop, false)
    } else {
        (0, halved, OpeningKind::Continue, false)
    };
    Ok(OpeningDecision { expected_missing, expected_f1, tail_cut, openings, next_level, kind, opened_expected_share })
}
/// Per-call slot growth and diffusion transition shared by training and extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlotBirthPlan {
    pub first_newborn_id: usize,
    pub newborn_count: usize,
    pub birth_level: f64,
    pub next_level: f64,
    pub kind: OpeningKind,
    /// The forward schedule's last call (H113); this is not the caller's operational ceiling.
    pub terminal: bool,
    /// The operational call cap forced completion, not the schedule.
    pub cap_terminal: bool,
}

impl SlotBirthPlan {
    /// Design §1: on the last permitted call, open the full tail cut before the final joint draw.
    pub fn at_call_cap(mut self, decision: &OpeningDecision) -> Self {
        if !self.terminal {
            self.newborn_count = decision.tail_cut;
            self.next_level = 0.0;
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
    Ok(SlotBirthPlan {
        first_newborn_id: existing_slots,
        newborn_count: decision.openings,
        birth_level: level,
        next_level: decision.next_level,
        kind: decision.kind,
        terminal,
        cap_terminal: false,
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
    /// For each covered identity, the index in `slots` of the slot that covers it.
    pub covering_slots: Vec<usize>,
    pub missing_count: usize,
}

/// One step of a maximum one-to-one assignment: `taker` takes the first of `wanted[taker]` that
/// nothing holds or whose holder can move on to another of its own, so no earlier taker loses its
/// place. `holders[thing]` is the taker that has a thing; `seen` starts all false for each new
/// taker. A thing nothing holds is not preferred over an earlier one whose holder can move.
pub fn augment(taker: usize, wanted: &[Vec<usize>], holders: &mut [Option<usize>], seen: &mut [bool]) -> bool {
    for &thing in &wanted[taker] {
        if seen[thing] {
            continue;
        }
        seen[thing] = true;
        if holders[thing].is_none_or(|previous| augment(previous, wanted, holders, seen)) {
            holders[thing] = Some(taker);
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
    let candidates: Vec<_> = slots.iter().enumerate().filter(|(_, slot)| slot.born_before_decision && slot.state == SlotTargetState::Fact).collect();
    let edges: Vec<Vec<usize>> = candidates.iter().map(|(_, slot)| {
        slot.possible_identities.iter().filter_map(|identity| identities.binary_search(identity).ok()).collect::<std::collections::BTreeSet<_>>().into_iter().collect()
    }).collect();
    let mut owners = vec![None; identities.len()];
    for slot in 0..edges.len() {
        augment(slot, &edges, &mut owners, &mut vec![false; identities.len()]);
    }
    let (covered_identities, covering_slots): (Vec<_>, Vec<_>) = owners.iter().enumerate()
        .filter_map(|(index, owner)| owner.map(|candidate| (identities[index].clone(), candidates[candidate].0))).unzip();
    MissingTarget { distinct_reference_count: identities.len(), missing_count: identities.len() - covered_identities.len(), covered_identities, covering_slots }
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

// Simplification R10 (design choice): the frozen H070 count prior restricts the base document-count family to a negative binomial parameterized by source/language/byte-length terms, not a free empirical count distribution.
/// The pinned H070 document prior: a negative binomial over the document's total fact count C with
/// mean μ0 (`mean`) and dispersion k (`dispersion`); H062 fitted terms for REDFM, SREDFM and
/// Re-DocRED, and the H063 teacher-weighted initialization terms for KLUE and WebRED.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CountPrior {
    pub mean: f64,
    pub dispersion: f64,
}

impl CountPrior {
    /// The prior of a document from its source, language and raw UTF-8 byte length.
    pub fn h070(source:&str,language:&str,utf8_bytes:usize)->Result<Self,String>{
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
        Ok(Self{mean:eta.exp(),dispersion:log_dispersion.exp()})
    }

    /// q = μ0 / (k + μ0), the prior's ratio.
    pub fn ratio(&self)->f64 {self.mean/(self.dispersion+self.mean)}

    fn posterior(&self,filled:f64,level:f64)->Result<(f64,f64),String>{
        if !filled.is_finite()||filled<0.0 {return Err("filled slots must be finite and nonnegative".into());}
        if !(0.0..=1.0).contains(&level) {return Err("diffusion level must be in [0,1]".into());}
        Ok((self.dispersion+filled,level*self.ratio()))
    }

    /// H108: the missing count m under design §1's forward process (each fact survives to level t
    /// with probability 1 - t) given `filled` survivors at level `level`: with the prior above,
    /// P(m | n, t) = NegBin(m; k + n, t q). `filled` is the circuit's expected number of filled
    /// slots, unrounded (a decoder plug-in, not conditioning on revealed facts). Unnormalized log
    /// weights for m = 0..=remaining: l(0) = 0, l(m + 1) = l(m) + ln((k + n + m)/(m + 1)) + ln(t q);
    /// at t q = 0 every positive m has no mass (the exact limit).
    pub fn missing_log_weights(&self,filled:f64,level:f64,remaining:usize)->Result<Vec<f64>,String>{
        let (shape,ratio)=self.posterior(filled,level)?;
        let step=ratio.ln();
        let mut weights=Vec::with_capacity(remaining.saturating_add(1));
        let mut weight=0.0;
        weights.push(weight);
        for m in 0..remaining {
            weight=if ratio==0.0 {f64::NEG_INFINITY} else {weight+((shape+m as f64)/(m as f64+1.0)).ln()+step};
            weights.push(weight);
        }
        Ok(weights)
    }

    /// The untruncated posterior mean (k + n) t q / (1 - t q).
    pub fn missing_mean(&self,filled:f64,level:f64)->Result<f64,String>{
        let (shape,ratio)=self.posterior(filled,level)?;
        Ok(shape*ratio/(1.0-ratio))
    }

    /// P(m > remaining | n, t) of the untruncated posterior: the mass the remaining slots cannot
    /// hold (a trajectory at the ceiling while it is positive ends for capacity).
    pub fn missing_mass_beyond(&self,filled:f64,level:f64,remaining:usize)->Result<f64,String>{
        let (shape,ratio)=self.posterior(filled,level)?;
        if ratio==0.0 {return Ok(0.0);}
        let mut log_mass=shape*(-ratio).ln_1p();
        let mut held=log_mass.exp();
        for m in 0..remaining {
            log_mass+=((shape+m as f64)/(m as f64+1.0)).ln()+ratio.ln();
            held+=log_mass.exp();
        }
        // Above the mode, sum the decreasing tail directly: 1 - held would erase small
        // positive tails and could incorrectly report a capacity-limited run as a natural stop.
        let first = remaining as f64 + 1.0;
        let next_ratio = (shape + first) / (first + 1.0) * ratio;
        if next_ratio <= 1.0 {
            let mut mass = (log_mass + ((shape + remaining as f64) / first).ln() + ratio.ln()).exp();
            let mut tail = mass;
            let mut missing = first;
            loop {
                mass *= (shape + missing) / (missing + 1.0) * ratio;
                let next = tail + mass;
                if next == tail { return Ok(tail.min(1.0)); }
                tail = next;
                missing += 1.0;
            }
        }
        Ok((1.0-held).clamp(0.0,1.0))
    }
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
        let stop = opening_decision(&empty, 0, 0, 0, 1.0, [0; 4], None).unwrap();
        assert_eq!(stop.kind, OpeningKind::NaturalStop);
        assert_eq!(stop.openings, 0);
        assert_eq!(stop.next_level, 0.0);
        let one = MissingCountLaw::from_log_masses(&[f64::NEG_INFINITY, 0.0], 0, 1, None).unwrap();
        let opening = opening_decision(&one, 0, 0, 1, 1.0, [1; 4], None).unwrap();
        assert_eq!(opening.kind, OpeningKind::Open);
        assert_eq!(opening.openings, 1);
        assert_eq!(opening.next_level, 0.5);
        let none = MissingCountLaw::from_log_masses(&[f64::NEG_INFINITY, 0.0], 1, 0, None).unwrap();
        let terminal = opening_decision(&none, 1, 1, 1, 0.5, [0; 4], None).unwrap();
        assert_eq!(terminal.kind, OpeningKind::NaturalStop);
        assert_eq!(terminal.next_level, 0.0);
    }

    /// H113 tests[0]: the schedule stop fires exactly when c* = 0 and every hidden field's reveal
    /// level is at or above t/2 (equality included, the due rule's comparison), or no field is
    /// hidden; c* > 0 opens whatever the levels (a recurrent positive cut keeps opening); a full
    /// canvas forces c* = 0, so the levels decide; nonpositive or non-finite levels are refused.
    #[test]
    fn schedule_stop_fires_exactly_when_the_halved_level_reaches_every_hidden_field() {
        let one = MissingCountLaw::from_log_masses(&[f64::NEG_INFINITY, 0.0], 0, 1, None).unwrap();
        let none = MissingCountLaw::from_log_masses(&[0.0, f64::NEG_INFINITY], 0, 1, None).unwrap();
        let full = MissingCountLaw::from_log_masses(&[0.0], 0, 0, None).unwrap();
        let level = 0.5;
        let decide = |law: &MissingCountLaw, slots: usize, max: usize, lowest: Option<f64>|
            opening_decision(law, 0, slots, max, level, [law.probabilities().len() - 1; 4], lowest).unwrap();
        for lowest in [None, Some(level / 2.0), Some(level / 2.0 + 1e-12), Some(0.9)] {
            let stop = decide(&none, 0, 1, lowest);
            assert_eq!((stop.kind, stop.openings, stop.next_level), (OpeningKind::NaturalStop, 0, 0.0), "{lowest:?}: the last call");
            assert_eq!(decide(&full, 1, 1, lowest).kind, OpeningKind::NaturalStop, "{lowest:?}: at capacity c* = 0 and the levels decide");
        }
        for lowest in [Some(level / 2.0 - 1e-12), Some(1e-9)] {
            let go_on = decide(&none, 0, 1, lowest);
            assert_eq!((go_on.kind, go_on.next_level), (OpeningKind::Continue, level / 2.0), "{lowest:?}: a hidden field not yet due at t/2");
            assert_eq!(decide(&full, 1, 1, lowest).kind, OpeningKind::Continue, "{lowest:?}: full canvas, not yet due");
        }
        for lowest in [None, Some(0.9), Some(1e-9)] {
            let open = decide(&one, 0, 1, lowest);
            assert_eq!((open.kind, open.openings), (OpeningKind::Open, 1), "{lowest:?}: a positive cut opens");
        }
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(opening_decision(&none, 0, 0, 1, level, [0; 4], Some(bad)).is_err(), "{bad}: refused");
        }
    }

    #[test]
    fn final_call_opens_frozen_tail_cut_not_ordinary_doubling_batch() {
        let law = MissingCountLaw::from_log_masses(&[f64::NEG_INFINITY,f64::NEG_INFINITY,0.0],0,2,None).unwrap();
        let decision = opening_decision(&law,0,0,2,1.0,[2;4],None).unwrap();
        let ordinary = slot_birth_plan(0,1.0,&decision).unwrap();
        assert_eq!((ordinary.newborn_count,ordinary.next_level),(1,0.5));
        let capped = ordinary.at_call_cap(&decision);
        assert_eq!((capped.newborn_count,capped.next_level),(2,0.0));
        assert!(capped.cap_terminal && !capped.terminal);
    }

    /// H126: an opening call opens n̂ + 1 slots at t(1 − openings/μ) while that level is at or above
    /// t/2 (μ ≥ 2·openings, equality included); below it opens the cut and halves the level, where
    /// the earlier rule moved the level to t(1 − (n̂ + 1)/μ), near 0 just above μ = n̂ + 1.
    #[test]
    fn opening_call_keeps_at_least_half_the_level() {
        let point = |missing: usize, remaining: usize| {
            let mut log = vec![f64::NEG_INFINITY; remaining + 1];
            log[missing] = 0.0;
            MissingCountLaw::from_log_masses(&log, 0, remaining, None).unwrap()
        };
        let level = 0.4;
        // n̂ = 3 of 4 slots on a canvas of 40: the expected share opens 4.
        let decide = |missing: usize| opening_decision(&point(missing, 36), 3, 4, 40, level, [missing; 4], Some(1e-9)).unwrap();
        for missing in [8, 9, 20, 36] {
            let share = decide(missing);
            assert!(share.opened_expected_share, "μ = {missing}");
            assert_eq!((share.kind, share.openings, share.next_level), (OpeningKind::Open, 4, level * (1.0 - 4.0 / missing as f64)), "μ = {missing}");
            assert!(share.next_level >= level / 2.0, "μ = {missing}");
        }
        assert_eq!(decide(8).next_level, level / 2.0, "the two branches meet at μ = 2(n̂ + 1)");
        for missing in [1, 4, 5, 7] {
            let cut = decide(missing);
            assert_eq!((cut.kind, cut.opened_expected_share, cut.tail_cut, cut.openings, cut.next_level),
                (OpeningKind::Open, false, missing, missing, level / 2.0), "μ = {missing}");
        }
        // Two free slots: μ cannot reach 2(n̂ + 1), so the cut opens.
        let full = opening_decision(&point(2, 2), 3, 38, 40, level, [2; 4], Some(1e-9)).unwrap();
        assert_eq!((full.opened_expected_share, full.openings, full.next_level), (false, 2, level / 2.0));
        let stop = opening_decision(&point(0, 36), 3, 4, 40, level, [0; 4], None).unwrap();
        assert_eq!((stop.kind, stop.opened_expected_share), (OpeningKind::NaturalStop, false));
    }

    #[test]
    fn empty_canvas_can_open_and_partial_unknowns_remain_unlabeled() {
        let law = MissingCountLaw::from_log_masses(&[0.0f64.ln(), 1.0f64.ln(), f64::NEG_INFINITY], 0, 2, None).unwrap();
        let opening = opening_decision(&law, 0, 0, 2, 1.0, [1; 4], None).unwrap();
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
        assert_eq!(target.covering_slots, [1, 0]);
        // A covering slot is named by its index among all the slots given, skipped ones included.
        assert_eq!(pre_opening_missing_target(&["a"], &[slots[2].clone(), slots[1].clone()]).covering_slots, [1]);
        assert_eq!(target.missing_count, 0);
        let duplicates = [
            TargetSlot { born_before_decision: true, state: SlotTargetState::Fact, possible_identities: vec!["a"] },
            TargetSlot { born_before_decision: true, state: SlotTargetState::Fact, possible_identities: vec!["a"] },
        ];
        assert_eq!(pre_opening_missing_target(&["a", "b"], &duplicates).missing_count, 1);
    }

    #[test]
    fn h070_prior_selects_sources_by_name_and_uses_raw_byte_length() {
        let prior=|source:&str|CountPrior::h070(source,"en",100).unwrap();
        assert_eq!(prior("klue"),prior("webred"));
        assert_ne!(prior("redfm"),prior("sredfm"));
        assert_ne!(prior("redfm"),prior("redocred"));
        assert_ne!(prior("redocred"),prior("klue"));
        // The H062 total-count masses log P(C = c), c = 0..4, of KLUE English at 100 bytes: at level
        // one with nothing filled the posterior of the missing count is the prior itself.
        let expected=[-4.908275631904327,-3.944457729648873,-3.4197830673870726,-3.0981950684862394,-2.8960544755198203];
        let klue=prior("klue");
        assert!((klue.dispersion*(1.0-klue.ratio()).ln()-expected[0]).abs()<1e-12);
        for (weight,mass) in klue.missing_log_weights(0.0,1.0,4).unwrap().iter().zip(expected) {
            assert!((weight-(mass-expected[0])).abs()<1e-12);
        }
        assert!(CountPrior::h070("unknown","en",100).is_err());
        assert!(CountPrior::h070("klue","xx",100).is_err());
    }

    /// H112 tests[0], H108 (a2) check 1: the production baseline against the verified offline
    /// reference (experiments/tools/h108/reference.mjs, levelPosteriorLogits with (k, q) read from
    /// the H070 masses), on the grid experiments/tools/h112/fixture.mjs writes.
    #[test]
    fn level_conditioned_baseline_equals_the_reference() {
        let fixture:serde_json::Value=serde_json::from_str(include_str!("../../../experiments/tools/h112/baseline-fixture.json")).unwrap();
        let cases=fixture["cases"].as_array().unwrap();
        assert!(!cases.is_empty());
        let mut worst=0.0f64;
        for case in cases {
            let prior=CountPrior::h070(case["source"].as_str().unwrap(),case["language"].as_str().unwrap(),case["bytes"].as_u64().unwrap() as usize).unwrap();
            let (n,t,remaining)=(case["n"].as_f64().unwrap(),case["t"].as_f64().unwrap(),case["remaining"].as_u64().unwrap() as usize);
            let weights=prior.missing_log_weights(n,t,remaining).unwrap();
            let reference=case["logits"].as_array().unwrap();
            assert_eq!(weights.len(),reference.len());
            for (weight,expected) in weights.iter().zip(reference) {
                match expected.as_f64() {
                    Some(expected)=>{worst=worst.max((weight-expected).abs());assert!((weight-expected).abs()<1e-12,"{case} {weight} {expected}");}
                    None=>assert_eq!(*weight,f64::NEG_INFINITY,"{case}"),
                }
            }
            let beyond=prior.missing_mass_beyond(n,t,remaining).unwrap();
            assert!((beyond-case["beyond"].as_f64().unwrap()).abs()<1e-12,"{case} {beyond}");
        }
        println!("H112_BASELINE {}",serde_json::json!({"cases":cases.len(),"worst_absolute_difference":worst}));
    }

    /// H112 tests[0], the critic's clock check: for the ten priors of the report cohort, zero
    /// residual, the production law and opening rule, the clock's update, n advanced by f per opened
    /// slot (fill share f), four count draws at the quartile midpoints of the law.
    /// - Ceasing: on the H110 look's canvas (`--max-slots 256`), for f in 0.3-1 openings cease
    ///   (c* = 0) within the rollout's 40 calls. Measured (the critic's numbering from 0, as
    ///   extract_opening counts): calls 5-10 under the earlier rule; calls 7-11 under H126, whose
    ///   opening calls keep at least half the level, the latest at mu0 = 39.8 and f = 1.
    /// - Invariant: at f = 1, n + E[m] equals mu0 within 1e-9 on every call reached by expected-share
    ///   openings only (H126: those with E[m] at or above twice the openings).
    ///   The invariant is the law's (the clock's t' = t(1 - (n-hat + 1)/mu) keeps (k + n) t q / (1 - t q)
    ///   + n fixed); a canvas that cuts the posterior's tail moves E[m] by the cut mass, which is the
    ///   ceiling, not the clock. So it is checked on the smallest canvas, doubling from 256, on which
    ///   the posterior's mass beyond the canvas is below f64::EPSILON on every state of the rollout
    ///   (asserted). That mass is held below p(R + 1)/(1 - r), computed in log space, with r = (k + n + R + 1)/(R + 2)
    ///   t q the largest ratio p(m + 1)/p(m) beyond R (the ratio falls with m when k + n > 1), since
    ///   1 - held mass cannot resolve below about 1e-15. The departure on the 256-slot canvas and its
    ///   cut mass are reported beside it.
    #[test]
    fn clock_consistency_under_the_level_conditioned_baseline() {
        const LOOK_CANVAS:usize=256;
        let priors=[(3.902932442306787,24.518120218399968),(3.902932442306804,30.01479188426937),(3.902932442306804,26.395772103528927),
            (3.902932442306804,26.381541954832283),(3.90293244230677,23.941558251289553),(3.902932442306804,25.86370484375086),
            (3.902932442306804,36.78121501423811),(3.902932442306787,23.909971121483164),(3.902932442306804,29.42544098641223),
            (3.902932442306804,39.79782119741902)];
        let draws=|law:&MissingCountLaw|[0.125,0.375,0.625,0.875].map(|uniform|{
            let mut cumulative=0.0;
            law.probabilities().iter().position(|&p|{cumulative+=p;uniform<cumulative}).unwrap_or(law.probabilities().len()-1)
        });
        // An upper bound on ln P(m > remaining | n, t) (above).
        let log_cut=|prior:&CountPrior,filled:f64,level:f64,remaining:usize|{
            let (shape,ratio)=(prior.dispersion+filled,level*prior.ratio());
            if ratio==0.0 {return f64::NEG_INFINITY;}
            assert!(shape>1.0,"the bound needs k + n > 1");
            let mut log_mass=shape*(-ratio).ln_1p();
            for m in 0..=remaining {log_mass+=((shape+m as f64)/(m as f64+1.0)).ln()+ratio.ln();}
            let largest=(shape+remaining as f64+1.0)/(remaining as f64+2.0)*ratio;
            if largest>=1.0 {f64::INFINITY} else {log_mass-(-largest).ln_1p()}
        };
        // One rollout: (call of the first c* = 0, slots then, worst |n + E[m] - mu0| on calls reached by expected-share openings only,
        // the same with the untruncated mean, the largest bound on ln of the posterior mass beyond the canvas).
        let rollout=|prior:&CountPrior,fill:f64,canvas:usize|{
            let (mut filled,mut slots,mut level,mut ceased,mut truncated,mut untruncated,mut beyond)=(0.0f64,0usize,1.0f64,None,0.0f64,0.0f64,f64::NEG_INFINITY);
            let mut by_expected_share=true;
            for call in 0..40 {
                let remaining=canvas-slots;
                let n_hat=filled.round() as usize;
                let law=MissingCountLaw::from_log_masses(&prior.missing_log_weights(filled,level,remaining).unwrap(),0,remaining,None).unwrap();
                // A hidden field not yet due keeps the rollout going: this check reads only the cut.
                let decision=opening_decision(&law,n_hat,slots,canvas,level,draws(&law),Some(f64::MIN_POSITIVE)).unwrap();
                beyond=beyond.max(log_cut(prior,filled,level,remaining));
                if by_expected_share {
                    truncated=truncated.max((filled+decision.expected_missing-prior.mean).abs());
                    untruncated=untruncated.max((filled+prior.missing_mean(filled,level).unwrap()-prior.mean).abs());
                }
                by_expected_share&=decision.opened_expected_share;
                if decision.tail_cut==0 {ceased=Some(call);break;}
                let plan=slot_birth_plan(slots,level,&decision).unwrap();
                slots+=plan.newborn_count;filled+=fill*plan.newborn_count as f64;level=plan.next_level;
            }
            (ceased,slots,truncated,untruncated,beyond)
        };
        let mut report=Vec::new();
        let (mut invariant_failures,mut cease_failures)=(0,0);
        for (dispersion,mean) in priors {
            let prior=CountPrior{mean,dispersion};
            let mut canvas=LOOK_CANVAS;
            let (whole,whole_untruncated)=loop {
                let (_,_,whole,whole_untruncated,whole_beyond)=rollout(&prior,1.0,canvas);
                if whole_beyond<f64::EPSILON.ln() {break (whole,whole_untruncated);}
                canvas*=2;
                assert!(canvas<=1<<16,"no canvas holds the posterior");
            };
            if whole>1e-9 {invariant_failures+=1;}
            for fill in [0.3,0.4,0.5,0.6,0.8,1.0] {
                let (ceased,slots,look,_,look_beyond)=rollout(&prior,fill,LOOK_CANVAS);
                if ceased.is_none() {cease_failures+=1;}
                report.push(serde_json::json!({"mu0":mean,"k":dispersion,"fill":fill,"ceased_call":ceased,"slots":slots,
                    "look_canvas_departure":(fill==1.0).then_some(look),"look_canvas_mass_beyond_bound":(fill==1.0).then_some(look_beyond.exp()),
                    "invariant_canvas":(fill==1.0).then_some(canvas),"invariant_departure":(fill==1.0).then_some(whole),
                    "invariant_departure_untruncated":(fill==1.0).then_some(whole_untruncated)}));
            }
        }
        println!("H112_CLOCK {}",serde_json::json!({"rows":report,"invariant_failures":invariant_failures,"cease_failures":cease_failures}));
        assert_eq!(invariant_failures,0,"n + E[m] departs from mu0 by more than 1e-9 on some prior at f = 1");
        assert_eq!(cease_failures,0,"openings do not cease within the rollout for some prior and fill share");
    }

    #[test]
    fn missing_mass_beyond_preserves_positive_tails_below_cdf_precision() {
        // NegBin(shape=1, ratio=1/2) is geometric: P(m > R) = 2^(-R-1).
        let geometric = CountPrior { mean: 1.0, dispersion: 1.0 };
        for remaining in [0usize, 10, 60, 100] {
            let expected = 0.5f64.powi(remaining as i32 + 1);
            let actual = geometric.missing_mass_beyond(0.0, 1.0, remaining).unwrap();
            assert!(actual > 0.0);
            assert!((actual / expected - 1.0).abs() < 1e-12, "{remaining}: {actual} != {expected}");
        }
        // Shape two has P(m > R) = (R + 3) / 2^(R + 2), independently summed in closed form.
        let shape_two = CountPrior { mean: 2.0, dispersion: 2.0 };
        for remaining in [0usize, 10, 60, 100] {
            let expected = (remaining as f64 + 3.0) * 0.5f64.powi(remaining as i32 + 2);
            let actual = shape_two.missing_mass_beyond(0.0, 1.0, remaining).unwrap();
            assert!((actual / expected - 1.0).abs() < 1e-12, "{remaining}: {actual} != {expected}");
        }
    }

    #[test]
    fn missing_mass_beyond_is_the_untruncated_tail() {
        let prior=CountPrior{mean:24.5,dispersion:3.9};
        assert_eq!(prior.missing_mass_beyond(3.0,0.0,0).unwrap(),0.0,"at level zero nothing is missing");
        let (shape,ratio)=(3.9+3.0,0.5*prior.ratio());
        assert!((prior.missing_mass_beyond(3.0,0.5,0).unwrap()-(1.0-(1.0-ratio).powf(shape))).abs()<1e-12);
        assert!(prior.missing_mass_beyond(3.0,0.5,4000).unwrap()<1e-12,"a long support holds nearly all mass");
        assert!((prior.missing_mean(0.0,1.0).unwrap()-24.5).abs()<1e-12,"at level one with nothing filled the mean is the prior's");
        assert!(prior.missing_log_weights(-1.0,0.5,2).is_err()&&prior.missing_log_weights(1.0,1.5,2).is_err());
    }
}

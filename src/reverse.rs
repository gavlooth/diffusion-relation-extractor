//! One adaptive reverse step on a document's materialized slots. Slot IDs are creation ranks:
//! EMPTY is a local, revisable relation value, never a suffix or a list-length observation.
use std::collections::{BTreeMap,BTreeSet};
use rand::Rng;
use dre_relations::chain_circuit::{CHAIN_FIELDS,DocumentSample,FieldRef,RELATION};
use dre_relations::slot_born::SlotBirthPlan;

/// The value of a field: a positive value (a relation, or a canonical endpoint boundary or NONE),
/// or ∅ (EMPTY / ⊥).
#[derive(Debug,Clone,Copy,PartialEq,Eq,PartialOrd,Ord)]
pub(crate) enum FieldValue {Empty,Value(usize)}


/// What the call's circuit answers for one document (plan §B1 `ChainCall`, one document).
pub(crate) trait CallLaw {
    /// x̂ ∼ C_k(· | condition), agreeing with every revealed value.
    fn draw(&mut self,condition:&Condition)->Result<DocumentSample,String>;
    /// The value of `field` in the last draw `draw`: its coordinate unless the law completes
    /// coordinates to values (endpoint tokens to canonical boundaries by the byte inside the token).
    fn value(&self,draw:&DocumentSample,field:FieldRef)->FieldValue;
    /// Proposal log probabilities and held-row leave-one-out scores, including local EMPTY.
    fn scores(&mut self,condition:&Condition,draw:&DocumentSample,hidden:&[FieldRef],revealed:&[FieldRef])
        ->Result<(Vec<f64>,Vec<f64>),String>;
    /// δ_i of Eq. (12) for each candidate, given `condition` (the call's starting condition, the one
    /// the draw used).
    fn dependence(&mut self,condition:&Condition,draw:&DocumentSample,candidates:&[FieldRef])->Result<Vec<f64>,String>;
}

/// Exact local observations, using canonical boundaries (not token aliases).
#[derive(Debug,Clone,PartialEq,Eq,Default)]
pub(crate) struct Condition {
    pub values:BTreeMap<FieldRef,usize>,
    pub empty_slots:BTreeSet<usize>,
    pub inactive_endpoints:BTreeSet<FieldRef>,
}

/// One document's state on one trajectory.
#[derive(Debug,Clone,PartialEq)]
pub(crate) struct TrajectoryState {
    /// One birth level per creation rank (supplied initial slots exist at level one).
    birth_levels:Vec<f64>,
    /// Simplification X24 (design choice; extra adaptation, not necessary): each field's sampled forward
    /// reveal coordinate persists across re-masking rather than being redrawn.
    /// H113: each field's forward reveal level r (design §1: hidden at level t iff r < t), drawn
    /// once when its slot is materialised and kept through deferral, reveal and re-masking. One
    /// lifetime tau per slot, r = tau (1 - u) per field (`slot_reveal_levels`). Supplied fields
    /// never compete and carry NaN.
    reveal_levels:Vec<[f64;CHAIN_FIELDS]>,
    pub slots:usize,
    supplied:BTreeMap<FieldRef,FieldValue>,
    revealed:BTreeMap<FieldRef,FieldValue>,
    /// The score each revealed field had when it was committed (c_i), for the re-masking report.
    pub committed_scores:BTreeMap<FieldRef,f64>,
    /// The value each field had when it was last re-masked.
    pub remasked_values:BTreeMap<FieldRef,FieldValue>,
}

/// The forward law of one slot's five reveal levels given its lifetime's range (design §1): one
/// lifetime tau = high - (high - low) u0 in (low, high], then r_f = tau (1 - u_f) in (0, tau] for
/// each field, independent given tau. A newborn of the call from t to t' has (low, high) = (t', t];
/// an initial slot materialised at level one has tau = 1 (high = low = 1).
pub(crate) fn slot_reveal_levels(low:f64,high:f64,uniforms:[f64;CHAIN_FIELDS+1])->[f64;CHAIN_FIELDS] {
    let tau=high-(high-low)*uniforms[0];
    std::array::from_fn(|field|tau*(1.0-uniforms[field+1]))
}

impl TrajectoryState {
    /// Supplied slots exist at level one; their unsupplied fields draw r ~ U(0, 1] with `rng`.
    pub(crate) fn new(supplied:BTreeMap<FieldRef,FieldValue>,rng:&mut impl Rng)->Result<Self,String> {
        let mut slots=0;
        let mut empty=BTreeSet::new();
        let mut positive=BTreeSet::new();
        for (&field,&value) in &supplied {
            if field.field>=CHAIN_FIELDS {return Err("supplied field outside slot".into());}
            slots=slots.max(field.slot.checked_add(1).ok_or("supplied slot ID overflow")?);
            match value {FieldValue::Empty=>empty.insert(field.slot),FieldValue::Value(_)=>positive.insert(field.slot)};
        }
        if !empty.is_disjoint(&positive) {return Err("supplied EMPTY contradicts a positive field of its slot".into());}
        let reveal_levels=(0..slots).map(|slot|{
            let levels=slot_reveal_levels(1.0,1.0,std::array::from_fn(|_|rng.random::<f64>()));
            std::array::from_fn(|field|if supplied.contains_key(&FieldRef{slot,field}) {f64::NAN} else {levels[field]})
        }).collect();
        Ok(Self{slots,birth_levels:vec![1.0;slots],reveal_levels,supplied,revealed:BTreeMap::new(),
            committed_scores:BTreeMap::new(),remasked_values:BTreeMap::new()})
    }

    /// Appends the plan's newborns, each with its reveal levels drawn by the forward order-statistic
    /// law between the plan's next level and its birth level (H123): lifetimes τ_0 ≥ … ≥ τ_{B-1}
    /// drawn i.i.d. in (next_level, birth_level] and sorted descending, then r_f = τ(1 - u_f).
    pub(crate) fn append_births(&mut self,plan:&SlotBirthPlan,rng:&mut impl Rng)->Result<(),String> {
        if plan.first_newborn_id!=self.slots {return Err("birth plan belongs to a different pre-opening state".into());}
        self.slots=self.slots.checked_add(plan.newborn_count).ok_or("birth ID overflow")?;
        self.birth_levels.resize(self.slots,plan.birth_level);
        let mut lifetimes=(0..plan.newborn_count)
            .map(|_|plan.birth_level-(plan.birth_level-plan.next_level)*rng.random::<f64>())
            .collect::<Vec<_>>();
        lifetimes.sort_unstable_by(|a,b|b.total_cmp(a));
        for tau in lifetimes {
            self.reveal_levels.push(std::array::from_fn(|_|tau*(1.0-rng.random::<f64>())));
        }
        Ok(())
    }

    /// The stored reveal level of `field` (NaN for a supplied field).
    pub(crate) fn reveal_level(&self,field:FieldRef)->f64 {self.reveal_levels[field.slot][field.field]}

    /// The hidden fields: unsupplied, unrevealed, and not an endpoint of a slot closed EMPTY.
    fn hidden_fields(&self)->impl Iterator<Item=FieldRef>+'_ {
        let closed=self.condition().empty_slots;
        (0..self.slots).flat_map(|slot|(0..CHAIN_FIELDS).map(move |field|FieldRef{slot,field}))
            .filter(move |&at|self.value(at).is_none()&&!(at.field!=RELATION&&closed.contains(&at.slot)))
    }

    /// The smallest reveal level over the hidden fields; `None` when no field is hidden. The
    /// opening rule's stop reads it (H113).
    pub(crate) fn lowest_hidden_level(&self)->Option<f64> {
        self.hidden_fields().map(|at|self.reveal_level(at)).reduce(f64::min)
    }

    fn value(&self,field:FieldRef)->Option<FieldValue> {
        self.supplied.get(&field).or_else(||self.revealed.get(&field)).copied()
    }

    pub(crate) fn reveal(&mut self,field:FieldRef,value:FieldValue,score:f64)->Result<(),String> {
        if field.slot>=self.slots || field.field>=CHAIN_FIELDS {return Err("prediction outside materialized fields".into());}
        if self.value(field).is_some() {return Err("prediction cannot replace a supplied or revealed field".into());}
        if (0..CHAIN_FIELDS).filter_map(|i|self.value(FieldRef{field:i,..field}))
            .any(|other|(other==FieldValue::Empty)!=(value==FieldValue::Empty)) {
            return Err("predicted field contradicts another field of the same slot".into());
        }
        self.revealed.insert(field,value);self.committed_scores.insert(field,score);Ok(())
    }

    pub(crate) fn condition(&self)->Condition {
        let mut result=Condition::default();
        for (&field,&value) in self.supplied.iter().chain(&self.revealed) {
            match value {
                FieldValue::Value(v)=>{result.values.insert(field,v);}
                FieldValue::Empty if field.field==RELATION=>{result.empty_slots.insert(field.slot);}
                FieldValue::Empty=>{result.inactive_endpoints.insert(field);}
            }
        }
        result
    }
}

/// What one call did to one document, for the per-call report.
#[derive(Debug,Clone,Default,PartialEq)]
pub(crate) struct CallReport {
    /// Number of hidden fields, due fields (stored reveal level at or above the next level), the
    /// call's marks (due fields that may be proposed) and revisable predicted fields.
    pub hidden:usize,pub due:usize,pub width:usize,pub revealed:usize,
    /// Fields re-masked, of them positive values; candidates 𝒞; committed; deferred.
    pub remasked:Vec<FieldRef>,pub remasked_positive:usize,pub candidates:usize,
    pub committed:Vec<(FieldRef,FieldValue)>,pub deferred:usize,
    /// Locally closed slots.
    pub empty_commits:usize,
    /// Committed fields an earlier call had re-masked: with another value, with the same one.
    pub returned_changed:usize,pub returned_same:usize,
    /// δ over 𝒞: sum and maximum; δ of the committed fields: sum.
    pub dependence_sum:f64,pub dependence_max:f64,pub committed_dependence_sum:f64,
    /// Re-masking competition: kept fields (count, Σ score at commit, Σ r_f now) and the same
    /// for the re-masked fields; candidates' Σ c_i.
    pub kept_fields:usize,pub kept_commit_sum:f64,pub kept_now_sum:f64,
    pub remasked_commit_sum:f64,pub remasked_now_sum:f64,pub candidate_sum:f64,
    /// Hidden fields whose drawn value is positive; the largest c_i among them and among the
    /// hidden ∅ fields; the score of the last place.
    pub positive_hidden:usize,pub best_positive:Option<f64>,pub best_empty:Option<f64>,pub place_cutoff:Option<f64>,
    /// Logging only: the held predictions at the call's start with this call's held-row scores
    /// r_f, and the candidates the dependence check selected (fallback included) with c_i.
    pub held:Vec<(FieldRef,f64)>,pub selected:Vec<(FieldRef,f64)>,
}

/// Draw once from the second-pass joint. The marks are the due fields: a hidden field is due when
/// its stored reveal level is at or above the call's next level (H113; at the last call every
/// hidden field), and it stays due until it commits, so a deferred or re-masked field competes
/// again at the next call without a new draw. The dependence check (S2 Eq. (12)) reads the
/// condition the draw used; then the held predictions compete with the selected candidates for
/// their places by held-row confidence, so a held field is re-masked only for a candidate that
/// commits. Every selected candidate commits; supplied values never compete.
pub(crate) fn reverse_call(state:&mut TrajectoryState,law:&mut impl CallLaw,births:&SlotBirthPlan,
    threshold:f64)->Result<CallReport,String> {
    if births.first_newborn_id.checked_add(births.newborn_count)!=Some(state.slots)
        || state.birth_levels[births.first_newborn_id..].iter().any(|&t|t!=births.birth_level) {
        return Err("reverse call does not match appended births".into());
    }
    let condition=state.condition();
    let draw=law.draw(&condition)?;
    if draw.facts.len()!=state.slots {return Err("joint draw must contain every materialized slot".into());}
    for (&field,&value) in state.supplied.iter().chain(&state.revealed) {
        if law.value(&draw,field)!=value {return Err(format!("joint draw contradicts slot {} field {}",field.slot,field.field));}
    }
    let last=births.next_level==0.0;
    let revealed=state.revealed.keys().copied().collect::<Vec<_>>();
    let mut report=CallReport{revealed:revealed.len(),..Default::default()};
    let mut marked=Vec::new();
    for slot in 0..state.slots {
        let newborn=slot>=births.first_newborn_id;
        for field in 0..CHAIN_FIELDS {
            let at=FieldRef{slot,field};
            if state.value(at).is_some() || field!=RELATION && condition.empty_slots.contains(&slot) {continue;}
            report.hidden+=1;
            if !(last || state.reveal_level(at)>=births.next_level) {continue;}
            report.due+=1;
            let value=law.value(&draw,at);
            // ⊥ is structural: only a relation draw closes the slot. A newborn has no
            // predicted EMPTY reveal on its creation call; even a terminal readout reads the
            // actual joint draw, not an invented positive value or a persistent closure.
            if value==FieldValue::Empty && (field!=RELATION || newborn) {continue;}
            marked.push(at);
        }
    }
    report.width=marked.len();
    // Simplification X26 (mixed basis): S2 completes the block at `k=M`; this design's own
    // slot-born terminal timing commits marked fields from one joint draw without ordinary ranking.
    if last {
        for field in marked {commit(state,&mut report,field,law.value(&draw,field),0.0)?;}
        return Ok(report);
    }
    let (confidence,remask)=law.scores(&condition,&draw,&marked,&revealed)?;
    if confidence.len()!=marked.len() || remask.len()!=revealed.len() || confidence.iter().chain(&remask).any(|s|s.is_nan()) {
        return Err("invalid proposal or held-row scores".into());
    }
    for (&field,&score) in marked.iter().zip(&confidence) {
        let best=if law.value(&draw,field)==FieldValue::Empty {&mut report.best_empty}
            else {report.positive_hidden+=1;&mut report.best_positive};
        *best=Some(best.map_or(score,|v|v.max(score)));
    }
    report.held=revealed.iter().copied().zip(remask.iter().copied()).collect();
    // Every mark is a candidate, by confidence then field order.
    let mut candidates=marked.iter().copied().zip(confidence).collect::<Vec<_>>();
    candidates.sort_by(|a,b|b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    report.candidates=candidates.len();
    report.candidate_sum=candidates.iter().map(|(_,score)|score).sum();
    let fields=candidates.iter().map(|&(field,_)|field).collect::<Vec<_>>();
    // δ under the condition the draw and the scores used (S2 Algorithm 3 line 7, Eq. (12)).
    let dependence=if fields.len()>1 {law.dependence(&condition,&draw,&fields)?} else {vec![0.0;fields.len()]};
    if dependence.len()!=fields.len()||dependence.iter().any(|value|value.is_nan()) {
        return Err("dependence scores do not match the candidates or are not numbers".into());
    }
    report.dependence_sum=dependence.iter().sum();
    report.dependence_max=dependence.iter().copied().fold(0.0,f64::max);
    // Lowest δ first, then the higher confidence, then field order: the fallback when no δ < τ.
    let lowest=(0..fields.len()).min_by(|&a,&b|dependence[a].total_cmp(&dependence[b])
        .then(candidates[b].1.total_cmp(&candidates[a].1)).then(fields[a].cmp(&fields[b])));
    // Simplification X01 (design choice): use S2's δ-threshold rule, with one minimum-δ fallback when none qualifies; τ is the configured 0.05 placeholder, not an approximate dependence query.
    let mut chosen=(0..fields.len()).filter(|&i|dependence[i]<threshold).collect::<Vec<_>>();
    if chosen.is_empty() {chosen.extend(lowest);}
    report.deferred=fields.len()-chosen.len();
    report.committed_dependence_sum=chosen.iter().map(|&i|dependence[i]).sum();
    report.selected=chosen.iter().map(|&i|(fields[i],candidates[i].1)).collect();
    // Simplification X25 (H110 project design, restored in H124 after H123's temperature-0.1 Bayes
    // LOO revision was killed): held predictions compete with selected candidates; prior commits
    // may be re-masked below the held-row cutoff. The held predictions keep the first |held| places
    // of held ∪ selected (held first at equal score, then field order); the ones outside are
    // re-masked.
    let mut ranked=revealed.iter().zip(remask).map(|(&field,score)|(score,true,field))
        .chain(chosen.iter().map(|&i|(candidates[i].1,false,fields[i]))).collect::<Vec<_>>();
    ranked.sort_by(|a,b|b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
    report.place_cutoff=revealed.len().checked_sub(1).map(|i|ranked[i].0);
    for (i,(score,already,field)) in ranked.into_iter().enumerate() {
        if !already {continue;}
        let old_score=state.committed_scores[&field];
        if i<revealed.len() {
            report.kept_fields+=1;report.kept_commit_sum+=old_score;report.kept_now_sum+=score;
        } else {
            let value=state.revealed.remove(&field).expect("predicted field");
            state.committed_scores.remove(&field);
            report.remasked_commit_sum+=old_score;report.remasked_now_sum+=score;
            report.remasked_positive+=usize::from(value!=FieldValue::Empty);
            state.remasked_values.insert(field,value);report.remasked.push(field);
        }
    }
    // Every selected candidate commits, also one ranked below the last place.
    for i in chosen {commit(state,&mut report,fields[i],law.value(&draw,fields[i]),candidates[i].1)?;}
    Ok(report)
}

fn commit(state:&mut TrajectoryState,report:&mut CallReport,field:FieldRef,value:FieldValue,score:f64)->Result<(),String> {
    state.reveal(field,value,score)?;
    if let Some(old)=state.remasked_values.remove(&field) {
        if old==value {report.returned_same+=1;} else {report.returned_changed+=1;}
    }
    if value==FieldValue::Empty && field.field==RELATION {report.empty_commits+=1;}
    report.committed.push((field,value));
    Ok(())
}

#[cfg(test)]
#[path="reverse_tests.rs"]
mod tests;

#[cfg(test)]
#[path="reverse_order_tests.rs"]
mod order_tests;

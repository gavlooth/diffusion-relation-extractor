//! One adaptive reverse step on a document's materialized slots. Slot IDs are creation ranks:
//! EMPTY is a local, revisable relation value, never a suffix or a list-length observation.
use std::collections::{BTreeMap,BTreeSet};
use rand::Rng;
use dre_relations::chain_circuit::{CHAIN_FIELDS,DocumentSample,FieldRef,RELATION};
use dre_relations::slot_born::{OpeningKind,SlotBirthPlan};

pub(crate) fn reveal_level_range(levels:impl Iterator<Item=f64>)->Option<(f64,f64)> {
    levels.map(|level|(level,level)).reduce(|(min,max),(level,_)|(min.min(level),max.max(level)))
}

/// The value of a field: a positive value (a relation, or a canonical endpoint boundary or NONE),
/// or ∅ (EMPTY / ⊥).
#[derive(Debug,Clone,Copy,PartialEq,Eq,PartialOrd,Ord)]
pub(crate) enum FieldValue {Empty,Value(usize)}


/// What the call's circuit answers for one document (plan §B1 `ChainCall`, one document).
#[cfg(test)]
pub(crate) trait CallLaw {
    /// x̂ ∼ C_k(· | condition), agreeing with every revealed value.
    fn draw(&mut self,condition:&Condition)->Result<DocumentSample,String>;
    /// The value of `field` in the last draw `draw`: its coordinate unless the law completes
    /// coordinates to values (endpoint tokens to canonical boundaries by the byte inside the token).
    fn value(&self,draw:&DocumentSample,field:FieldRef)->FieldValue;
    /// Proposal log probabilities for the due fields under the draw's condition.
    fn scores(&mut self,condition:&Condition,draw:&DocumentSample,hidden:&[FieldRef])->Result<Vec<f64>,String>;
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
            remasked_values:BTreeMap::new()})
    }

    /// Appends the plan's newborns, each with its reveal levels drawn by the forward law between
    /// the plan's next level and its birth level (`slot_reveal_levels`).
    pub(crate) fn append_births(&mut self,plan:&SlotBirthPlan,rng:&mut impl Rng)->Result<(),String> {
        if plan.first_newborn_id!=self.slots {return Err("birth plan belongs to a different pre-opening state".into());}
        self.slots=self.slots.checked_add(plan.newborn_count).ok_or("birth ID overflow")?;
        self.birth_levels.resize(self.slots,plan.birth_level);
        for _ in 0..plan.newborn_count {
            self.reveal_levels.push(slot_reveal_levels(plan.next_level,plan.birth_level,std::array::from_fn(|_|rng.random::<f64>())));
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

    /// The minimum and maximum reveal levels of eligible hidden fields.
    pub(crate) fn hidden_reveal_levels(&self)->Option<(f64,f64)> {
        reveal_level_range(self.hidden_fields().map(|at|self.reveal_level(at)))
    }

    fn value(&self,field:FieldRef)->Option<FieldValue> {
        self.supplied.get(&field).or_else(||self.revealed.get(&field)).copied()
    }

    pub(crate) fn reveal(&mut self,field:FieldRef,value:FieldValue)->Result<(),String> {
        if field.slot>=self.slots || field.field>=CHAIN_FIELDS {return Err("prediction outside materialized fields".into());}
        if self.value(field).is_some() {return Err("prediction cannot replace a supplied or revealed field".into());}
        if (0..CHAIN_FIELDS).filter_map(|i|self.value(FieldRef{field:i,..field}))
            .any(|other|(other==FieldValue::Empty)!=(value==FieldValue::Empty)) {
            return Err("predicted field contradicts another field of the same slot".into());
        }
        self.revealed.insert(field,value);Ok(())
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

    pub(crate) fn has_predictions(&self)->bool { !self.revealed.is_empty() }

    /// H139 reads existing predictions before births and before deciding to stop.
    /// A predicted EMPTY relation can reopen. Supplied fields stay fixed.
    pub(crate) fn plan_revisions(&self,births:&SlotBirthPlan,
        mut logit_of:impl FnMut(FieldRef)->f64)->Result<CallReport,String>{
        if births.first_newborn_id!=self.slots {
            return Err("revision plan does not match the pre-opening slots".into());
        }
        let mut report=CallReport::default();
        for (&field,&value) in &self.revealed {
            let logit=logit_of(field);
            if !logit.is_finite() {return Err("nonfinite held revision logit".into());}
            report.held_remask_logits.push((field,logit));
            // Equal-cost error prediction reopens when P(wrong) exceeds P(correct).
            if logit>0.0 {
                report.remasked.push(field);
                report.remasked_logit_sum+=logit;
                report.remasked_positive+=usize::from(value!=FieldValue::Empty);
            } else {
                report.kept_fields+=1;
                report.kept_remask_logit_sum+=logit;
            }
        }
        Ok(report)
    }

    pub(crate) fn apply_revisions(&mut self,report:&CallReport) {
        for &field in &report.remasked {
            let value=self.revealed.remove(&field).expect("planned revision of a held prediction");
            self.remasked_values.insert(field,value);
        }
    }
}

pub(crate) fn continue_after_revisions(births:&mut SlotBirthPlan,report:&CallReport,at_call_cap:bool) {
    if !births.terminal || report.remasked.is_empty() {return;}
    let next=births.birth_level/2.0;
    if at_call_cap {
        births.terminal=false;
        births.cap_terminal=true;
    }else if next>0.0 {
        births.kind=OpeningKind::Continue;
        births.next_level=next;
        births.terminal=false;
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
    /// Returned fields after re-masking: with another value, with the same one.
    pub returned_changed:usize,pub returned_same:usize,
    /// δ over 𝒞: sum and maximum; δ of the committed fields: sum.
    pub dependence_sum:f64,pub dependence_max:f64,pub committed_dependence_sum:f64,
    pub kept_fields:usize,pub kept_remask_logit_sum:f64,pub remasked_logit_sum:f64,pub candidate_sum:f64,
    /// Hidden fields whose drawn value is positive; the largest c_i among them and among the
    /// hidden ∅ fields.
    pub positive_hidden:usize,pub best_positive:Option<f64>,pub best_empty:Option<f64>,
    /// Logging only: held-prediction revision logits and selected proposal log probabilities.
    pub held_remask_logits:Vec<(FieldRef,f64)>,pub selected:Vec<(FieldRef,f64)>,
}

/// The marks from one draw of the second-pass joint. A hidden field is due when
/// its stored reveal level is at or above the call's next level (H113; at the last call every
/// hidden field), and it stays due until it commits, so a deferred or re-masked field competes
/// as soon as its stored level makes it due. The draw, proposal scores and dependence check
/// (S2 Eq. (12)) share the condition after pre-opening revisions. Every selected candidate
/// commits and supplied observations stay fixed.
pub(crate) struct ReverseMarks {
    fields:Vec<FieldRef>,
    last:bool,
    report:CallReport,
}

impl ReverseMarks {
    pub(crate) fn new(state:&TrajectoryState,condition:&Condition,draw:&DocumentSample,
        births:&SlotBirthPlan,mut report:CallReport,value:impl Fn(FieldRef)->FieldValue)->Result<Self,String> {
        if births.first_newborn_id.checked_add(births.newborn_count)!=Some(state.slots)
            || state.birth_levels[births.first_newborn_id..].iter().any(|&t|t!=births.birth_level) {
            return Err("reverse call does not match appended births".into());
        }
        if draw.facts.len()!=state.slots {return Err("joint draw must contain every materialized slot".into());}
        for (&field,&held) in state.supplied.iter().chain(&state.revealed) {
            if value(field)!=held {return Err(format!("joint draw contradicts slot {} field {}",field.slot,field.field));}
        }
        let last=births.next_level==0.0;
        report.revealed=state.revealed.len()+report.remasked.len();
        let mut marked=Vec::new();
        for slot in 0..state.slots {
            let newborn=slot>=births.first_newborn_id;
            for field in 0..CHAIN_FIELDS {
                let at=FieldRef{slot,field};
                if state.value(at).is_some() || field!=RELATION && condition.empty_slots.contains(&slot) {continue;}
                report.hidden+=1;
                if !(last || state.reveal_level(at)>=births.next_level) {continue;}
                report.due+=1;
                let drawn=value(at);
                // ⊥ is structural: only a relation draw closes the slot. A newborn has no
                // predicted EMPTY reveal on its creation call; even a terminal readout reads the
                // actual joint draw, not an invented positive value or a persistent closure.
                if drawn==FieldValue::Empty && (field!=RELATION || newborn) {continue;}
                marked.push(at);
            }
        }
        report.width=marked.len();
        Ok(Self{fields:marked,last,report})
    }

    pub(crate) fn score_fields(&self)->&[FieldRef] {
        if self.last {&[]} else {&self.fields}
    }

    pub(crate) fn rank(self,slots:usize,confidence:Vec<f64>,value:impl Fn(FieldRef)->FieldValue)
        ->Result<ReverseCandidates,String> {
        let Self{fields:marked,last,mut report}=self;
        // Simplification X26 (mixed basis): S2 completes the block at `k=M`; this design's own
        // slot-born terminal timing commits marked fields from one joint draw without ordinary ranking.
        if last {
            return Ok(ReverseCandidates{fields:marked,confidence,last,report});
        }
        if confidence.len()!=marked.len() || confidence.iter().any(|score|score.is_nan()) {
            return Err("invalid proposal log probabilities".into());
        }
        for (&field,&score) in marked.iter().zip(&confidence) {
            let best=if value(field)==FieldValue::Empty {&mut report.best_empty}
                else {report.positive_hidden+=1;&mut report.best_positive};
            *best=Some(best.map_or(score,|v|v.max(score)));
        }
        // Keep the highest-confidence mark per slot, breaking ties by field order.
        let mut candidates=marked.iter().copied().zip(confidence).collect::<Vec<_>>();
        candidates.sort_by(|a,b|b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut slot_has_candidate=vec![false;slots];
        candidates.retain(|(field,_)| !std::mem::replace(&mut slot_has_candidate[field.slot],true));
        report.candidates=candidates.len();
        report.candidate_sum=candidates.iter().map(|(_,score)|score).sum();
        let (fields,confidence)=candidates.into_iter().unzip();
        Ok(ReverseCandidates{fields,confidence,last,report})
    }
}

pub(crate) struct ReverseCandidates {
    fields:Vec<FieldRef>,
    confidence:Vec<f64>,
    last:bool,
    report:CallReport,
}

impl ReverseCandidates {
    pub(crate) fn dependence_fields(&self)->&[FieldRef] {
        if !self.last && self.fields.len()>1 {&self.fields} else {&[]}
    }

    pub(crate) fn commit(self,state:&mut TrajectoryState,dependence:&[f64],threshold:f64,
        value:impl Fn(FieldRef)->FieldValue)->Result<CallReport,String> {
        let Self{fields,confidence,last,mut report}=self;
        if last {
            for field in fields {commit(state,&mut report,field,value(field))?;}
            return Ok(report);
        }
        let dependence=if fields.len()<=1 {&[0.0][..fields.len()]} else {dependence};
        if dependence.len()!=fields.len()||dependence.iter().any(|value|value.is_nan()) {
            return Err("dependence scores do not match the candidates or are not numbers".into());
        }
        report.dependence_sum=dependence.iter().sum();
        report.dependence_max=dependence.iter().copied().fold(0.0,f64::max);
        // Lowest δ first, then the higher confidence, then field order: the fallback when no δ < τ.
        let lowest=(0..fields.len()).min_by(|&a,&b|dependence[a].total_cmp(&dependence[b])
            .then(confidence[b].total_cmp(&confidence[a])).then(fields[a].cmp(&fields[b])));
        // Simplification X01 (design choice): use S2's δ-threshold rule, with one minimum-δ fallback when none qualifies; τ is the configured 0.05 placeholder, not an approximate dependence query.
        let mut chosen=(0..fields.len()).filter(|&i|dependence[i]<threshold).collect::<Vec<_>>();
        if chosen.is_empty() {chosen.extend(lowest);}
        report.deferred=report.width-chosen.len();
        report.committed_dependence_sum=chosen.iter().map(|&i|dependence[i]).sum();
        report.selected=chosen.iter().map(|&i|(fields[i],confidence[i])).collect();
        for i in chosen {commit(state,&mut report,fields[i],value(fields[i]))?;}
        Ok(report)
    }
}

#[cfg(test)]
pub(crate) fn reverse_call(state:&mut TrajectoryState,law:&mut impl CallLaw,births:&SlotBirthPlan,
    threshold:f64,report:CallReport)->Result<CallReport,String> {
    let condition=state.condition();
    let draw=law.draw(&condition)?;
    let marks=ReverseMarks::new(state,&condition,&draw,births,report,|field|law.value(&draw,field))?;
    let scores=if marks.last {Vec::new()} else {law.scores(&condition,&draw,marks.score_fields())?};
    let candidates=marks.rank(state.slots,scores,|field|law.value(&draw,field))?;
    let fields=candidates.dependence_fields();
    let dependence=if fields.is_empty() {Vec::new()} else {law.dependence(&condition,&draw,fields)?};
    candidates.commit(state,&dependence,threshold,|field|law.value(&draw,field))
}

fn commit(state:&mut TrajectoryState,report:&mut CallReport,field:FieldRef,value:FieldValue)->Result<(),String> {
    state.reveal(field,value)?;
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

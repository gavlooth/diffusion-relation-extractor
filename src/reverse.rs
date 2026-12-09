//! One adaptive reverse step on a document's materialized slots. Slot IDs are creation ranks:
//! EMPTY is a local, revisable relation value, never a suffix or a list-length observation.
use std::collections::{BTreeMap,BTreeSet};
use rand::Rng;
use dre_relations::chain_circuit::{CHAIN_FIELDS,DocumentSample,FieldRef,RELATION};
use dre_relations::coupled_revision::{CoupledAction,UnitKind};
use dre_relations::slot_born::SlotBirthPlan;

pub(crate) fn reveal_level_range(levels:impl Iterator<Item=f64>)->Option<(f64,f64)> {
    levels.map(|level|(level,level)).reduce(|(min,max),(level,_)|(min.min(level),max.max(level)))
}

/// The value of a field: a positive value (a relation, or a canonical endpoint boundary or NONE),
/// or ∅ (EMPTY / ⊥).
#[derive(Debug,Clone,Copy,PartialEq,Eq,PartialOrd,Ord)]
pub(crate) enum FieldValue {Empty,Value(usize)}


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
        Ok(Self{slots,birth_levels:vec![1.0;slots],reveal_levels,supplied,revealed:BTreeMap::new()})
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

    /// The due fields of every slot at a call to `births.next_level`: the hidden fields whose stored
    /// reveal level is at or above it, every hidden field on the last call. Only the stored state
    /// and levels decide, never a drawn value, so the fields a call chooses from are fixed before
    /// its joint draw.
    pub(crate) fn due_fields(&self,births:&SlotBirthPlan)->Vec<[bool;CHAIN_FIELDS]> {
        let last=births.next_level==0.0;
        (0..self.slots).map(|slot|{
            let closed=self.value(FieldRef{slot,field:RELATION})==Some(FieldValue::Empty);
            std::array::from_fn(|field|{
                let at=FieldRef{slot,field};
                self.value(at).is_none()&&!(field!=RELATION&&closed)&&(last||self.reveal_level(at)>=births.next_level)
            })
        }).collect()
    }

    fn value(&self,field:FieldRef)->Option<FieldValue> {
        self.supplied.get(&field).or_else(||self.revealed.get(&field)).copied()
    }

    /// Which of a slot's five fields hold a value, supplied or revealed.
    pub(crate) fn held(&self,slot:usize)->[bool;CHAIN_FIELDS] {
        std::array::from_fn(|field|self.value(FieldRef{slot,field}).is_some())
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

    pub(crate) fn coupled_release(&self, slot: usize, action: CoupledAction) -> Option<CoupledRelease> {
        if slot >= self.slots {
            return None;
        }
        let fields = match action {
            CoupledAction::SubjectPair => 1..3,
            CoupledAction::ObjectPair => 3..CHAIN_FIELDS,
            CoupledAction::WholeFact => 0..CHAIN_FIELDS,
        };
        if action != CoupledAction::WholeFact
            && !matches!(self.value(FieldRef { slot, field: RELATION }), Some(FieldValue::Value(_)))
        {
            return None;
        }
        let members: [bool; CHAIN_FIELDS] = std::array::from_fn(|field| {
            fields.contains(&field) && !self.supplied.contains_key(&FieldRef { slot, field })
        });
        let old = std::array::from_fn(|field| {
            if members[field] { self.revealed.get(&FieldRef { slot, field }).copied() } else { None }
        });
        old.iter().any(Option::is_some).then_some(CoupledRelease { slot, action, old })
    }

    pub(crate) fn release_coupled(&mut self, releases: &[CoupledRelease]) -> CallReport {
        let mut report = CallReport::default();
        for release in releases {
            report.revised_units[release.action_index()] += 1;
            for (field, old) in release.old.iter().copied().enumerate() {
                if let Some(old) = old {
                    let at = FieldRef { slot: release.slot, field };
                    debug_assert_eq!(self.revealed.get(&at), Some(&old));
                    self.revealed.remove(&at);
                    report.remasked.push(at);
                    report.remasked_positive += usize::from(old != FieldValue::Empty);
                }
            }
        }
        report.kept_fields = self.revealed.len();
        report
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CoupledRelease {
    pub slot: usize,
    pub action: CoupledAction,
    pub old: [Option<FieldValue>; CHAIN_FIELDS],
}

impl CoupledRelease {
    fn action_index(&self) -> usize {
        match self.action {
            CoupledAction::SubjectPair => 0,
            CoupledAction::ObjectPair => 1,
            CoupledAction::WholeFact => 2,
        }
    }

    pub(crate) fn kind(&self) -> UnitKind {
        match self.action {
            CoupledAction::SubjectPair => UnitKind::SubjectPair,
            CoupledAction::ObjectPair => UnitKind::ObjectPair,
            CoupledAction::WholeFact => UnitKind::WholeFact,
        }
    }
}

/// What one call did to one document, for the per-call report.
#[derive(Debug,Clone,Default,PartialEq)]
pub(crate) struct CallReport {
    /// Number of hidden fields, due fields (stored reveal level at or above the next level) and
    /// revisable predicted fields.
    pub hidden:usize,pub due:usize,pub revealed:usize,
    /// Fields re-masked, of them positive values; committed; due fields the keep network deferred.
    pub remasked:Vec<FieldRef>,pub remasked_positive:usize,
    pub committed:Vec<(FieldRef,FieldValue)>,pub deferred:usize,
    /// Locally closed slots.
    pub empty_commits:usize,
    /// Chosen fields not revealed because their slot's draw was EMPTY: endpoint fields, and the
    /// relation of a newborn slot before the last call.
    pub empty_skipped_endpoints:usize,pub empty_skipped_relations:usize,
    /// Returned fields after re-masking: with another value, with the same one.
    pub returned_changed:usize,pub returned_same:usize,
    pub kept_fields:usize,
    pub revised_units:[usize;3],
    pub drawn_same_units:usize,pub drawn_changed_units:usize,
    pub committed_same_units:usize,pub committed_changed_units:usize,
    /// The keep logit of each field an ordinary call revealed.
    pub selected:Vec<(FieldRef,f32)>,
}

fn validate_reverse_draw(
    state: &TrajectoryState,
    draw: &DocumentSample,
    births: &SlotBirthPlan,
    value: &impl Fn(FieldRef) -> FieldValue,
) -> Result<(), String> {
    if births.first_newborn_id.checked_add(births.newborn_count) != Some(state.slots)
        || state.birth_levels[births.first_newborn_id..].iter().any(|&t| t != births.birth_level)
    {
        return Err("reverse call does not match appended births".into());
    }
    if draw.facts.len() != state.slots {
        return Err("joint draw must contain every materialized slot".into());
    }
    for (&field, &held) in state.supplied.iter().chain(&state.revealed) {
        if value(field) != held {
            return Err(format!("joint draw contradicts slot {} field {}", field.slot, field.field));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct CoupledMark {
    pub slot: usize,
    pub unit: UnitKind,
    pub members: [bool; CHAIN_FIELDS],
}

impl CoupledMark {
    fn fields(&self) -> impl Iterator<Item = FieldRef> + '_ {
        (0..CHAIN_FIELDS).filter(|&field| self.members[field])
            .map(|field| FieldRef { slot: self.slot, field })
    }
}

pub(crate) struct CoupledMarks {
    marks: Vec<CoupledMark>,
    first_newborn: usize,
    last: bool,
    report: CallReport,
}

impl CoupledMarks {
    /// One mark per due field, chosen from the stored state alone (`TrajectoryState::due_fields`).
    /// The draw only supplies values: it must agree with the held fields and give every field of a
    /// slot EMPTY or none.
    pub(crate) fn new(
        state: &TrajectoryState,
        draw: &DocumentSample,
        births: &SlotBirthPlan,
        mut report: CallReport,
        value: impl Fn(FieldRef) -> FieldValue,
    ) -> Result<Self, String> {
        validate_reverse_draw(state, draw, births, &value)?;
        let last = births.next_level == 0.0;
        report.revealed = state.revealed.len();
        report.hidden += state.hidden_fields().count();
        let mut marks = Vec::new();
        for (slot, due) in state.due_fields(births).into_iter().enumerate() {
            let drawn_empty = value(FieldRef { slot, field: RELATION }) == FieldValue::Empty;
            for field in 0..CHAIN_FIELDS {
                if (value(FieldRef { slot, field }) == FieldValue::Empty) != drawn_empty {
                    return Err(format!("joint draw mixes EMPTY and positive fields in slot {slot}"));
                }
            }
            for (field, unit) in [
                (RELATION, UnitKind::Relation),
                (1, UnitKind::SubjectStart),
                (2, UnitKind::SubjectEnd),
                (3, UnitKind::ObjectStart),
                (4, UnitKind::ObjectEnd),
            ] {
                if due[field] {
                    report.due += 1;
                    let members = std::array::from_fn(|member| member == field);
                    marks.push(CoupledMark { slot, unit, members });
                }
            }
        }
        Ok(Self { marks, first_newborn: births.first_newborn_id, last, report })
    }

    /// The marks an ordinary call decides by keep logit, one per due field. The last call keeps
    /// every due field and asks for no logit.
    pub(crate) fn ordinary_marks(&self) -> &[CoupledMark] {
        if self.last { &[] } else { &self.marks }
    }

    // ARCHITECTURAL DEVIATION (extra adaptation; owner 2026-12-08): S2 Algorithm 3 keeps the
    // proposals whose dependence is below a fixed threshold. Here the keep network decides (H165),
    // from the state and the circuit's marginals alone (H166).
    /// The call's commits. On an ordinary call a due field is chosen when its keep logit is
    /// positive, whatever the draw; the other due fields stay due, and a call may keep none. The
    /// last call chooses every due field. The draw gives the value of each chosen field; where the
    /// slot's draw is EMPTY the EMPTY mark rule applies unchanged: its endpoint fields, and a
    /// newborn slot's relation before the last call, are not revealed and are counted. `keep`
    /// holds one logit per `ordinary_marks` entry.
    pub(crate) fn plan_commit(
        self, keep: &[f32], value: impl Fn(FieldRef) -> FieldValue,
    ) -> Result<CallReport, String> {
        let Self { marks, first_newborn, last, mut report } = self;
        if !last && (keep.len() != marks.len() || keep.iter().any(|logit| logit.is_nan())) {
            return Err("invalid keep logits".into());
        }
        for (index, mark) in marks.iter().enumerate() {
            if !last && keep[index] <= 0.0 {
                report.deferred += 1;
                continue;
            }
            for field in mark.fields() {
                let drawn = value(field);
                if drawn == FieldValue::Empty && (field.field != RELATION || field.slot >= first_newborn && !last) {
                    if field.field == RELATION { report.empty_skipped_relations += 1 } else { report.empty_skipped_endpoints += 1 }
                    continue;
                }
                if !last { report.selected.push((field, keep[index])); }
                if drawn == FieldValue::Empty { report.empty_commits += 1; }
                report.committed.push((field, drawn));
            }
        }
        Ok(report)
    }
}

#[cfg(test)]
#[path="reverse_tests.rs"]
mod tests;

#[cfg(test)]
#[path="reverse_order_tests.rs"]
mod order_tests;

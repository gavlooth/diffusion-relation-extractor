//! One adaptive reverse step on a document's materialized slots. Slot IDs are creation ranks:
//! EMPTY is a local, revisable relation value, never a suffix or a list-length observation.
use std::collections::{BTreeMap,BTreeSet};
use dre_relations::chain_circuit::{CHAIN_FIELDS,DocumentSample,FieldRef,RELATION};
use dre_relations::coupled_revision::{CoupledAction,UnitKind};
use dre_relations::slot_born::SlotBirthPlan;

/// The unit each field is offered as, by field index.
const UNITS:[UnitKind;CHAIN_FIELDS]=[UnitKind::Relation,UnitKind::SubjectStart,UnitKind::SubjectEnd,UnitKind::ObjectStart,UnitKind::ObjectEnd];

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

/// The keep network's memory of one trajectory's slots (H168), by slot creation index: each
/// slot's recurrent state after its latest ordinary call and its decision on each field there
/// (1 kept, -1 deferred, 0 not offered). A slot not yet read has none and starts from the
/// network's learned initial vector. A slot keeps its entry when revision reopens it. It is
/// read and written only by the keep network, never by the denoiser or the circuit.
#[derive(Debug,Clone,PartialEq,Default)]
pub(crate) struct KeepMemory {
    slots:Vec<Option<(Box<[f32]>,[f32;CHAIN_FIELDS])>>,
}

impl KeepMemory {
    pub(crate) fn state(&self,slot:usize)->Option<&[f32]> {
        self.slots.get(slot)?.as_ref().map(|(state,_)|&state[..])
    }

    pub(crate) fn decisions(&self,slot:usize)->[f32;CHAIN_FIELDS] {
        self.slots.get(slot).and_then(Option::as_ref).map_or([0.0;CHAIN_FIELDS],|(_,decisions)|*decisions)
    }

    pub(crate) fn set(&mut self,slot:usize,state:Box<[f32]>,decisions:[f32;CHAIN_FIELDS]) {
        if self.slots.len()<=slot {self.slots.resize(slot+1,None);}
        self.slots[slot]=Some((state,decisions));
    }
}

/// One document's state on one trajectory.
#[derive(Debug,Clone,PartialEq)]
pub(crate) struct TrajectoryState {
    pub slots:usize,
    supplied:BTreeMap<FieldRef,FieldValue>,
    revealed:BTreeMap<FieldRef,FieldValue>,
    pub(crate) keep:KeepMemory,
}

impl TrajectoryState {
    pub(crate) fn new(supplied:BTreeMap<FieldRef,FieldValue>)->Result<Self,String> {
        let mut slots=0;
        let mut empty=BTreeSet::new();
        let mut positive=BTreeSet::new();
        for (&field,&value) in &supplied {
            if field.field>=CHAIN_FIELDS {return Err("supplied field outside slot".into());}
            slots=slots.max(field.slot.checked_add(1).ok_or("supplied slot ID overflow")?);
            match value {FieldValue::Empty=>empty.insert(field.slot),FieldValue::Value(_)=>positive.insert(field.slot)};
        }
        if !empty.is_disjoint(&positive) {return Err("supplied EMPTY contradicts a positive field of its slot".into());}
        Ok(Self{slots,supplied,revealed:BTreeMap::new(),keep:KeepMemory::default()})
    }

    /// Appends the plan's newborns.
    pub(crate) fn append_births(&mut self,plan:&SlotBirthPlan)->Result<(),String> {
        if plan.first_newborn_id!=self.slots {return Err("birth plan belongs to a different pre-opening state".into());}
        self.slots=self.slots.checked_add(plan.newborn_count).ok_or("birth ID overflow")?;
        Ok(())
    }

    /// How many slots hold each complete fact (all five fields held, a relation and four endpoints), by its values.
    pub(crate) fn held_facts(&self)->BTreeMap<[usize;CHAIN_FIELDS],usize> {
        let mut facts=BTreeMap::new();
        for slot in 0..self.slots {
            let values=(0..CHAIN_FIELDS).map(|field|match self.value(FieldRef{slot,field}) {
                Some(FieldValue::Value(value))=>Some(value),
                _=>None,
            }).collect::<Option<Vec<_>>>();
            if let Some(values)=values {
                *facts.entry(values.try_into().expect("five held values")).or_insert(0)+=1;
            }
        }
        facts
    }

    /// The hidden fields: unsupplied, unrevealed, and not an endpoint of a slot closed EMPTY.
    fn hidden_fields(&self)->impl Iterator<Item=FieldRef>+'_ {
        let closed=self.condition().empty_slots;
        (0..self.slots).flat_map(|slot|(0..CHAIN_FIELDS).map(move |field|FieldRef{slot,field}))
            .filter(move |&at|self.value(at).is_none()&&!(at.field!=RELATION&&closed.contains(&at.slot)))
    }

    /// Whether any eligible field is still hidden.
    pub(crate) fn has_hidden(&self)->bool {self.hidden_fields().next().is_some()}

    fn value(&self,field:FieldRef)->Option<FieldValue> {
        self.supplied.get(&field).or_else(||self.revealed.get(&field)).copied()
    }

    /// Which of a slot's five fields hold a value, supplied or revealed.
    pub(crate) fn held(&self,slot:usize)->[bool;CHAIN_FIELDS] {
        std::array::from_fn(|field|self.value(FieldRef{slot,field}).is_some())
    }

    /// Which of a slot's five fields the caller supplied.
    pub(crate) fn supplied(&self,slot:usize)->[bool;CHAIN_FIELDS] {
        std::array::from_fn(|field|self.supplied.contains_key(&FieldRef{slot,field}))
    }

    /// Returns a held unsupplied field to hidden (H172), giving the value it held.
    pub(crate) fn reopen(&mut self,field:FieldRef)->Result<FieldValue,String> {
        self.revealed.remove(&field).ok_or_else(||"only a held unsupplied field can be reopened".into())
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
    /// Number of eligible hidden fields, fields offered to the keep network (the marks) and
    /// revisable predicted fields.
    pub hidden:usize,pub offered:usize,pub revealed:usize,
    /// Fields re-masked, of them positive values; committed; marks the keep network deferred.
    pub remasked:Vec<FieldRef>,pub remasked_positive:usize,
    /// Held fields the keep network hid again at the end of the call (H172).
    pub reopened:Vec<FieldRef>,
    pub committed:Vec<(FieldRef,FieldValue)>,pub deferred:usize,
    /// Locally closed slots.
    pub empty_commits:usize,
    /// Returned fields after re-masking: with another value, with the same one.
    pub returned_changed:usize,pub returned_same:usize,
    pub kept_fields:usize,
    pub revised_units:[usize;3],
    pub drawn_same_units:usize,pub drawn_changed_units:usize,
    pub committed_same_units:usize,pub committed_changed_units:usize,
    /// Hidden fields whose drawn value is positive; the largest c_i among them and among the
    /// hidden ∅ fields.
    pub positive_hidden:usize,pub best_positive:Option<f64>,pub best_empty:Option<f64>,
    /// Selected proposal log probabilities, shared by every member of a coupled proposal.
    pub selected:Vec<(FieldRef,f64)>,
}

impl CallReport {
    /// An ordinary call added nothing: it opened no slot, kept no field and accepted no revision.
    pub(crate) fn added_nothing(&self,births:&SlotBirthPlan)->bool {
        births.newborn_count==0&&self.committed.is_empty()&&self.revised_units==[0;3]
    }
}

fn validate_reverse_draw(
    state: &TrajectoryState,
    draw: &DocumentSample,
    births: &SlotBirthPlan,
    value: &impl Fn(FieldRef) -> FieldValue,
) -> Result<(), String> {
    if births.first_newborn_id.checked_add(births.newborn_count) != Some(state.slots) {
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
    last: bool,
    report: CallReport,
}

impl CoupledMarks {
    pub(crate) fn new(
        state: &TrajectoryState,
        draw: &DocumentSample,
        births: &SlotBirthPlan,
        mut report: CallReport,
        value: impl Fn(FieldRef) -> FieldValue,
    ) -> Result<Self, String> {
        validate_reverse_draw(state, draw, births, &value)?;
        let last = births.last;
        report.revealed = state.revealed.len();
        let mut marks = Vec::new();
        for slot in 0..state.slots {
            let newborn = slot >= births.first_newborn_id;
            let relation = FieldRef { slot, field: RELATION };
            let closed = state.value(relation) == Some(FieldValue::Empty);
            let drawn_empty = value(relation) == FieldValue::Empty;
            for field in 0..CHAIN_FIELDS {
                let at = FieldRef { slot, field };
                if (value(at) == FieldValue::Empty) != drawn_empty {
                    return Err(format!("joint draw mixes EMPTY and positive fields in slot {slot}"));
                }
                if state.value(at).is_some() || field != RELATION && closed {
                    continue;
                }
                report.hidden += 1;
                // Every eligible hidden field is offered, except an endpoint of a drawn-EMPTY slot
                // and a newborn's drawn-EMPTY relation on an ordinary call.
                if !(drawn_empty && (field != RELATION || newborn && !last)) {
                    marks.push(CoupledMark { slot, unit: UNITS[field], members: std::array::from_fn(|member| member == field) });
                }
            }
        }
        report.offered = marks.len();
        Ok(Self { marks, last, report })
    }

    /// The marks an ordinary call scores: each needs the circuit's log probability of its drawn
    /// value alone. The last call keeps every mark and scores none.
    pub(crate) fn score_marks(&self) -> &[CoupledMark] {
        if self.last { &[] } else { &self.marks }
    }

    // ARCHITECTURAL DEVIATION (extra adaptation; owner 2026-12-08): S2 Algorithm 3 keeps the
    // proposals whose dependence is below a fixed threshold. Here the keep network decides (H165).
    /// On an ordinary call, commit the marked fields in each slot's chosen mask. Other marked
    /// fields stay hidden and are offered again. The last call commits every marked field.
    /// `confidence` has one value per `score_marks` entry, and `kept` has one mask per slot.
    pub(crate) fn plan_commit(
        self, confidence: &[f64], kept: &[usize], value: impl Fn(FieldRef) -> FieldValue,
    ) -> Result<CallReport, String> {
        let Self { marks, last, mut report } = self;
        if !last {
            if confidence.len() != marks.len() || confidence.iter().any(|score| score.is_nan())
                || marks.last().is_some_and(|mark| mark.slot >= kept.len())
            {
                return Err("invalid proposal log probabilities or missing keep mask".into());
            }
            for (mark, &score) in marks.iter().zip(confidence) {
                let best = if value(FieldRef { slot: mark.slot, field: RELATION }) == FieldValue::Empty {
                    &mut report.best_empty
                } else {
                    report.positive_hidden += mark.fields().count();
                    &mut report.best_positive
                };
                *best = Some(best.map_or(score, |v| v.max(score)));
            }
        }
        for (index, mark) in marks.iter().enumerate() {
            for field in mark.fields() {
                if !last && kept[field.slot] >> field.field & 1 == 0 {
                    report.deferred += 1;
                    continue;
                }
                let drawn = value(field);
                if !last { report.selected.push((field, confidence[index])); }
                if drawn == FieldValue::Empty && field.field == RELATION { report.empty_commits += 1; }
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

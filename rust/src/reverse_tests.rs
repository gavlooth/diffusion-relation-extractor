//! Host transition checks with fixed keys. EMPTY is test label zero, not a suffix.
use super::*;
use rand::{Rng,SeedableRng,rngs::StdRng};

fn at(slot:usize,field:usize)->FieldRef {FieldRef{slot,field}}
/// The plan of a call that finds `existing` slots, opens `newborn` more, and is the last or not.
fn plan(existing:usize,newborn:usize,last:bool)->SlotBirthPlan {
    SlotBirthPlan{first_newborn_id:existing,newborn_count:newborn,next_level:0.5,last,cap_terminal:false}
}

struct Law {
    draw:DocumentSample,draws:usize,marked:Vec<FieldRef>,
    proposal:f64,
    deferred:BTreeSet<FieldRef>,
}
impl Law {
    fn new(facts:Vec<[usize;CHAIN_FIELDS]>)->Self {
        let endpoints=facts.iter().map(|f|std::array::from_fn(|i|dre_relations::pointer::PointerEndpoint {token:f[i+1],byte_offset:0})).collect();
        Self{draw:DocumentSample{count:facts.iter().filter(|f|f[0]!=0).count(),facts,endpoints},draws:0,
            marked:Vec::new(),proposal:-1.0,deferred:BTreeSet::new()}
    }

    fn draw(&mut self) -> DocumentSample {
        self.draws += 1;
        self.draw.clone()
    }
    fn value(&self, draw: &DocumentSample, field: FieldRef) -> FieldValue {
        if draw.facts[field.slot][0] == 0 { FieldValue::Empty } else { FieldValue::Value(draw.facts[field.slot][field.field]) }
    }
}

fn apply_commit(state: &mut TrajectoryState, report: &CallReport) -> Result<(), String> {
    for &(field, value) in &report.committed { state.reveal(field, value)?; }
    Ok(())
}

fn transition(
    state: &mut TrajectoryState, law: &mut Law, births: &SlotBirthPlan, report: CallReport,
) -> Result<CallReport, String> {
    let draw = law.draw();
    let value = |field: FieldRef| if draw.facts[field.slot][0] == 0 {
        FieldValue::Empty
    } else {
        FieldValue::Value(draw.facts[field.slot][field.field])
    };
    let marks = CoupledMarks::new(state, &draw, births, report, value)?;
    law.marked = marks.score_marks().iter().flat_map(CoupledMark::fields).collect();
    let confidence = vec![law.proposal; law.marked.len()];
    let mut kept = vec![0; state.slots];
    for field in law.marked.iter().filter(|field| !law.deferred.contains(*field)) {
        kept[field.slot] |= 1 << field.field;
    }
    let report = marks.plan_commit(&confidence, &kept, value)?;
    apply_commit(state, &report)?;
    Ok(report)
}

#[test]
fn coupled_release_keeps_supplied_values() {
    let supplied = BTreeMap::from([(at(0, RELATION), FieldValue::Value(2)), (at(0, 1), FieldValue::Value(7))]);
    let mut state = TrajectoryState::new(supplied).unwrap();
    state.append_births(&plan(1, 1, false)).unwrap();
    state.reveal(at(0, 2), FieldValue::Value(8)).unwrap();
    state.reveal(at(1, RELATION), FieldValue::Empty).unwrap();

    assert!(state.coupled_release(0, CoupledAction::ObjectPair).is_none());
    assert!(state.coupled_release(1, CoupledAction::SubjectPair).is_none());
    let before = state.condition();
    assert!(state.coupled_release(1, CoupledAction::ObjectPair).is_none());
    assert_eq!(state.condition(), before);

    let releases = [state.coupled_release(0, CoupledAction::SubjectPair).unwrap(),
        state.coupled_release(1, CoupledAction::WholeFact).unwrap()];
    let report = state.release_coupled(&releases);
    assert_eq!(releases[0].old, [None, None, Some(FieldValue::Value(8)), None, None]);
    assert_eq!(releases[1].old[RELATION], Some(FieldValue::Empty));
    assert_eq!(report.remasked, [at(0, 2), at(1, RELATION)]);
    assert_eq!(report.remasked_positive, 1);
    assert_eq!(state.condition().values, BTreeMap::from([(at(0, RELATION), 2), (at(0, 1), 7)]));
    assert!(state.condition().empty_slots.is_empty());
}

#[test]
fn coupled_marks_reject_a_draw_that_conflicts_with_supplied_endpoints() {
    let mut state = TrajectoryState::new(BTreeMap::from([(at(0, 1), FieldValue::Value(7))])).unwrap();
    state.reveal(at(0, RELATION), FieldValue::Value(2)).unwrap();
    let releases = [state.coupled_release(0, CoupledAction::WholeFact).unwrap()];
    let report = state.release_coupled(&releases);
    let law = Law::new(vec![[0; CHAIN_FIELDS]]);
    let value = |field| law.value(&law.draw, field);
    assert!(CoupledMarks::new(&state, &law.draw, &plan(1, 0, true), report, value).is_err());
    assert_eq!(state.condition().values, BTreeMap::from([(at(0, 1), 7)]));
    assert_eq!(state.value(at(0, RELATION)), None);
}

#[test]
fn a_last_call_with_no_slot_completes_an_actual_joint_draw() {
    let mut state=TrajectoryState::new(BTreeMap::new()).unwrap();
    let step=plan(0,0,true);
    state.append_births(&step).unwrap();
    let mut law=Law::new(Vec::new());
    let report=transition(&mut state,&mut law,&step,CallReport::default()).unwrap();
    assert_eq!((law.draws,state.slots,report.hidden),(1,0,0));
    assert!(!state.has_hidden());
}

/// A supplied EMPTY is fixed; a predicted EMPTY closes its slot (its endpoints are not hidden
/// fields), can be reopened before births, is then hidden input, and returns another value on the
/// next call; the reopened slot's endpoints are hidden fields again.
#[test]
fn predicted_empty_can_reopen_and_supplied_empty_stays_fixed() {
    let mut state=TrajectoryState::new(BTreeMap::from([(at(0,0),FieldValue::Empty)])).unwrap();
    assert!(state.reveal(at(0,2),FieldValue::Value(1)).is_err());
    state.append_births(&plan(1,2,false)).unwrap();
    state.reveal(at(1,0),FieldValue::Empty).unwrap();
    let closed=state.hidden_fields().collect::<Vec<_>>();
    assert!(closed.iter().all(|f|f.slot!=1)&&closed.iter().all(|f|f.slot!=0),"closed slots hold no hidden field");
    let step=plan(3,1,false);
    let releases = [state.coupled_release(1, CoupledAction::WholeFact).unwrap()];
    let revisions = state.release_coupled(&releases);
    assert_eq!(state.condition().empty_slots,BTreeSet::from([0]));
    assert!(state.hidden_fields().any(|f|f==at(1,1)),"the reopened slot's endpoints are hidden again");
    state.append_births(&step).unwrap();
    let mut law=Law::new(vec![[0;5],[3;5],[2;5],[0;5]]);
    let report=transition(&mut state,&mut law,&step,revisions).unwrap();
    assert_eq!(report.remasked,[at(1,0)]);
    assert!(law.marked.contains(&at(1,0)),"the reopened field is offered without waiting");
    assert!(!law.marked.contains(&at(3,0))); // not closed at birth
    assert_eq!(state.value(at(1,0)),Some(FieldValue::Value(3)));
    assert_eq!(state.value(at(2,0)),Some(FieldValue::Value(2)));
    assert!(state.append_births(&step).is_err()); // no recycled IDs
    let last=transition(&mut state,&mut law,&plan(4,0,true),CallReport::default()).unwrap();
    assert_eq!(state.condition().empty_slots,BTreeSet::from([0,3]));
    assert_eq!(report.empty_commits+last.empty_commits,1);
}

#[test]
fn local_observation_conflicts_fail_for_both_supplied_and_predicted_fields() {
    for (a,b) in [(at(0,0),at(0,1)),(at(0,1),at(0,0)),(at(0,1),at(0,2))] {
        assert!(TrajectoryState::new(BTreeMap::from([(a,FieldValue::Empty),(b,FieldValue::Value(1))])).is_err());
        let mut state=TrajectoryState::new(BTreeMap::from([(a,FieldValue::Value(1))])).unwrap();
        assert!(state.reveal(b,FieldValue::Empty).is_err());
        assert_eq!(state.value(b),None);
    }
    let mut state=TrajectoryState::new(BTreeMap::from([(at(0,0),FieldValue::Empty)])).unwrap();
    let mut bad=Law::new(vec![[1;5]]);
    assert!(transition(&mut state,&mut bad,&plan(1,0,true),CallReport::default()).is_err());
}

/// Every eligible hidden field is a mark of an ordinary call, whatever its slot or age: one per
/// hidden field, none for a supplied or revealed field, none for an endpoint of a slot closed
/// EMPTY, none for the endpoints of a slot whose drawn relation is EMPTY, and none for a newborn's
/// drawn-EMPTY relation. The report counts what was hidden and what was offered.
#[test]
fn every_hidden_eligible_field_is_offered_on_an_ordinary_call() {
    let mut state=TrajectoryState::new(BTreeMap::from([(at(0,1),FieldValue::Value(1))])).unwrap();
    state.append_births(&plan(1,3,false)).unwrap();
    state.reveal(at(0,3),FieldValue::Value(1)).unwrap();
    state.reveal(at(1,RELATION),FieldValue::Empty).unwrap();
    // Slot 0: positive draw, two fields held. Slot 1: closed. Slot 2: a positive newborn.
    // Slot 3: a newborn drawn EMPTY.
    let mut law=Law::new(vec![[1;5],[0;5],[2;5],[0;5]]);
    law.deferred.extend((0..4).flat_map(|slot|(0..CHAIN_FIELDS).map(move |field|at(slot,field))));
    let step=plan(1,3,false);
    let report=transition(&mut state,&mut law,&step,CallReport::default()).unwrap();
    let expected=[at(0,0),at(0,2),at(0,4)].into_iter().chain((0..CHAIN_FIELDS).map(|field|at(2,field))).collect::<Vec<_>>();
    assert_eq!(law.marked,expected);
    // Hidden: slot 0 three, slot 1 none (closed), slot 2 five, slot 3 five (relation and endpoints).
    assert_eq!((report.hidden,report.offered,report.deferred,report.committed.len()),(13,8,8,0));
    // A drawn-EMPTY relation of an older slot is offered: the keep network decides to close it.
    let mut old=TrajectoryState::new(BTreeMap::new()).unwrap();
    old.append_births(&plan(0,1,false)).unwrap();
    let mut law=Law::new(vec![[0;5]]);
    let report=transition(&mut old,&mut law,&plan(1,0,false),CallReport::default()).unwrap();
    assert_eq!((law.marked,report.offered,report.empty_commits),(vec![at(0,RELATION)],1,1));
}

/// A field the keep network defers is hidden and offered again at the next call, with no wait.
#[test]
fn a_deferred_field_is_offered_again_at_the_next_call() {
    let mut state=TrajectoryState::new(BTreeMap::new()).unwrap();
    state.append_births(&plan(0,2,false)).unwrap();
    for slot in 0..2 {
        for field in 1..CHAIN_FIELDS {state.reveal(at(slot,field),FieldValue::Value(1)).unwrap();}
    }
    let mut law=Law::new(vec![[1;5];2]);
    law.deferred.insert(at(0,0));
    let report=transition(&mut state,&mut law,&plan(2,0,false),CallReport::default()).unwrap();
    assert_eq!((report.offered,report.deferred,report.committed.clone()),(2,1,vec![(at(1,0),FieldValue::Value(1))]),"the other field commits");
    assert_eq!(state.value(at(0,0)),None);
    let report=transition(&mut state,&mut law,&plan(2,0,false),CallReport::default()).unwrap();
    assert_eq!((report.hidden,report.offered),(1,1));
    assert_eq!(law.marked,[at(0,0)]);
}

/// A call added nothing only if it opened no slot, kept no field and accepted no revision: each of
/// the three is enough to count as adding something.
#[test]
fn a_call_that_keeps_a_field_opens_a_slot_or_accepts_a_revision_added_something() {
    let new_state=||{
        let mut state=TrajectoryState::new(BTreeMap::new()).unwrap();
        state.append_births(&plan(0,1,false)).unwrap();
        state
    };
    let quiet=|keep:bool|{
        let mut law=Law::new(vec![[1;5]]);
        if !keep {law.deferred.extend((0..CHAIN_FIELDS).map(|field|at(0,field)));}
        (new_state(),law)
    };
    // Nothing kept, no slot opened, no revision: nothing added.
    let (mut state,mut law)=quiet(false);
    let step=plan(1,0,false);
    let report=transition(&mut state,&mut law,&step,CallReport::default()).unwrap();
    assert!(report.committed.is_empty()&&report.added_nothing(&step));
    // A kept field.
    let (mut state,mut law)=quiet(true);
    let report=transition(&mut state,&mut law,&step,CallReport::default()).unwrap();
    assert!(!report.committed.is_empty()&&!report.added_nothing(&step));
    // An opened slot, though nothing is kept.
    let (mut state,_)=quiet(false);
    let opened=plan(1,1,false);
    state.append_births(&opened).unwrap();
    let mut law=Law::new(vec![[1;5],[1;5]]);
    law.deferred.extend((0..2).flat_map(|slot|(0..CHAIN_FIELDS).map(move |field|at(slot,field))));
    let report=transition(&mut state,&mut law,&opened,CallReport::default()).unwrap();
    assert!(report.committed.is_empty()&&!report.added_nothing(&opened));
    // An accepted revision, though nothing else is kept.
    let mut state=new_state();
    for field in 0..CHAIN_FIELDS {state.reveal(at(0,field),FieldValue::Value(1)).unwrap();}
    let releases=[state.coupled_release(0,CoupledAction::SubjectPair).unwrap()];
    let revisions=state.release_coupled(&releases);
    let mut law=Law::new(vec![[1;5]]);
    law.deferred.extend((0..CHAIN_FIELDS).map(|field|at(0,field)));
    let report=transition(&mut state,&mut law,&step,revisions).unwrap();
    assert!(report.committed.is_empty()&&report.revised_units==[1,0,0]&&!report.added_nothing(&step));
}

/// A call that adds nothing, then the last call: the last call keeps every remaining eligible
/// field from a fresh joint draw of the same state.
#[test]
fn the_last_call_after_a_call_that_added_nothing_keeps_every_remaining_eligible_field() {
    let mut state=TrajectoryState::new(BTreeMap::new()).unwrap();
    state.append_births(&plan(0,2,false)).unwrap();
    state.reveal(at(0,1),FieldValue::Value(1)).unwrap();
    let mut law=Law::new(vec![[1;5];2]);
    law.deferred.extend((0..2).flat_map(|slot|(0..CHAIN_FIELDS).map(move |field|at(slot,field))));
    let ordinary=plan(2,0,false);
    let report=transition(&mut state,&mut law,&ordinary,CallReport::default()).unwrap();
    assert!(report.added_nothing(&ordinary));
    assert_eq!(law.draws,1);
    let last=plan(2,0,true);
    let report=transition(&mut state,&mut law,&last,CallReport::default()).unwrap();
    assert_eq!((law.draws,report.hidden,report.offered,report.committed.len()),(2,9,9,9));
    assert!(!state.has_hidden());
}

/// With the keep rule the reverse law is the product of the per-call conditionals. The toy has two
/// equally legal documents: every field of both slots equals the same bit, so one kept field fixes
/// every later draw. A call that keeps everything gives the law of its own draw whatever the last
/// call would draw; a call that keeps nothing leaves the law of the last call.
#[test]
fn kept_fields_recover_the_fixed_joint_and_a_deferring_call_leaves_the_last_draw() {
    struct Binary { rng:StdRng,p:f64 }
    impl Binary {
        fn advance(&mut self, state: &mut TrajectoryState, births: &SlotBirthPlan, keep: bool) {
            let bit = state.condition().values.values().next().copied()
                .unwrap_or_else(|| 1 + usize::from(self.rng.random::<f64>() < self.p));
            let draw = DocumentSample { count: 2, facts: vec![[bit; 5]; 2],
                endpoints: vec![[dre_relations::pointer::PointerEndpoint { token: bit, byte_offset: 0 }; 4]; 2] };
            let value = |_| FieldValue::Value(bit);
            let marks = CoupledMarks::new(state, &draw, births, CallReport::default(), value).unwrap();
            let scores = vec![0.0; marks.score_marks().len()];
            let mut kept = vec![0; state.slots];
            if keep {
                for field in marks.score_marks().iter().flat_map(CoupledMark::fields) {
                    kept[field.slot] |= 1 << field.field;
                }
            }
            let report = marks.plan_commit(&scores, &kept, value).unwrap();
            apply_commit(state, &report).unwrap();
        }
    }
    let mut law=Binary{rng:StdRng::seed_from_u64(43),p:0.25};
    let initial={let mut state=TrajectoryState::new(BTreeMap::new()).unwrap();state.append_births(&plan(0,2,false)).unwrap();state};
    let (first,last)=(plan(2,0,false),plan(2,0,true));
    for (keep,last_probability,expected) in [(true,0.8,0.25),(false,0.8,0.8)] {
        let mut high=0;let draws=8192;
        for _ in 0..draws {
            let mut state=initial.clone();law.p=0.25;
            law.advance(&mut state,&first,keep);
            law.p=last_probability;
            law.advance(&mut state,&last,true);
            let bit=state.value(at(0,0)).unwrap();
            assert!((0..2).all(|s|(0..5).all(|f|state.value(at(s,f))==Some(bit))));
            high+=usize::from(bit==FieldValue::Value(2));
        }
        assert!((high as f64/draws as f64-expected).abs()<0.025,"{} against {expected}",high as f64/draws as f64);
    }
}

/// The keep network's memory belongs to the slot of one trajectory (H168): births add no entry and
/// move none, revision reopening a slot leaves its entry, and another trajectory of the same
/// document starts without it.
#[test]
fn keep_memory_stays_with_its_slot_through_births_and_reopening() {
    let mut host=TrajectoryState::new(BTreeMap::new()).unwrap();
    host.append_births(&plan(0,2,false)).unwrap();
    host.keep.set(1,vec![0.5;4].into(),[1.0,-1.0,0.0,0.0,0.0]);
    assert!(host.keep.state(0).is_none(),"a slot not read has no state");
    assert_eq!(host.keep.decisions(0),[0.0;CHAIN_FIELDS]);
    for field in 0..CHAIN_FIELDS {host.reveal(at(1,field),FieldValue::Value(field+1)).unwrap();}
    let release=host.coupled_release(1,CoupledAction::WholeFact).expect("a revealed fact can be reopened");
    host.release_coupled(&[release]);
    assert!(host.condition().values.is_empty(),"the slot is reopened");
    assert_eq!(host.keep.state(1),Some(&[0.5f32;4][..]),"reopening keeps the slot's state");
    assert_eq!(host.keep.decisions(1),[1.0,-1.0,0.0,0.0,0.0]);
    host.append_births(&plan(2,1,false)).unwrap();
    assert!(host.keep.state(2).is_none(),"a newborn starts from the initial vector");
    assert_eq!(host.keep.state(1),Some(&[0.5f32;4][..]),"a birth moves no entry");
    let other=TrajectoryState::new(BTreeMap::new()).unwrap();
    assert!(other.keep.state(1).is_none(),"another trajectory shares no state");
    assert_eq!(host.held_facts().len(),0);
}

/// Duplicates are counted by the complete facts one trajectory holds.
#[test]
fn held_facts_count_complete_facts_of_one_trajectory() {
    let mut host=TrajectoryState::new(BTreeMap::new()).unwrap();
    host.append_births(&plan(0,3,false)).unwrap();
    for slot in 0..2 {for field in 0..CHAIN_FIELDS {host.reveal(at(slot,field),FieldValue::Value(field+1)).unwrap();}}
    host.reveal(at(2,0),FieldValue::Value(1)).unwrap();
    assert_eq!(host.held_facts(),BTreeMap::from([([1,2,3,4,5],2)]),"a slot holding only a relation is no complete fact");
}

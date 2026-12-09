//! Joint-draw conditioning and the keep rule's deferral.
use super::*;

fn at(slot:usize,field:usize)->FieldRef {FieldRef{slot,field}}

/// A call on existing slots only, an ordinary call or the trajectory's last.
fn plan(slots:usize,last:bool)->SlotBirthPlan {
    SlotBirthPlan{first_newborn_id:slots,newborn_count:0,next_level:0.5,last,cap_terminal:false}
}

/// `slots` slots whose fields are all supplied (value 1) except the held predictions, revealed
/// with their values, and the hidden fields.
fn fixture(slots:usize,held:&[(FieldRef,usize)],hidden:&[FieldRef])->TrajectoryState {
    let open=held.iter().map(|&(field,_)|field).chain(hidden.iter().copied()).collect::<BTreeSet<_>>();
    let supplied=(0..slots).flat_map(|slot|(0..CHAIN_FIELDS).map(move |field|at(slot,field)))
        .filter(|field|!open.contains(field)).map(|field|(field,FieldValue::Value(1))).collect();
    let mut state=TrajectoryState::new(supplied).unwrap();
    for &(field,value) in held {state.reveal(field,FieldValue::Value(value)).unwrap();}
    state
}

fn draw(slots: usize) -> DocumentSample {
    DocumentSample { count: slots, facts: vec![[1; CHAIN_FIELDS]; slots],
        endpoints: vec![[dre_relations::pointer::PointerEndpoint { token: 1, byte_offset: 0 }; 4]; slots] }
}

/// H165: an ordinary call offers every hidden field and keeps exactly the marked fields whose keep
/// logit is positive, several of one slot or none at all. A deferred field stays hidden and is
/// offered again, and the last call keeps every remaining hidden field.
#[test]
fn keep_logits_decide_ordinary_calls_and_a_deferred_field_is_kept_on_the_last_call() {
    let (a0,a1,a2,b0,b1) = (at(0,0),at(0,1),at(0,2),at(1,0),at(1,1));
    let mut state = fixture(2, &[], &[a0,a1,a2,b0,b1]);
    let value = |_| FieldValue::Value(1);
    let sample = draw(2);
    let marked = |marks: &CoupledMarks| marks.score_marks().iter().flat_map(CoupledMark::fields).collect::<Vec<_>>();
    let marks = CoupledMarks::new(&state, &sample, &plan(2,false), CallReport::default(), value).unwrap();
    assert_eq!(marked(&marks), [a0,a1,a2,b0,b1]);
    let report = marks.plan_commit(&[-0.5,-0.2,-0.2,-0.1,-0.3], &[0.3,1.0,-0.2,0.0,-1.0], value).unwrap();
    assert_eq!((report.hidden,report.offered,report.deferred),(5,5,3));
    assert_eq!(report.committed,[(a0,FieldValue::Value(1)),(a1,FieldValue::Value(1))],"two fields of one slot are kept together");
    assert_eq!(report.selected,[(a0,-0.5),(a1,-0.2)]);
    for &(field, value) in &report.committed { state.reveal(field, value).unwrap(); }
    for field in [a2,b0,b1] {assert_eq!(state.value(field),None);}
    // A call may keep nothing: every marked field stays hidden and is offered again.
    let marks = CoupledMarks::new(&state, &sample, &plan(2,false), CallReport::default(), value).unwrap();
    assert_eq!(marked(&marks), [a2,b0,b1],"the deferred fields are marked again");
    let report = marks.plan_commit(&[-0.2,-0.1,-0.3], &[-1.0,-1.0,-1.0], value).unwrap();
    assert_eq!((report.offered,report.deferred,report.committed.len()),(3,3,0));
    let marks = CoupledMarks::new(&state, &sample, &plan(2,false), CallReport::default(), value).unwrap();
    assert!(marks.plan_commit(&[-0.2,-0.1,-0.3], &[f32::NAN,1.0,1.0], value).is_err(),"a keep logit must be a number");
    // The last call scores nothing and keeps every remaining field, the deferred ones included.
    let marks = CoupledMarks::new(&state, &sample, &plan(2,true), CallReport::default(), value).unwrap();
    assert!(marks.score_marks().is_empty());
    let last = marks.plan_commit(&[], &[], value).unwrap();
    assert_eq!(last.committed.iter().map(|&(field,_)|field).collect::<Vec<_>>(),[a2,b0,b1]);
}

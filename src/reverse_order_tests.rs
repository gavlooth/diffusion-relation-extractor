//! Pre-opening revisions, joint-draw conditioning and the keep rule's deferral.
use super::*;
use dre_relations::slot_born::OpeningKind;
use rand::{SeedableRng,rngs::StdRng};

fn at(slot:usize,field:usize)->FieldRef {FieldRef{slot,field}}

/// A call on existing slots only; next = 0 is a trajectory's last call. Every hidden field of a
/// `fixture` state has reveal level one, so it is due at any next level.
fn plan(slots:usize,next:f64)->SlotBirthPlan {
    SlotBirthPlan{first_newborn_id:slots,newborn_count:0,birth_level:1.0,next_level:next,
        kind:if next==0.0 {OpeningKind::NaturalStop}else{OpeningKind::Continue},terminal:next==0.0,cap_terminal:false}
}

/// `slots` slots whose fields are all supplied (value 1) except the held predictions, revealed
/// with their values, and the hidden fields.
fn fixture(slots:usize,held:&[(FieldRef,usize)],hidden:&[FieldRef])->TrajectoryState {
    let open=held.iter().map(|&(field,_)|field).chain(hidden.iter().copied()).collect::<BTreeSet<_>>();
    let supplied=(0..slots).flat_map(|slot|(0..CHAIN_FIELDS).map(move |field|at(slot,field)))
        .filter(|field|!open.contains(field)).map(|field|(field,FieldValue::Value(1))).collect();
    let mut state=TrajectoryState::new(supplied,&mut StdRng::seed_from_u64(0)).unwrap();
    for slot in 0..slots {state.reveal_levels[slot]=state.reveal_levels[slot].map(|level|if level.is_nan() {level} else {1.0});}
    for &(field,value) in held {state.reveal(field,FieldValue::Value(value)).unwrap();}
    state
}

fn draw(slots: usize) -> DocumentSample {
    DocumentSample { count: slots, facts: vec![[1; CHAIN_FIELDS]; slots],
        endpoints: vec![[dre_relations::pointer::PointerEndpoint { token: 1, byte_offset: 0 }; 4]; slots] }
}

/// H165: an ordinary call reveals exactly the due fields whose keep logit is positive, several of
/// one slot or none at all. A deferred field keeps its stored level and stays due, and the last
/// call keeps every due field.
#[test]
fn keep_logits_decide_ordinary_calls_and_a_deferred_field_is_kept_on_the_last_call() {
    let (a0,a1,a2,b0,b1) = (at(0,0),at(0,1),at(0,2),at(1,0),at(1,1));
    let mut state = fixture(2, &[], &[a0,a1,a2,b0,b1]);
    state.reveal_levels[b1.slot][b1.field] = 0.1;
    let value = |_| FieldValue::Value(1);
    let sample = draw(2);
    let marked = |marks: &CoupledMarks| marks.ordinary_marks().iter().flat_map(CoupledMark::fields).collect::<Vec<_>>();
    let marks = CoupledMarks::new(&state, &sample, &plan(2,0.5), CallReport::default(), value).unwrap();
    assert_eq!(marked(&marks), [a0,a1,a2,b0]);
    let report = marks.plan_commit(&[0.3,1.0,-0.2,0.0], value).unwrap();
    assert_eq!((report.due,report.deferred),(4,2));
    assert_eq!(report.committed,[(a0,FieldValue::Value(1)),(a1,FieldValue::Value(1))],"two fields of one slot are kept together");
    assert_eq!(report.selected,[(a0,0.3),(a1,1.0)]);
    for &(field, value) in &report.committed { state.reveal(field, value).unwrap(); }
    for field in [a2,b0] {
        assert_eq!(state.value(field),None);
        assert_eq!(state.reveal_level(field),1.0);
    }
    // A call may keep nothing: every due field stays due.
    let marks = CoupledMarks::new(&state, &sample, &plan(2,0.25), CallReport::default(), value).unwrap();
    assert_eq!(marked(&marks), [a2,b0],"the deferred fields are marked again");
    let report = marks.plan_commit(&[-1.0,-1.0], value).unwrap();
    assert_eq!((report.due,report.deferred,report.committed.len()),(2,2,0));
    let marks = CoupledMarks::new(&state, &sample, &plan(2,0.25), CallReport::default(), value).unwrap();
    assert!(marks.plan_commit(&[f32::NAN,1.0], value).is_err(),"a keep logit must be a number");
    // The last call asks for no logit and keeps every due field, the deferred ones included.
    let marks = CoupledMarks::new(&state, &sample, &plan(2,0.0), CallReport::default(), value).unwrap();
    assert!(marks.ordinary_marks().is_empty());
    let last = marks.plan_commit(&[], value).unwrap();
    assert_eq!(last.committed.iter().map(|&(field,_)|field).collect::<Vec<_>>(),[a2,b0,b1]);
}

/// H166: the fields a call chooses from are fixed by the stored state and levels; two different draws
/// from the same state give the same due fields and the same marks. The draw only gives the chosen
/// fields' values, and where a slot's draw is EMPTY the EMPTY rule is unchanged: its endpoint fields
/// (and a newborn slot's relation before the last call) are not revealed, and each case is counted.
#[test]
fn the_chosen_fields_do_not_depend_on_the_draw_and_the_empty_rule_only_filters_their_values() {
    let mut rng = StdRng::seed_from_u64(166);
    let mut state = TrajectoryState::new(BTreeMap::new(), &mut rng).unwrap();
    state.append_births(&SlotBirthPlan { newborn_count: 2, ..plan(0,0.5) }, &mut rng).unwrap();
    for slot in 0..2 { state.reveal_levels[slot] = [1.0; CHAIN_FIELDS]; }
    let sample = draw(2);
    let positive = |_| FieldValue::Value(1);
    let second_empty = |field: FieldRef| if field.slot == 1 { FieldValue::Empty } else { FieldValue::Value(1) };
    assert_eq!(state.due_fields(&plan(2,0.5)), vec![[true; CHAIN_FIELDS]; 2]);
    let first = CoupledMarks::new(&state, &sample, &plan(2,0.5), CallReport::default(), positive).unwrap();
    let second = CoupledMarks::new(&state, &sample, &plan(2,0.5), CallReport::default(), second_empty).unwrap();
    assert_eq!(first.ordinary_marks().len(), 10);
    assert_eq!(first.ordinary_marks(), second.ordinary_marks(), "a draw does not change which fields are chosen from");
    let report = second.plan_commit(&[1.0; 10], second_empty).unwrap();
    assert_eq!(report.committed.len(), 6);
    assert_eq!(report.committed[5], (at(1,RELATION), FieldValue::Empty));
    assert_eq!((report.due,report.empty_commits,report.empty_skipped_endpoints,report.empty_skipped_relations),(10,1,4,0));
    // A newborn slot's EMPTY relation waits for the last call.
    let newborn = SlotBirthPlan { first_newborn_id: 1, newborn_count: 1, ..plan(2,0.5) };
    let second = CoupledMarks::new(&state, &sample, &newborn, CallReport::default(), second_empty).unwrap();
    let report = second.plan_commit(&[1.0; 10], second_empty).unwrap();
    assert_eq!(report.committed.len(), 5);
    assert_eq!((report.empty_commits,report.empty_skipped_endpoints,report.empty_skipped_relations),(0,4,1));
}

#[test]
fn newborn_lifetimes_are_iid_within_batch_and_descending_across_calls() {
    // Within one birth batch in (t', t], lifetimes are i.i.d. U(t', t] (unchanged REVERSE_POLICY, H125),
    // so every slot in the batch shares the same expected reveal level 0.5 * 0.5 * (t' + t);
    // across sequential calls (0.6, 1.0] then (0.2, 0.6], earlier-call lifetimes strictly dominate later calls.
    let trials=4000;
    let batch=4;
    let mut first_sums=[0.0f64;4];
    let mut second_sums=[0.0f64;4];
    let mut rng=StdRng::seed_from_u64(42);
    for _ in 0..trials {
        let mut state=TrajectoryState::new(BTreeMap::new(),&mut rng).unwrap();
        let b1=SlotBirthPlan{first_newborn_id:0,newborn_count:batch,birth_level:1.0,next_level:0.6,
            kind:OpeningKind::Open,terminal:false,cap_terminal:false};
        state.append_births(&b1,&mut rng).unwrap();
        let b2=SlotBirthPlan{first_newborn_id:batch,newborn_count:batch,birth_level:0.6,next_level:0.2,
            kind:OpeningKind::Open,terminal:false,cap_terminal:false};
        state.append_births(&b2,&mut rng).unwrap();
        for slot in 0..batch {
            let m1=(0..CHAIN_FIELDS).map(|f|state.reveal_level(at(slot,f))).sum::<f64>()/CHAIN_FIELDS as f64;
            let m2=(0..CHAIN_FIELDS).map(|f|state.reveal_level(at(batch+slot,f))).sum::<f64>()/CHAIN_FIELDS as f64;
            first_sums[slot]+=m1;
            second_sums[slot]+=m2;
            let max_r2=(0..CHAIN_FIELDS).map(|f|state.reveal_level(at(batch+slot,f))).fold(0.0,f64::max);
            assert!(max_r2<=0.6,"second-call reveal level {max_r2} exceeded birth_level 0.6");
        }
    }
    let first_means=first_sums.map(|s|s/trials as f64);
    let second_means=second_sums.map(|s|s/trials as f64);
    // E[r] = 0.5 * E[tau]: 0.5 * 0.8 = 0.4 for call 1; 0.5 * 0.4 = 0.2 for call 2.
    for k in 0..batch {
        assert!((first_means[k]-0.4).abs()<0.015,"call 1 slot {k} mean {:.4} != 0.4",first_means[k]);
        assert!((second_means[k]-0.2).abs()<0.015,"call 2 slot {k} mean {:.4} != 0.2",second_means[k]);
        assert!(first_means[k]>second_means[k]);
    }
}

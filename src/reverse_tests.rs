//! Host transition checks with fixed keys. EMPTY is test label zero, not a suffix.
use super::*;
use dre_relations::slot_born::OpeningKind;
use rand::{SeedableRng,rngs::StdRng};

fn at(slot:usize,field:usize)->FieldRef {FieldRef{slot,field}}
fn plan(existing:usize,newborn:usize,t:f64,next:f64)->SlotBirthPlan {
    SlotBirthPlan{first_newborn_id:existing,newborn_count:newborn,birth_level:t,next_level:next,
        kind:if next==0.0 {OpeningKind::NaturalStop}else if newborn>0 {OpeningKind::Open}else{OpeningKind::Continue},
        terminal:next==0.0,cap_terminal:false}
}

struct Law {
    draw:DocumentSample,draws:usize,marked:Vec<FieldRef>,
    proposal:f64,delta:BTreeMap<FieldRef,f64>,
}
impl Law {
    fn new(facts:Vec<[usize;CHAIN_FIELDS]>)->Self {
        let endpoints=facts.iter().map(|f|std::array::from_fn(|i|dre_relations::pointer::PointerEndpoint {token:f[i+1],byte_offset:0})).collect();
        Self{draw:DocumentSample{count:facts.iter().filter(|f|f[0]!=0).count(),facts,endpoints},draws:0,
            marked:Vec::new(),proposal:-1.0,delta:BTreeMap::new()}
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
    state: &mut TrajectoryState, law: &mut Law, births: &SlotBirthPlan,
    threshold: f64, report: CallReport, releases: &[CoupledRelease],
) -> Result<CallReport, String> {
    let draw = law.draw();
    let value = |field: FieldRef| if draw.facts[field.slot][0] == 0 {
        FieldValue::Empty
    } else {
        FieldValue::Value(draw.facts[field.slot][field.field])
    };
    let marks = CoupledMarks::new(state, &draw, births, report, releases, value)?;
    law.marked = marks.score_marks().iter().flat_map(CoupledMark::fields).collect();
    let confidence = vec![law.proposal; marks.score_marks().len()];
    let candidates = marks.rank(state.slots, confidence, value)?;
    let delta = candidates.dependence_marks().iter().map(|mark| {
        mark.fields().map(|field| law.delta.get(&field).copied().unwrap_or(0.0)).fold(0.0, f64::max)
    }).collect::<Vec<_>>();
    let report = candidates.plan_commit(&delta, threshold, releases, value)?;
    apply_commit(state, &report)?;
    Ok(report)
}

#[test]
fn coupled_release_keeps_supplied_values_and_stored_levels() {
    let mut rng = StdRng::seed_from_u64(27);
    let supplied = BTreeMap::from([(at(0, RELATION), FieldValue::Value(2)), (at(0, 1), FieldValue::Value(7))]);
    let mut state = TrajectoryState::new(supplied, &mut rng).unwrap();
    state.append_births(&plan(1, 1, 1.0, 0.5), &mut rng).unwrap();
    state.reveal(at(0, 2), FieldValue::Value(8)).unwrap();
    state.reveal(at(1, RELATION), FieldValue::Empty).unwrap();

    assert!(state.coupled_release(0, CoupledAction::ObjectPair).is_none());
    assert!(state.coupled_release(1, CoupledAction::SubjectPair).is_none());
    let before = state.condition();
    assert!(state.coupled_release(1, CoupledAction::ObjectPair).is_none());
    assert_eq!(state.condition(), before);

    let level = state.reveal_level(at(0, 2));
    let releases = [state.coupled_release(0, CoupledAction::SubjectPair).unwrap(),
        state.coupled_release(1, CoupledAction::WholeFact).unwrap()];
    let report = state.release_coupled(&releases);
    assert_eq!(releases[0].members, [false, false, true, false, false]);
    assert_eq!(releases[0].old, [None, None, Some(FieldValue::Value(8)), None, None]);
    assert_eq!(releases[1].members, [true; CHAIN_FIELDS]);
    assert_eq!(releases[1].old[RELATION], Some(FieldValue::Empty));
    assert_eq!(report.remasked, [at(0, 2), at(1, RELATION)]);
    assert_eq!(report.remasked_positive, 1);
    assert_eq!(state.reveal_level(at(0, 2)), level);
    assert_eq!(state.condition().values, BTreeMap::from([(at(0, RELATION), 2), (at(0, 1), 7)]));
    assert!(state.condition().empty_slots.is_empty());
}

#[test]
fn coupled_marks_wait_for_all_members_and_use_grouped_dependence() {
    let mut rng = StdRng::seed_from_u64(28);
    let supplied = BTreeMap::from([(at(0, RELATION), FieldValue::Value(2)), (at(1, RELATION), FieldValue::Value(2))]);
    let mut state = TrajectoryState::new(supplied, &mut rng).unwrap();
    state.reveal_levels[0] = [f64::NAN, 0.9, 0.4, 0.2, 0.2];
    state.reveal_levels[1] = [f64::NAN, 0.2, 0.2, 0.9, 0.9];
    // The subject end was already hidden and still takes part in the bundle's due check.
    state.reveal(at(0, 1), FieldValue::Value(7)).unwrap();
    state.reveal(at(1, 3), FieldValue::Value(9)).unwrap();
    let releases = [state.coupled_release(0, CoupledAction::SubjectPair).unwrap(),
        state.coupled_release(1, CoupledAction::ObjectPair).unwrap()];
    let law = Law::new(vec![[2, 17, 18, 19, 20], [2, 21, 22, 23, 24]]);
    let value = |field| law.value(&law.draw, field);

    let mut deferred = state.clone();
    let report = deferred.release_coupled(&releases);
    let marks = CoupledMarks::new(&deferred, &law.draw, &plan(2, 0, 1.0, 0.5), report, &releases, value).unwrap();
    assert_eq!(marks.score_marks().len(), 1);
    assert_eq!((marks.score_marks()[0].slot, marks.score_marks()[0].unit), (1, UnitKind::ObjectPair));
    assert_eq!(marks.score_marks()[0].members, [false, false, false, true, true]);

    let report = state.release_coupled(&releases);
    let marks = CoupledMarks::new(&state, &law.draw, &plan(2, 0, 1.0, 0.4), report, &releases, value).unwrap();
    assert_eq!(marks.score_marks().iter().map(|mark| mark.unit).collect::<Vec<_>>(),
        [UnitKind::SubjectPair, UnitKind::ObjectPair]);
    let candidates = marks.rank(2, vec![-0.1, -0.5], value).unwrap();
    assert_eq!(candidates.dependence_marks().len(), 2);
    let report = candidates.plan_commit(&[0.9, 0.8], 0.05, &releases, value).unwrap();
    apply_commit(&mut state, &report).unwrap();
    assert_eq!(report.committed, [(at(1, 3), FieldValue::Value(23)), (at(1, 4), FieldValue::Value(24))]);
    assert_eq!((report.candidates, report.deferred, report.returned_changed), (2, 1, 1));
    assert_eq!((state.value(at(0, 1)), state.value(at(0, 2))), (None, None));
}

#[test]
fn coupled_terminal_commits_one_complete_draw_for_both_same_and_changed_returns() {
    let mut rng = StdRng::seed_from_u64(29);
    let mut start = TrajectoryState::new(BTreeMap::new(), &mut rng).unwrap();
    start.append_births(&plan(0, 1, 1.0, 0.5), &mut rng).unwrap();
    for (field, value) in [2, 7, 8, 9, 10].into_iter().enumerate() {
        start.reveal(at(0, field), FieldValue::Value(value)).unwrap();
    }
    let terminal = plan(1, 0, 0.5, 0.0);
    for (fact, changed, same, committed) in [
        ([2, 7, 8, 9, 10], 0, 5, 5),
        ([3, 7, 8, 9, 10], 1, 4, 5),
        ([0; CHAIN_FIELDS], 1, 0, 1),
    ] {
        let mut state = start.clone();
        let releases = [state.coupled_release(0, CoupledAction::WholeFact).unwrap()];
        let report = state.release_coupled(&releases);
        let mut law = Law::new(vec![fact]);
        let draw = law.draw();
        let value = |field| law.value(&draw, field);
        let marks = CoupledMarks::new(&state, &draw, &terminal, report, &releases, value).unwrap();
        assert!(marks.score_marks().is_empty());
        let candidates = marks.rank(1, Vec::new(), value).unwrap();
        assert!(candidates.dependence_marks().is_empty());
        let report = candidates.plan_commit(&[], f64::NAN, &releases, value).unwrap();
        apply_commit(&mut state, &report).unwrap();
        assert_eq!(report.committed_same_units, usize::from(changed == 0));
        assert_eq!(report.committed_changed_units, usize::from(changed != 0));
        assert_eq!((law.draws, report.returned_changed, report.returned_same, report.committed.len()),
            (1, changed, same, committed));
        assert_eq!(terminal.kind, OpeningKind::NaturalStop);
        assert!(terminal.terminal && !terminal.cap_terminal);
        if fact[RELATION] == 0 {
            assert_eq!(state.condition().empty_slots, BTreeSet::from([0]));
            assert!(state.condition().inactive_endpoints.is_empty());
            assert_eq!(state.hidden_reveal_levels(), None);
        }
    }
}

#[test]
fn coupled_marks_reject_a_draw_that_conflicts_with_supplied_endpoints() {
    let mut rng = StdRng::seed_from_u64(30);
    let mut state = TrajectoryState::new(BTreeMap::from([(at(0, 1), FieldValue::Value(7))]), &mut rng).unwrap();
    state.reveal(at(0, RELATION), FieldValue::Value(2)).unwrap();
    let releases = [state.coupled_release(0, CoupledAction::WholeFact).unwrap()];
        let report = state.release_coupled(&releases);
    let law = Law::new(vec![[0; CHAIN_FIELDS]]);
    let value = |field| law.value(&law.draw, field);
    assert!(CoupledMarks::new(&state, &law.draw, &plan(1, 0, 1.0, 0.0), report, &releases, value).is_err());
    assert_eq!(state.condition().values, BTreeMap::from([(at(0, 1), 7)]));
    assert_eq!(state.value(at(0, RELATION)), None);
}

#[test]
fn zero_birth_stop_completes_an_actual_joint_draw() {
    let mut rng=StdRng::seed_from_u64(9);
    let mut state=TrajectoryState::new(BTreeMap::new(),&mut rng).unwrap();
    let step=plan(0,0,1.0,0.0);
    state.append_births(&step,&mut rng).unwrap();
    let mut law=Law::new(Vec::new());
    let report=transition(&mut state,&mut law,&step,0.05,CallReport::default(),&[]).unwrap();
    assert_eq!((law.draws,state.slots,report.hidden),(1,0,0));
    assert_eq!(state.hidden_reveal_levels(),None);
}

/// H113 tests[0], check 2: a supplied EMPTY is fixed; a predicted EMPTY closes its slot (its
/// endpoints are not hidden fields and their levels are excluded), can be reopened before births,
/// is then hidden input with its stored level unchanged, and returns another value when due;
/// the reopened slot exposes its endpoints' stored levels again.
#[test]
fn predicted_empty_can_reopen_and_supplied_empty_stays_fixed() {
    let mut rng=StdRng::seed_from_u64(21);
    let mut state=TrajectoryState::new(BTreeMap::from([(at(0,0),FieldValue::Empty)]),&mut rng).unwrap();
    assert!(state.reveal(at(0,2),FieldValue::Value(1)).is_err());
    assert!(state.reveal_level(at(0,0)).is_nan(),"a supplied field carries no level");
    state.append_births(&plan(1,2,1.0,0.5),&mut rng).unwrap();
    state.reveal(at(1,0),FieldValue::Empty).unwrap();
    let closed=state.hidden_fields().collect::<Vec<_>>();
    assert!(closed.iter().all(|f|f.slot!=1)&&closed.iter().all(|f|f.slot!=0),"closed slots hold no hidden field");
    let level=state.reveal_level(at(1,0));
    let step=plan(3,1,0.5,1e-15);
    let releases = [state.coupled_release(1, CoupledAction::WholeFact).unwrap()];
    let revisions = state.release_coupled(&releases);
    assert_eq!(state.condition().empty_slots,BTreeSet::from([0]));
    assert_eq!(state.reveal_level(at(1,0)),level,"a revision keeps the stored level");
    assert!(state.hidden_fields().any(|f|f==at(1,1)),"the reopened slot's endpoints are hidden again");
    state.append_births(&step,&mut rng).unwrap();
    let mut law=Law::new(vec![[0;5],[3;5],[2;5],[0;5]]);
    let report=transition(&mut state,&mut law,&step,0.05,revisions,&releases).unwrap();
    assert_eq!(report.remasked,[at(1,0)]);
    assert!(law.marked.contains(&at(1,0)),"the reopened field is due without a new draw");
    assert!(!law.marked.contains(&at(3,0))); // not closed at birth
    assert_eq!(report.returned_changed,1,"the current draw can replace EMPTY");
    assert_eq!(state.value(at(1,0)),Some(FieldValue::Value(3)));
    assert_eq!(state.value(at(2,0)),Some(FieldValue::Value(2)));
    assert_eq!(state.birth_levels,[1.0,1.0,1.0,0.5]);
    assert!(state.append_births(&step,&mut rng).is_err()); // no recycled IDs
    let step=plan(4,0,5e-16,0.0);
    let last=transition(&mut state,&mut law,&step,0.05,CallReport::default(),&[]).unwrap();
    assert_eq!(state.condition().empty_slots,BTreeSet::from([0,3]));
    assert_eq!(report.empty_commits+last.empty_commits,1);
}

#[test]
fn local_observation_conflicts_fail_for_both_supplied_and_predicted_fields() {
    let mut rng=StdRng::seed_from_u64(4);
    for (a,b) in [(at(0,0),at(0,1)),(at(0,1),at(0,0)),(at(0,1),at(0,2))] {
        assert!(TrajectoryState::new(BTreeMap::from([(a,FieldValue::Empty),(b,FieldValue::Value(1))]),&mut rng).is_err());
        let mut state=TrajectoryState::new(BTreeMap::from([(a,FieldValue::Value(1))]),&mut rng).unwrap();
        assert!(state.reveal(b,FieldValue::Empty).is_err());
        assert_eq!(state.value(b),None);
    }
    let mut state=TrajectoryState::new(BTreeMap::from([(at(0,0),FieldValue::Empty)]),&mut rng).unwrap();
    let mut bad=Law::new(vec![[1;5]]);
    assert!(transition(&mut state,&mut bad,&plan(1,0,1.0,0.0),0.05,CallReport::default(),&[]).is_err());
}

/// H113 tests[0], check 1: the stored levels give the forward law. Midpoint grids over the draw's
/// uniforms through the production map (`slot_reveal_levels`) against independent analytic
/// probabilities: an existing field's first due call on a mixed grid (an Open step, then
/// halvings) is today's coin law; a newborn's one-field law at birth is 1 - t' ln(t/t')/(t - t');
/// two fields of one newborn are both hidden with probability t'/t (one lifetime per slot), not
/// the per-field product; an initial supplied slot gives its unsupplied fields levels in (0, 1].
#[test]
fn stored_levels_give_the_forward_law_on_mixed_grids() {
    let levels=[1.0,0.7,0.35,0.175,0.0875];
    // Existing field of an initial slot (tau = 1): first due at call k iff levels[k] <= r < levels[k-1].
    let n=200_000;
    let mut first=vec![0usize;levels.len()];
    for i in 0..n {
        let u=(i as f64+0.5)/n as f64;
        let r=slot_reveal_levels(1.0,1.0,[0.0,u,0.0,0.0,0.0,0.0])[0];
        let k=(1..levels.len()).find(|&k|r>=levels[k]).unwrap_or(0);
        first[k]+=1;
    }
    for k in 1..levels.len() {
        let coins=(1..k).map(|j|levels[j]/levels[j-1]).product::<f64>()*(levels[k-1]-levels[k])/levels[k-1];
        assert!((first[k] as f64/n as f64-coins).abs()<1e-4,"existing field, call {k}: {} against {coins}",first[k] as f64/n as f64);
    }
    // Newborn of the call from t to t'.
    let (t,next)=(0.35,0.175);
    let n=2000;
    let mut due=0usize;
    for i in 0..n {for j in 0..n {
        let u=[(i as f64+0.5)/n as f64,(j as f64+0.5)/n as f64,0.0,0.0,0.0,0.0];
        due+=usize::from(slot_reveal_levels(next,t,u)[0]>=next);
    }}
    let one=1.0-next*(t/next).ln()/(t-next);
    assert!((due as f64/(n*n) as f64-one).abs()<2e-3,"newborn one-field law {} against {one}",due as f64/(n*n) as f64);
    let n=200;
    let mut both=0usize;
    for i in 0..n {for j in 0..n {for k in 0..n {
        let u=[(i as f64+0.5)/n as f64,(j as f64+0.5)/n as f64,(k as f64+0.5)/n as f64,0.0,0.0,0.0];
        let r=slot_reveal_levels(next,t,u);
        both+=usize::from(r[0]<next&&r[1]<next);
    }}}
    let joint=next/t;
    let product=(next*(t/next).ln()/(t-next)).powi(2);
    let measured=both as f64/(n*n*n) as f64;
    assert!((measured-joint).abs()<1e-2&&(measured-product).abs()>1.5e-2,"two newborn fields hidden {measured}: joint {joint}, product {product}");
    // Positive levels; inclusive due rule at equality.
    let r=slot_reveal_levels(1.0,1.0,[0.0,0.5,0.0,0.0,0.0,0.0]);
    assert!(r.iter().all(|&level|level>0.0&&level<=1.0));
    let mut rng=StdRng::seed_from_u64(5);
    let mut state=TrajectoryState::new(BTreeMap::from([(at(0,1),FieldValue::Value(1))]),&mut rng).unwrap();
    assert!(state.reveal_level(at(0,1)).is_nan());
    assert!((0..CHAIN_FIELDS).filter(|&f|f!=1).all(|f|{let r=state.reveal_level(at(0,f));r>0.0&&r<=1.0}),"partially supplied slot at level one");
    state.reveal_levels[0]=[0.5,f64::NAN,0.9,0.9,0.9];
    assert_eq!(state.hidden_reveal_levels(),Some((0.5,0.9)));
    let mut law=Law::new(vec![[1;5]]);
    transition(&mut state,&mut law,&plan(1,0,1.0,0.5),1e3,CallReport::default(),&[]).unwrap();
    assert!(state.value(at(0,0)).is_some(),"a level equal to the next level is due");
}

/// H113 tests[0], check 2: with two correlated candidates above the dependence threshold, the fallback commits
/// one and the other stays due: it is a candidate again at the next call without a new draw.
#[test]
fn dependence_defers_correlated_fields_and_the_deferred_field_stays_due() {
    let mut rng=StdRng::seed_from_u64(4);
    let mut state=TrajectoryState::new(BTreeMap::new(),&mut rng).unwrap();
    state.append_births(&plan(0,2,1.0,0.5),&mut rng).unwrap();
    for slot in 0..2 {
        state.reveal_levels[slot]=[0.9;CHAIN_FIELDS];
        for field in 1..CHAIN_FIELDS {state.reveal(at(slot,field),FieldValue::Value(1)).unwrap();}
    }
    let step=plan(2,0,0.5,0.25);
    let mut law=Law::new(vec![[1;5];2]);
    law.delta.insert(at(0,0),0.9);law.delta.insert(at(1,0),0.8);
    let report=transition(&mut state,&mut law,&step,0.05,CallReport::default(),&[]).unwrap();
    assert_eq!((report.candidates,report.deferred,report.committed.clone()),(2,1,vec![(at(1,0),FieldValue::Value(1))]),"one fallback commits");
    assert_eq!(state.value(at(0,0)),None);
    let next=plan(2,0,0.25,0.125);
    let report=transition(&mut state,&mut law,&next,0.05,CallReport::default(),&[]).unwrap();
    assert_eq!(report.due,1);
    assert!(law.marked.contains(&at(0,0)),"the deferred field is a candidate again");
    assert_eq!(state.reveal_level(at(0,0)),0.9);
}

#[test]
fn h158_due_zero_range_uses_only_eligible_hidden_fields() {
    let mut rng = StdRng::seed_from_u64(5);
    let mut state = TrajectoryState::new(BTreeMap::from([(at(0, 1), FieldValue::Value(1))]), &mut rng).unwrap();
    state.append_births(&plan(1, 1, 1.0, 0.5), &mut rng).unwrap();
    state.reveal_levels[0] = [0.1, f64::NAN, 0.2, 0.8, 0.15];
    state.reveal_levels[1] = [0.9; CHAIN_FIELDS];
    state.reveal(at(0, 3), FieldValue::Value(1)).unwrap();
    state.reveal(at(1, RELATION), FieldValue::Empty).unwrap();
    assert_eq!(state.hidden_reveal_levels(), Some((0.1, 0.2)));

    state.revealed.remove(&at(0, 3));
    assert_eq!(state.hidden_reveal_levels(), Some((0.1, 0.8)));
}

/// T15: with stored reveal levels and no re-masking/deferral, the reverse law is the product of the
/// per-call conditionals. The toy has two equally legal documents: every field of both slots equals
/// the same bit. One observation fixes every later draw. Two slots born from 1 to 0.5 and a first
/// call to 0.475 leave all ten fields unobserved with probability (7.5 c^5)^2, c = 0.475 (one
/// lifetime per slot: E[(c/tau)^5] over tau ~ U(0.5, 1]).
#[test]
fn stored_marks_recover_the_fixed_joint_and_the_product_of_changing_conditionals() {
    struct Binary { rng:StdRng,p:f64 }
    impl Binary {
        fn advance(&mut self, state: &mut TrajectoryState, births: &SlotBirthPlan) {
            let bit = state.condition().values.values().next().copied()
                .unwrap_or_else(|| 1 + usize::from(self.rng.random::<f64>() < self.p));
            let draw = DocumentSample { count: 2, facts: vec![[bit; 5]; 2],
                endpoints: vec![[dre_relations::pointer::PointerEndpoint { token: bit, byte_offset: 0 }; 4]; 2] };
            let value = |_| FieldValue::Value(bit);
            let marks = CoupledMarks::new(state, &draw, births, CallReport::default(), &[], value).unwrap();
            let scores = vec![0.0; marks.score_marks().len()];
            let candidates = marks.rank(state.slots, scores, value).unwrap();
            let delta = vec![0.0; candidates.dependence_marks().len()];
            let report = candidates.plan_commit(&delta, 0.05, &[], value).unwrap();
            apply_commit(state, &report).unwrap();
        }
    }
    let mut law=Binary{rng:StdRng::seed_from_u64(43),p:0.25};let mut rng=StdRng::seed_from_u64(91);
    let initial=TrajectoryState::new(BTreeMap::new(),&mut rng).unwrap();
    let birth=plan(0,2,1.0,0.5);let first=plan(2,0,0.5,0.475);let last=plan(2,0,0.475,0.0);
    let no_observation=(7.5*0.475f64.powi(5)).powi(2);
    for terminal_probability in [0.25,0.8] {
        let mut high=0;let draws=8192;
        for _ in 0..draws {
            let mut state=initial.clone();state.append_births(&birth,&mut rng).unwrap();law.p=0.25;
            law.advance(&mut state, &first);
            law.p=terminal_probability;
            law.advance(&mut state, &last);
            let bit=state.value(at(0,0)).unwrap();
            assert!((0..2).all(|s|(0..5).all(|f|state.value(at(s,f))==Some(bit))));
            high+=usize::from(bit==FieldValue::Value(2));
        }
        let expected=0.25*(1.-no_observation)+terminal_probability*no_observation;
        assert!((high as f64/draws as f64-expected).abs()<0.025,"{} against {expected}",high as f64/draws as f64);
    }
}

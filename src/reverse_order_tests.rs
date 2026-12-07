//! Pre-opening revisions, joint-draw conditioning and dependence deferral.
use super::*;
use dre_relations::slot_born::OpeningKind;
use rand::{SeedableRng,rngs::StdRng};

const TAU:f64=0.05;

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

/// A joint over the values of a few fields: Eq. (12)'s δ from exact marginals.
struct Joint {vars:Vec<FieldRef>,table:Vec<(Vec<usize>,f64)>}
impl Joint {
    fn mass(&self,fixed:&[(usize,usize)])->f64 {
        self.table.iter().filter(|(row,_)|fixed.iter().all(|&(i,v)|row[i]==v)).map(|(_,p)|p).sum()
    }
    fn delta(&self,candidates:&[FieldRef],value:impl Fn(FieldRef)->usize)->Vec<f64> {
        let all=candidates.iter().map(|&field|(self.vars.iter().position(|&v|v==field).expect("candidate outside the joint"),value(field)))
            .collect::<Vec<_>>();
        let joint=self.mass(&all).ln();
        (0..all.len()).map(|k|{
            let rest=all.iter().enumerate().filter(|&(j,_)|j!=k).map(|(_,&x)|x).collect::<Vec<_>>();
            (joint-self.mass(&rest).ln()-self.mass(&[all[k]]).ln()).abs()
        }).collect()
    }
}

fn draw(slots: usize) -> DocumentSample {
    DocumentSample { count: slots, facts: vec![[1; CHAIN_FIELDS]; slots],
        endpoints: vec![[dre_relations::pointer::PointerEndpoint { token: 1, byte_offset: 0 }; 4]; slots] }
}

#[test]
fn exact_joint_defers_dependent_singletons_with_a_kept_prediction() {
    let (a,b,c,d) = (at(0,0),at(1,0),at(2,0),at(3,0));
    let state = fixture(4, &[(a,1)], &[b,c,d]);
    let joint = Joint { vars: vec![b,c,d], table: (1..=2).flat_map(|x| (1..=2).map(move |y| (vec![x,y,x],0.25))).collect() };
    let value = |_| FieldValue::Value(1);
    let marks = CoupledMarks::new(&state, &draw(4), &plan(4,0.5), CallReport::default(), &[], value).unwrap();
    let candidates = marks.rank(4, vec![-0.5,-0.01,-0.5], value).unwrap();
    let fields = candidates.dependence_marks().iter().flat_map(CoupledMark::fields).collect::<Vec<_>>();
    let deltas = joint.delta(&fields, |_| 1);
    assert!((deltas[1]-2f64.ln()).abs()<1e-12 && deltas[0].abs()<1e-12 && (deltas[2]-2f64.ln()).abs()<1e-12);
    let report = candidates.plan_commit(&deltas, TAU, &[], value).unwrap();
    assert!(report.remasked.is_empty());
    assert_eq!(report.committed, [(c, FieldValue::Value(1))]);
    assert_eq!(report.deferred, 2);
}

#[test]
fn grouped_marks_send_only_the_highest_confidence_due_proposal_per_slot() {
    let (a0,a1,a2,b0,b1) = (at(0,0),at(0,1),at(0,2),at(1,0),at(1,1));
    let mut state = fixture(2, &[], &[a0,a1,a2,b0,b1]);
    state.reveal_levels[b1.slot][b1.field] = 0.1;
    let value = |_| FieldValue::Value(1);
    let sample = draw(2);
    let marks = CoupledMarks::new(&state, &sample, &plan(2,0.5), CallReport::default(), &[], value).unwrap();
    let candidates = marks.rank(2, vec![-0.5,-0.2,-0.2,-0.1], value).unwrap();
    let fields = candidates.dependence_marks().iter().flat_map(CoupledMark::fields).collect::<Vec<_>>();
    assert_eq!(fields, [b0,a1]);
    let report = candidates.plan_commit(&[0.9,0.0], TAU, &[], value).unwrap();
    assert_eq!((report.due,report.candidates,report.deferred),(4,2,3));
    assert_eq!(report.committed,[(a1,FieldValue::Value(1))]);
    assert_eq!(report.dependence_sum,0.9);
    for &(field, value) in &report.committed { state.reveal(field, value).unwrap(); }
    for field in [a0,a2,b0] {
        assert_eq!(state.value(field),None);
        assert_eq!(state.reveal_level(field),1.0);
    }
    let marks = CoupledMarks::new(&state, &sample, &plan(2,0.0), CallReport::default(), &[], value).unwrap();
    let candidates = marks.rank(2, vec![], value).unwrap();
    assert!(candidates.dependence_marks().is_empty());
    let last = candidates.plan_commit(&[], TAU, &[], value).unwrap();
    assert_eq!(last.committed.iter().map(|&(field,_)|field).collect::<Vec<_>>(),[a0,a2,b0,b1]);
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

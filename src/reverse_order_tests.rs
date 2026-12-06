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

enum Delta {
    /// δ per field, whatever the condition.
    Scripted(BTreeMap<FieldRef,f64>),
    /// Eq. (12) on an exact joint that ignores the condition.
    Exact(Joint),
    /// δ of `field` is `held` while `watch` is in the condition and 0 otherwise; every other δ is 0.
    Sensitive{field:FieldRef,watch:FieldRef,held:f64},
}

/// A scripted call law that records the condition every query sees.
struct Law {
    facts:Vec<[usize;CHAIN_FIELDS]>,confidence:BTreeMap<FieldRef,f64>,delta:Delta,
    seen:Vec<(&'static str,Condition)>,asked:Vec<Vec<FieldRef>>,
}
impl Law {
    fn new(slots:usize,confidence:&[(FieldRef,f64)],delta:Delta)->Self {
        Self{facts:vec![[1;CHAIN_FIELDS];slots],confidence:confidence.iter().copied().collect(),
            delta,seen:Vec::new(),asked:Vec::new()}
    }
}
impl CallLaw for Law {
    fn draw(&mut self,condition:&Condition)->Result<DocumentSample,String> {
        self.seen.push(("draw",condition.clone()));
        let endpoints=self.facts.iter().map(|f|std::array::from_fn(|i|dre_relations::pointer::PointerEndpoint{token:f[i+1],byte_offset:0})).collect();
        Ok(DocumentSample{count:self.facts.len(),facts:self.facts.clone(),endpoints})
    }
    fn value(&self,draw:&DocumentSample,field:FieldRef)->FieldValue {
        if draw.facts[field.slot][RELATION]==0 {FieldValue::Empty}else{FieldValue::Value(draw.facts[field.slot][field.field])}
    }
    fn scores(&mut self,condition:&Condition,_:&DocumentSample,hidden:&[FieldRef])->Result<Vec<f64>,String> {
        self.seen.push(("scores",condition.clone()));
        Ok(hidden.iter().map(|f|self.confidence[f]).collect())
    }
    fn dependence(&mut self,condition:&Condition,draw:&DocumentSample,candidates:&[FieldRef])->Result<Vec<f64>,String> {
        self.seen.push(("dependence",condition.clone()));
        self.asked.push(candidates.to_vec());
        Ok(match &self.delta {
            Delta::Scripted(delta)=>candidates.iter().map(|f|delta.get(f).copied().unwrap_or(0.0)).collect(),
            Delta::Exact(joint)=>joint.delta(candidates,|f|draw.facts[f.slot][f.field]),
            Delta::Sensitive{field,watch,held}=>candidates.iter()
                .map(|f|if f==field && condition.values.contains_key(watch) {*held}else{0.0}).collect(),
        })
    }
}

#[test]
fn h154_prepass_draw_scores_and_dependence_see_all_revisions() {
    let (a,b,c)=(at(0,0),at(1,0),at(2,0));
    let mut state=fixture(3,&[(a,2)],&[b,c]);
    let start=state.condition();
    let births=plan(3,0.5);
    let revisions=state.plan_revisions(&births,|field|{assert_eq!(field,a);1.0}).unwrap();
    assert_eq!(state.condition(),start);
    state.apply_revisions(&revisions);
    let revised=state.condition();
    assert_ne!(revised,start);
    let mut law=Law::new(3,&[(a,-0.1),(b,-0.5),(c,-2.0)],Delta::Sensitive{field:b,watch:a,held:0.9});
    let report=reverse_call(&mut state,&mut law,&births,TAU,revisions).unwrap();
    assert_eq!(law.seen.len(),3);
    assert!(law.seen.iter().all(|(_,condition)|condition==&revised));
    assert_eq!(report.held_remask_logits,[(a,1.0)]);
    assert_eq!(report.remasked,[a]);
    assert_eq!(report.committed,[(a,FieldValue::Value(1)),(b,FieldValue::Value(1)),(c,FieldValue::Value(1))]);
    assert_eq!(report.returned_changed,1);
    assert_eq!(report.deferred,0);
    assert_eq!(state.supplied.len(),12);
}

#[test]
fn exact_joint_defers_dependent_proposals_and_keeps_a_zero_logit() {
    let (a,b,c,d)=(at(0,0),at(1,0),at(2,0),at(3,0));
    let mut state=fixture(4,&[(a,1)],&[b,c,d]);
    let joint=Joint{vars:vec![b,c,d],table:(1..=2).flat_map(|x|(1..=2).map(move |y|(vec![x,y,x],0.25))).collect()};
    let deltas=joint.delta(&[b,c,d],|_|1);
    assert!((deltas[0]-2f64.ln()).abs()<1e-12 && deltas[1].abs()<1e-12 && (deltas[2]-2f64.ln()).abs()<1e-12);
    let births=plan(4,0.5);
    let revisions=state.plan_revisions(&births,|field|{assert_eq!(field,a);0.0}).unwrap();
    state.apply_revisions(&revisions);
    let mut law=Law::new(4,&[(b,-0.5),(c,-0.01),(d,-0.5)],Delta::Exact(joint));
    let report=reverse_call(&mut state,&mut law,&births,TAU,revisions).unwrap();
    assert_eq!(report.held_remask_logits,[(a,0.0)]);
    assert!(report.remasked.is_empty());
    assert_eq!(report.committed,[(c,FieldValue::Value(1))]);
    assert_eq!(report.deferred,2);
}

#[test]
fn h158_dependence_scores_only_the_highest_confidence_due_field_per_slot() {
    let (a0,a1,a2,b0,b1)=(at(0,0),at(0,1),at(0,2),at(1,0),at(1,1));
    let mut state=fixture(2,&[],&[a0,a1,a2,b0,b1]);
    state.reveal_levels[b1.slot][b1.field]=0.1;
    let mut law=Law::new(2,&[(a0,-0.5),(a1,-0.2),(a2,-0.2),(b0,-0.1),(b1,0.0)],
        Delta::Scripted(BTreeMap::from([(b0,0.9)])));
    let report=reverse_call(&mut state,&mut law,&plan(2,0.5),TAU,CallReport::default()).unwrap();

    assert_eq!(law.asked,[vec![b0,a1]]);
    assert_eq!((report.due,report.candidates,report.deferred),(4,2,3));
    assert_eq!(report.committed,[(a1,FieldValue::Value(1))]);
    assert_eq!(report.dependence_sum,0.9);
    for field in [a0,a2,b0] {
        assert_eq!(state.value(field),None);
        assert_eq!(state.reveal_level(field),1.0);
    }
    let last=reverse_call(&mut state,&mut law,&plan(2,0.0),TAU,CallReport::default()).unwrap();
    assert_eq!(last.committed.iter().map(|&(field,_)|field).collect::<Vec<_>>(),[a0,a2,b0,b1]);
    assert_eq!(law.asked.len(),1);
}

#[test]
fn h154_prepass_revises_without_due_fields_and_keeps_reveal_levels() {
    let (a,b)=(at(0,0),at(1,0));
    let mut state=fixture(2,&[(a,1),(b,1)],&[]);
    state.reveal_levels[a.slot][a.field]=0.2;
    state.reveal_levels[b.slot][b.field]=0.2;
    let births=plan(2,0.5);
    let revisions=state.plan_revisions(&births,|field|if field==a{0.2}else{0.1}).unwrap();
    state.apply_revisions(&revisions);
    let mut law=Law::new(2,&[],Delta::Scripted(BTreeMap::new()));
    let report=reverse_call(&mut state,&mut law,&births,TAU,revisions).unwrap();
    assert_eq!(report.remasked,[a,b]);
    assert_eq!(report.candidates,0);
    assert!(law.asked.is_empty());
    assert_eq!(state.reveal_level(a),0.2);
    let mut law=Law::new(2,&[(a,-0.1),(b,-0.1)],Delta::Scripted(BTreeMap::new()));
    law.facts[0][RELATION]=2;
    let report=reverse_call(&mut state,&mut law,&plan(2,0.125),TAU,CallReport::default()).unwrap();
    assert_eq!(report.returned_changed,1);
    assert_eq!(report.returned_same,1);
    assert_eq!(state.value(a),Some(FieldValue::Value(2)));
}

#[test]
fn wave4b_natural_stop_reopens_predictions_and_respects_the_call_cap() {
    let (a,b)=(at(0,0),at(1,0));
    for at_call_cap in [false,true] {
        let mut state=fixture(2,&[(a,1)],&[b]);
        let mut births=SlotBirthPlan{kind:OpeningKind::NaturalStop,terminal:true,..plan(2,0.0)};
        let revisions=state.plan_revisions(&births,|field|{assert_eq!(field,a);1.0}).unwrap();
        assert_eq!(revisions.remasked,[a]);
        state.apply_revisions(&revisions);
        continue_after_revisions(&mut births,&revisions,at_call_cap);
        assert!(!births.terminal);
        assert_eq!(births.cap_terminal,at_call_cap);
        assert_eq!(births.next_level,if at_call_cap {0.0} else {births.birth_level/2.0});
        if !at_call_cap {assert_eq!(births.kind,OpeningKind::Continue);continue;}
        let mut law=Law::new(2,&[],Delta::Scripted(BTreeMap::new()));
        law.facts[0][RELATION]=2;
        law.facts[1][RELATION]=2;
        let report=reverse_call(&mut state,&mut law,&births,TAU,revisions).unwrap();
        assert!(report.committed.contains(&(a,FieldValue::Value(2))));
        assert!(report.committed.contains(&(b,FieldValue::Value(2))));
        assert_eq!(report.remasked,[a]);
        assert_eq!(law.seen.len(),1);
        assert_eq!(state.value(a),Some(FieldValue::Value(2)));
    }
}

#[test]
fn h154_prepass_rejects_nonfinite_logits_before_changing_state() {
    let a=at(0,0);
    let mut state=fixture(1,&[(a,1)],&[]);
    let before=state.clone();
    assert!(state.plan_revisions(&plan(1,0.5),|_|f64::INFINITY).is_err());
    assert_eq!(state.revealed,before.revealed);
    assert!(state.remasked_values.is_empty());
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

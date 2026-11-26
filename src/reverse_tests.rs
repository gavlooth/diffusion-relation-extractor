//! Host transition checks with fixed keys. EMPTY is test label zero, not a suffix.
use super::*;
use dre_relations::slot_born::OpeningKind;
use rand::{SeedableRng,rngs::StdRng};

fn at(slot:usize,field:usize)->FieldRef {FieldRef{slot,field}}
fn plan(existing:usize,newborn:usize,t:f64,next:f64)->SlotBirthPlan {
    SlotBirthPlan{first_newborn_id:existing,newborn_count:newborn,birth_level:t,next_level:next,
        existing_reveal_probability:(t-next)/t,kind:if next==0.0 {OpeningKind::NaturalStop}
            else if newborn>0 {OpeningKind::Open}else{OpeningKind::Continue},
        terminal:next==0.0,cap_terminal:false,futile:false}
}

struct Law {
    draw:DocumentSample,draws:usize,marked:Vec<FieldRef>,scored:Vec<FieldRef>,
    proposal:f64,held:f64,delta:BTreeMap<FieldRef,f64>,
}
impl Law {
    fn new(facts:Vec<[usize;CHAIN_FIELDS]>)->Self {
        let endpoints=facts.iter().map(|f|std::array::from_fn(|i|dre_relations::pointer::PointerEndpoint {token:f[i+1],byte_offset:0})).collect();
        Self{draw:DocumentSample{count:facts.iter().filter(|f|f[0]!=0).count(),facts,endpoints},draws:0,
            marked:Vec::new(),scored:Vec::new(),proposal:-1.0,held:0.0,delta:BTreeMap::new()}
    }
}
impl CallLaw for Law {
    fn draw(&mut self,_:&Condition)->Result<DocumentSample,String> {self.draws+=1;Ok(self.draw.clone())}
    fn value(&self,d:&DocumentSample,f:FieldRef)->FieldValue {
        if d.facts[f.slot][0]==0 {FieldValue::Empty}else{FieldValue::Value(d.facts[f.slot][f.field])}
    }
    fn scores(&mut self,_:&Condition,_:&DocumentSample,h:&[FieldRef],r:&[FieldRef])->Result<(Vec<f64>,Vec<f64>),String> {
        self.marked=h.to_vec();self.scored=r.to_vec();Ok((vec![self.proposal;h.len()],vec![self.held;r.len()]))
    }
    fn dependence(&mut self,_:&Condition,_:&DocumentSample,c:&[FieldRef])->Result<Vec<f64>,String>{
        Ok(c.iter().map(|f|self.delta.get(f).copied().unwrap_or(0.0)).collect())
    }
}

#[test]
fn zero_birth_stop_completes_an_actual_joint_draw() {
    let mut state=TrajectoryState::new(BTreeMap::new()).unwrap();
    let step=plan(0,0,1.0,0.0);
    state.append_births(&step).unwrap();
    let mut law=Law::new(Vec::new());
    let report=reverse_call(&mut state,&mut law,&step,0.05,&mut StdRng::seed_from_u64(9)).unwrap();
    assert_eq!((law.draws,state.slots,report.hidden),(1,0,0));
}

#[test]
fn supplied_empty_is_fixed_predicted_empty_can_reopen_and_neither_closes_later_slots() {
    let mut state=TrajectoryState::new(BTreeMap::from([(at(0,0),FieldValue::Empty)])).unwrap();
    assert!(state.reveal(at(0,2),FieldValue::Value(1),0.0).is_err());
    state.append_births(&plan(1,2,1.0,0.5)).unwrap();
    state.reveal(at(1,0),FieldValue::Empty,-1.0).unwrap();
    let step=plan(3,1,0.5,1e-15);
    state.append_births(&step).unwrap();
    let mut law=Law::new(vec![[0;5],[0;5],[2;5],[0;5]]);
    law.held=-3.0;
    let mut rng=StdRng::seed_from_u64(21);
    let report=reverse_call(&mut state,&mut law,&step,0.05,&mut rng).unwrap();
    assert_eq!(report.remasked,[at(1,0)]);
    assert_eq!(law.scored,[at(1,0)]);
    assert!(!law.marked.contains(&at(3,0))); // not closed at birth
    assert_eq!(state.value(at(2,0)),Some(FieldValue::Value(2)));
    assert_eq!(state.birth_levels,[1.0,1.0,1.0,0.5]);
    assert_eq!(state.condition().empty_slots,BTreeSet::from([0]));
    assert!(state.append_births(&step).is_err()); // no recycled IDs

    let step=plan(4,0,1e-15,0.0);
    law.draw.facts[1]=[3;5];law.draw.count=2;
    let report=reverse_call(&mut state,&mut law,&step,0.05,&mut rng).unwrap();
    assert_eq!(report.returned_changed,1);
    assert_eq!(state.value(at(1,0)),Some(FieldValue::Value(3)));
    assert_eq!(state.condition().empty_slots,BTreeSet::from([0,3]));
    assert_eq!(report.empty_commits,1);
}

#[test]
fn local_observation_conflicts_fail_for_both_supplied_and_predicted_fields() {
    for (a,b) in [(at(0,0),at(0,1)),(at(0,1),at(0,0)),(at(0,1),at(0,2))] {
        assert!(TrajectoryState::new(BTreeMap::from([(a,FieldValue::Empty),(b,FieldValue::Value(1))])).is_err());
        let mut state=TrajectoryState::new(BTreeMap::from([(a,FieldValue::Value(1))])).unwrap();
        assert!(state.reveal(b,FieldValue::Empty,-1.0).is_err());
        assert_eq!(state.value(b),None);
    }
    let mut state=TrajectoryState::new(BTreeMap::from([(at(0,0),FieldValue::Empty)])).unwrap();
    let mut bad=Law::new(vec![[1;5]]);
    assert!(reverse_call(&mut state,&mut bad,&plan(1,0,1.0,0.0),0.05,&mut StdRng::seed_from_u64(4)).is_err());
}

#[test]
fn old_and_newborn_fields_follow_different_forward_laws() {
    let mut rng=StdRng::seed_from_u64(52);
    let mut hits=[0usize;2];
    let mut law=Law::new(vec![[1;5],[1;5]]);
    let step=plan(1,1,0.5,0.25);
    let mut original=TrajectoryState::new(BTreeMap::new()).unwrap();
    original.append_births(&plan(0,1,1.0,0.5)).unwrap();
    original.append_births(&step).unwrap();
    let draws=8192;
    for _ in 0..draws {
        let mut state=original.clone();
        let report=reverse_call(&mut state,&mut law,&step,0.05,&mut rng).unwrap();
        for (f,_) in report.committed {hits[f.slot]+=1;}
    }
    for (count,expected) in hits.into_iter().zip([0.5,1.0-2.0f64.ln()]) {
        let frequency=count as f64/(5*draws) as f64;
        assert!((frequency-expected).abs()<0.012,"frequency {frequency}, expected {expected}");
    }
}

#[test]
fn dependence_defers_correlated_fields_and_selects_lowest_if_all_deferred() {
    let mut state=TrajectoryState::new(BTreeMap::new()).unwrap();
    state.append_births(&plan(0,1,1.0,0.5)).unwrap();
    let step=plan(1,0,0.5,1e-15);
    let mut law=Law::new(vec![[1;5]]);let mut rng=StdRng::seed_from_u64(4);
    law.delta.insert(at(0,0),0.9);
    let report=reverse_call(&mut state.clone(),&mut law,&step,0.05,&mut rng).unwrap();
    assert_eq!((report.candidates,report.deferred,report.committed.len()),(5,1,4));
    for i in 1..5 {law.delta.insert(at(0,i),0.1*i as f64);}
    let report=reverse_call(&mut state,&mut law,&step,0.05,&mut rng).unwrap();
    assert_eq!(report.committed,[(at(0,1),FieldValue::Value(1))]);
    assert_eq!(report.deferred,4);
}

/// T15: with random reveal marks and no re-masking/deferral, the reverse law is the
/// product of the per-call conditionals. The toy has two equally legal documents: every
/// field of both slots equals the same bit. One observation fixes every later draw.
#[test]
fn random_marks_recover_the_fixed_joint_and_the_product_of_changing_conditionals() {
    struct Binary { rng:StdRng,p:f64 }
    impl CallLaw for Binary {
        fn draw(&mut self,c:&Condition)->Result<DocumentSample,String> {
            let bit=c.values.values().next().copied().unwrap_or_else(||1+usize::from(self.rng.random::<f64>()<self.p));
            Ok(DocumentSample{count:2,facts:vec![[bit;5];2],
                endpoints:vec![[dre_relations::pointer::PointerEndpoint {token:bit,byte_offset:0};4];2]})
        }
        fn value(&self,d:&DocumentSample,f:FieldRef)->FieldValue {FieldValue::Value(d.facts[f.slot][f.field])}
        fn scores(&mut self,_:&Condition,_:&DocumentSample,h:&[FieldRef],r:&[FieldRef])->Result<(Vec<f64>,Vec<f64>),String> {
            Ok((vec![0.;h.len()],vec![0.;r.len()]))
        }
        fn dependence(&mut self,_:&Condition,_:&DocumentSample,c:&[FieldRef])->Result<Vec<f64>,String>{Ok(vec![0.;c.len()])}
    }
    let mut law=Binary{rng:StdRng::seed_from_u64(43),p:0.25};let mut rng=StdRng::seed_from_u64(91);
    let initial=TrajectoryState::new(BTreeMap::new()).unwrap();
    let birth=plan(0,2,1.0,0.5);let first=plan(2,0,0.5,0.475);let last=plan(2,0,0.475,0.0);
    for terminal_probability in [0.25,0.8] {
        let mut high=0;let draws=8192;
        for _ in 0..draws {
            let mut state=initial.clone();state.append_births(&birth).unwrap();law.p=0.25;
            reverse_call(&mut state,&mut law,&first,0.05,&mut rng).unwrap();
            law.p=terminal_probability;
            reverse_call(&mut state,&mut law,&last,0.05,&mut rng).unwrap();
            let bit=state.value(at(0,0)).unwrap();
            assert!((0..2).all(|s|(0..5).all(|f|state.value(at(s,f))==Some(bit))));
            high+=usize::from(bit==FieldValue::Value(2));
        }
        let no_observation=0.95f64.powi(10);
        let expected=0.25*(1.-no_observation)+terminal_probability*no_observation;
        assert!((high as f64/draws as f64-expected).abs()<0.025);
    }
}

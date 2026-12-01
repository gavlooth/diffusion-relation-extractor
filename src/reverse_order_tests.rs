//! H123 tests for Bayes leave-one-out revision (`r_f < -ln 2`) and descending order-statistic
//! newborn lifetimes in `reverse_call` and `TrajectoryState::append_births`.
use super::*;
use dre_relations::slot_born::OpeningKind;
use rand::{SeedableRng,rngs::StdRng};

const TAU:f64=0.05;

fn at(slot:usize,field:usize)->FieldRef {FieldRef{slot,field}}

fn plan(slots:usize,next:f64)->SlotBirthPlan {
    SlotBirthPlan{first_newborn_id:slots,newborn_count:0,birth_level:1.0,next_level:next,
        kind:if next==0.0 {OpeningKind::NaturalStop}else{OpeningKind::Continue},terminal:next==0.0,cap_terminal:false}
}

fn fixture(slots:usize,held:&[(FieldRef,usize)],hidden:&[FieldRef])->TrajectoryState {
    let open=held.iter().map(|&(field,_)|field).chain(hidden.iter().copied()).collect::<BTreeSet<_>>();
    let supplied=(0..slots).flat_map(|slot|(0..CHAIN_FIELDS).map(move |field|at(slot,field)))
        .filter(|field|!open.contains(field)).map(|field|(field,FieldValue::Value(1))).collect();
    let mut state=TrajectoryState::new(supplied,&mut StdRng::seed_from_u64(0)).unwrap();
    for slot in 0..slots {state.reveal_levels[slot]=state.reveal_levels[slot].map(|level|if level.is_nan() {level} else {1.0});}
    for &(field,value) in held {state.reveal(field,FieldValue::Value(value),0.0).unwrap();}
    state
}

struct Law {
    facts:Vec<[usize;CHAIN_FIELDS]>,confidence:BTreeMap<FieldRef,f64>,held:BTreeMap<FieldRef,f64>,
    delta:BTreeMap<FieldRef,f64>,seen:Vec<(&'static str,Condition)>,scored:Vec<FieldRef>,
}
impl Law {
    fn new(slots:usize,confidence:&[(FieldRef,f64)],held:&[(FieldRef,f64)],delta:&[(FieldRef,f64)])->Self {
        Self{facts:vec![[1;CHAIN_FIELDS];slots],confidence:confidence.iter().copied().collect(),
            held:held.iter().copied().collect(),delta:delta.iter().copied().collect(),seen:Vec::new(),scored:Vec::new()}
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
    fn scores(&mut self,condition:&Condition,_:&DocumentSample,hidden:&[FieldRef],revealed:&[FieldRef])->Result<(Vec<f64>,Vec<f64>),String> {
        self.seen.push(("scores",condition.clone()));
        self.scored=revealed.to_vec();
        Ok((hidden.iter().map(|f|self.confidence[f]).collect(),revealed.iter().map(|f|self.held[f]).collect()))
    }
    fn dependence(&mut self,condition:&Condition,_:&DocumentSample,candidates:&[FieldRef])->Result<Vec<f64>,String> {
        self.seen.push(("dependence",condition.clone()));
        Ok(candidates.iter().map(|f|self.delta.get(f).copied().unwrap_or(0.0)).collect())
    }
}

fn sorted(mut fields:Vec<FieldRef>)->Vec<FieldRef> {fields.sort();fields}
fn committed(report:&CallReport)->Vec<FieldRef> {sorted(report.committed.iter().map(|&(f,_)|f).collect())}
fn evicted(report:&CallReport)->Vec<FieldRef> {sorted(report.remasked.clone())}

#[test]
fn bayes_loo_keeps_supported_held_fields_even_when_new_candidates_score_higher() {
    let (a1,a2,b,c)=(at(0,0),at(1,0),at(2,0),at(3,0));
    let mut state=fixture(4,&[(a1,1),(a2,1)],&[b,c]);
    let start=state.condition();
    // Both held fields have P(held | rest) >= 0.5 (scores -0.4 and -ln(2)), while new candidates
    // score much higher (-0.001). Neither held field is cannibalized.
    let mut law=Law::new(4,&[(b,-0.001),(c,-0.001)],&[(a1,-0.4),(a2,-std::f64::consts::LN_2)],&[]);
    let report=reverse_call(&mut state,&mut law,&plan(4,0.5),TAU).unwrap();
    assert!(evicted(&report).is_empty(),"supported held fields must not be evicted by unrelated commits");
    assert_eq!(committed(&report),vec![b,c]);
    assert_eq!(report.kept_fields,2);
    assert!(law.seen.iter().all(|(_,cond)|cond==&start),"every query sees the call's starting condition");
}

#[test]
fn bayes_loo_remasks_only_contradicted_held_fields_and_supports_revision_and_no_marks() {
    let (a1,a2,b)=(at(0,0),at(1,0),at(2,0));
    let mut state=fixture(3,&[(a1,1),(a2,1)],&[b]);
    // a1 is supported (-0.2 >= -ln 2); a2 is contradicted (-1.2 < -ln 2).
    let mut law=Law::new(3,&[(b,-0.5)],&[(a1,-0.2),(a2,-1.2)],&[]);
    let report=reverse_call(&mut state,&mut law,&plan(3,0.5),TAU).unwrap();
    assert_eq!(evicted(&report),vec![a2]);
    assert_eq!(committed(&report),vec![b]);
    assert_eq!(report.kept_fields,1);
    assert_eq!(state.value(a1),Some(FieldValue::Value(1)));
    assert_eq!(state.value(a2),None);

    // Next call: a2 returns with a new value; a1 is contradicted with no other marks and still revises.
    let mut law=Law::new(3,&[(a2,-0.1)],&[(a1,-0.9),(b,-0.05)],&[]);
    law.facts[1][RELATION]=2;
    let report=reverse_call(&mut state,&mut law,&plan(3,0.25),TAU).unwrap();
    assert_eq!(evicted(&report),vec![a1]);
    assert_eq!(committed(&report),vec![a2]);
    assert_eq!((report.returned_changed,report.returned_same),(1,0));
    assert_eq!(state.value(a2),Some(FieldValue::Value(2)));

    // Even with zero due marks, a contradicted held field is re-masked, while supplied fields never are.
    let mut state=fixture(1,&[(a1,1)],&[]);
    let mut law=Law::new(1,&[],&[(a1,-1.0)],&[]);
    let report=reverse_call(&mut state,&mut law,&plan(1,0.5),TAU).unwrap();
    assert_eq!((evicted(&report),committed(&report)),(vec![a1],Vec::new()));
    assert!(law.scored.iter().all(|f|!state.supplied.contains_key(f)));

    // Terminal call commits every mark and re-masks nothing.
    let mut state=fixture(2,&[(a1,1)],&[at(1,0)]);
    let mut law=Law::new(2,&[(at(1,0),-0.5)],&[(a1,-5.0)],&[]);
    let report=reverse_call(&mut state,&mut law,&plan(2,0.0),TAU).unwrap();
    assert_eq!((evicted(&report),committed(&report)),(Vec::new(),vec![at(1,0)]));
}

#[test]
fn newborn_lifetimes_follow_descending_order_statistics_across_slots() {
    // Average reveal level across many independent draws decreases monotonically with newborn index,
    // matching sorted order statistics τ_(0) ≥ τ_(1) ≥ … ≥ τ_(B-1) in (t', t].
    let trials=4000;
    let batch=4;
    let mut sums=[0.0f64;4];
    let mut rng=StdRng::seed_from_u64(42);
    for _ in 0..trials {
        let mut state=TrajectoryState::new(BTreeMap::new(),&mut rng).unwrap();
        let births=SlotBirthPlan{first_newborn_id:0,newborn_count:batch,birth_level:1.0,next_level:0.2,
            kind:OpeningKind::Open,terminal:false,cap_terminal:false};
        state.append_births(&births,&mut rng).unwrap();
        for slot in 0..batch {
            let max_r=(0..CHAIN_FIELDS).map(|f|state.reveal_level(at(slot,f))).fold(0.0,f64::max);
            assert!(max_r>0.0 && max_r<=1.0);
            sums[slot]+=(0..CHAIN_FIELDS).map(|f|state.reveal_level(at(slot,f))).sum::<f64>()/CHAIN_FIELDS as f64;
        }
    }
    let means=sums.map(|s|s/trials as f64);
    // Analytic E[r_k] = 0.5 * E[τ_(k)] for B=4 i.i.d. U(0.2, 1.0]: E[τ_(k)] = 0.2 + 0.8 * (4 - k) / 5.
    for (k,&mean) in means.iter().enumerate() {
        let expected=0.5*(0.2+0.8*(batch-k) as f64/(batch+1) as f64);
        assert!((mean-expected).abs()<0.01,"slot {k} mean reveal level {mean:.4} differs from order-statistic expectation {expected:.4}");
    }
    assert!(means[0]>means[1] && means[1]>means[2] && means[2]>means[3]);
}

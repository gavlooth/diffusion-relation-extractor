//! T15 (the reverse process against the model) and T16 (one call) on toy document laws that
//! enumerate every complete document: two slots, relation ∈ {0, 1}, subject start ∈ {0, 1},
//! the other endpoints fixed at 0, so 1 + 4 + 16 = 21 documents. The toys' ten chain positions
//! are decoded in blocks of `TOY_BLOCK` positions (three blocks, edges inside both slots), so the
//! block form is exercised without a toy longer than S2's 32 positions.
use super::*;
use dre_relations::chain_circuit::RELATION;

struct Random(u64);
impl Random {
    fn next(&mut self)->u64 {
        self.0=self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z=self.0;z=(z^(z>>30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);z=(z^(z>>27)).wrapping_mul(0x94D0_49BB_1331_11EB);z^(z>>31)
    }
    fn uniform(&mut self)->f64 {(self.next()>>11) as f64/(1u64<<53) as f64}
}

const SLOTS:usize=2;
/// Calls per block (the step cap M).
const CALLS:usize=3;
const TOY_BLOCK:usize=4;

fn fresh()->TrajectoryState {
    let mut state=TrajectoryState::new(SLOTS,BTreeMap::new());
    state.block=TOY_BLOCK;
    state
}

fn documents()->Vec<DocumentSample> {
    let tuples=(0..4).map(|code|[code&1,code>>1,0,0,0]).collect::<Vec<_>>();
    let mut out=vec![DocumentSample{count:0,facts:vec![]}];
    for a in &tuples {out.push(DocumentSample{count:1,facts:vec![*a]});}
    for a in &tuples {for b in &tuples {out.push(DocumentSample{count:2,facts:vec![*a,*b]});}}
    out
}

fn matches(document:&DocumentSample,condition:&Condition)->bool {
    condition.values.iter().all(|(&field,&value)|drawn_value(document,field)==FieldValue::Value(value))
        &&condition.stopped_by.is_none_or(|bound|document.count<=bound)
        &&condition.continues_through.is_none_or(|slot|document.count>slot)
}

/// How a toy call scores: the exact circuit quantities, or random confidences with every
/// revealed field kept and equal δ (random selection, no re-masking, no deferral).
#[derive(Clone,Copy,PartialEq)]
enum Scoring {Exact,Random,FieldOrder}

/// A toy circuit: weights per document, optionally sharpened by the number of revealed values
/// (potentials that depend on the revealed set).
struct Toy {weights:Vec<f64>,sharpen:f64,scoring:Scoring,random:Random,revealed:usize}
impl Toy {
    fn law(&self,condition:&Condition)->Vec<(usize,f64)> {
        let documents=documents();
        let power=1.0+self.sharpen*self.revealed as f64;
        let mass=documents.iter().enumerate().filter(|(_,d)|matches(d,condition)).map(|(i,_)|(i,self.weights[i].powf(power))).collect::<Vec<_>>();
        let total=mass.iter().map(|(_,w)|w).sum::<f64>();
        mass.into_iter().map(|(i,w)|(i,w/total)).collect()
    }
    /// log P(fields take their values in `draw` | condition).
    fn log_joint(&self,condition:&Condition,draw:&DocumentSample,fields:&[FieldRef])->f64 {
        let documents=documents();
        self.law(condition).into_iter().filter(|&(i,_)|fields.iter().all(|&f|drawn_value(&documents[i],f)==drawn_value(draw,f)))
            .map(|(_,p)|p).sum::<f64>().ln()
    }
    /// log P(count satisfies `event` | condition).
    fn log_count(&self,condition:&Condition,event:impl Fn(usize)->bool)->f64 {
        let documents=documents();
        self.law(condition).into_iter().filter(|&(i,_)|event(documents[i].count)).map(|(_,p)|p).sum::<f64>().ln()
    }
    /// The stop hazard log P(count = slot | count ≥ slot, condition).
    fn hazard(&self,condition:&Condition,slot:usize)->f64 {
        self.log_count(condition,|count|count==slot)-self.log_count(condition,|count|count>=slot)
    }
}
impl CallLaw for Toy {
    fn draw(&mut self,condition:&Condition)->Result<DocumentSample,String> {
        self.revealed=condition.values.len()+usize::from(condition.stopped_by.is_some());
        let mut u=self.random.uniform();
        let law=self.law(condition);
        let index=law.iter().find(|&&(_,p)|{u-=p;u<0.0}).unwrap_or(law.last().ok_or("empty toy law")?).0;
        Ok(documents()[index].clone())
    }
    fn scores(&mut self,condition:&Condition,draw:&DocumentSample,hidden:&[FieldRef],revealed:&[FieldRef])->Result<(Vec<f64>,Vec<f64>),String> {
        Ok(match self.scoring {
            Scoring::Random=>(hidden.iter().map(|_|self.random.uniform()).collect(),vec![f64::INFINITY;revealed.len()]),
            Scoring::FieldOrder=>(hidden.iter().map(|f|-((f.slot*CHAIN_FIELDS+f.field) as f64)).collect(),vec![f64::INFINITY;revealed.len()]),
            // The production scores (chain_queries `scores`, `revealed_empty`): a positive field by
            // its probability given the revealed fields, a ∅ by the stop hazard.
            Scoring::Exact=>{
                let confidence=hidden.iter().map(|&f|if f.slot<draw.count {self.log_joint(condition,draw,&[f])}
                    else {self.hazard(condition,draw.count)}).collect();
                let remask=revealed.iter().map(|&f|{
                    let mut rest=condition.clone();
                    rest.values.remove(&f);
                    rest.continues_through=rest.values.keys().map(|g|g.slot).max();
                    self.log_joint(&rest,draw,&[f])
                }).collect();
                (confidence,remask)
            },
        })
    }
    fn revealed_empty(&mut self,condition:&Condition,field:FieldRef)->Result<f64,String> {
        if self.scoring!=Scoring::Exact {return Ok(f64::INFINITY);}
        Ok(self.hazard(condition,field.slot))
    }
    fn dependence(&mut self,condition:&Condition,draw:&DocumentSample,candidates:&[FieldRef])->Result<Vec<f64>,String> {
        if self.scoring!=Scoring::Exact {return Ok(vec![0.0;candidates.len()]);}
        let all=self.log_joint(condition,draw,candidates);
        Ok(candidates.iter().map(|&i|{
            let rest=candidates.iter().copied().filter(|&j|j!=i).collect::<Vec<_>>();
            (all-self.log_joint(condition,draw,&rest)-self.log_joint(condition,draw,&[i])).abs()
        }).collect())
    }
}

fn toy(scoring:Scoring,sharpen:f64,seed:u64)->Toy {
    let mut random=Random(seed);
    let weights=(0..documents().len()).map(|_|0.05+random.uniform()).collect();
    Toy {weights,sharpen,scoring,random:Random(seed^0xA5A5),revealed:0}
}

/// Runs block by block until no field is hidden.
fn decode(state:&mut TrajectoryState,law:&mut impl CallLaw,steps:usize)->usize {
    let mut calls=0;
    while state.active_block().is_some() {reverse_call(state,law,steps).unwrap();calls+=1;}
    calls
}

/// The output law of the block-wise reverse process, by Monte Carlo over `runs` trajectories.
fn output_law(law:&mut Toy,runs:usize)->BTreeMap<Vec<[usize;CHAIN_FIELDS]>,f64> {
    let mut counts=BTreeMap::new();
    for _ in 0..runs {
        let mut state=fresh();
        decode(&mut state,law,CALLS);
        *counts.entry(state.document().unwrap()).or_insert(0.0)+=1.0/runs as f64;
    }
    counts
}

fn total_variation(a:&BTreeMap<Vec<[usize;CHAIN_FIELDS]>,f64>,b:&BTreeMap<Vec<[usize;CHAIN_FIELDS]>,f64>)->f64 {
    a.keys().chain(b.keys()).collect::<std::collections::BTreeSet<_>>().into_iter()
        .map(|key|(a.get(key).unwrap_or(&0.0)-b.get(key).unwrap_or(&0.0)).abs()).sum::<f64>()/2.0
}

fn joint(law:&Toy)->BTreeMap<Vec<[usize;CHAIN_FIELDS]>,f64> {
    let documents=documents();
    law.law(&Condition::default()).into_iter().map(|(i,p)|(documents[i].facts.clone(),p)).collect()
}

/// T15: a fixed circuit, γ = 1, random selection, no re-masking: the reverse process outputs the
/// circuit's joint at the all-hidden state. With the confidence rule, re-masking and δ ranking it
/// differs (S2 §5); the test records by how much.
#[test]
fn reverse_process_outputs_the_joint_under_random_selection() {
    let runs=200_000;
    let mut random=toy(Scoring::Random,0.0,3);
    let reference=joint(&random);
    let distance=total_variation(&output_law(&mut random,runs),&reference);
    // Sampling error: 21 cells, each within a few standard errors of √(p(1−p)/R).
    assert!(distance<0.01,"total variation {distance} under random selection");
    let mut exact=toy(Scoring::Exact,0.0,3);
    let confident=total_variation(&output_law(&mut exact,runs/4),&reference);
    eprintln!("T15 total variation to the joint: random selection {distance:.4}, confidence + re-masking + δ ranking {confident:.4}");
    assert!(confident.is_finite());
}

/// Exact output law when the selection is fixed by the state (field order) and the circuit
/// depends on the revealed set: the product of the per-call joint conditionals along the order.
fn ordered_law(law:&Toy,state:&TrajectoryState,into:&mut BTreeMap<Vec<[usize;CHAIN_FIELDS]>,f64>,mass:f64) {
    let Some(block)=state.active_block() else {*into.entry(state.document().unwrap()).or_insert(0.0)+=mass;return;};
    let hidden=state.hidden().into_iter().filter(|&field|state.block_of(field)==block).collect::<Vec<_>>();
    let call=state.block_calls.get(&block).copied().unwrap_or(0);
    let width=if call+1>=CALLS {hidden.len()} else {hidden.len().div_ceil(CALLS-call)};
    let chosen=&hidden[..width];
    let condition=state.condition();
    let documents=documents();
    let at=Toy {weights:law.weights.clone(),sharpen:law.sharpen,scoring:law.scoring,random:Random(0),
        revealed:condition.values.len()+usize::from(condition.stopped_by.is_some())};
    let mut groups=BTreeMap::<Vec<FieldValue>,f64>::new();
    for (i,p) in at.law(&condition) {
        *groups.entry(chosen.iter().map(|&f|drawn_value(&documents[i],f)).collect()).or_insert(0.0)+=p;
    }
    for (values,p) in groups {
        let mut next=state.clone();
        *next.block_calls.entry(block).or_insert(0)+=1;
        for (&field,&value) in chosen.iter().zip(&values) {next.revealed.insert(field,value);}
        ordered_law(law,&next,into,mass*p);
    }
}

#[test]
fn reverse_law_is_the_product_of_per_call_conditionals() {
    let mut law=toy(Scoring::FieldOrder,0.7,5);
    let mut exact=BTreeMap::new();
    ordered_law(&law,&fresh(),&mut exact,1.0);
    assert!((exact.values().sum::<f64>()-1.0).abs()<1e-12);
    let distance=total_variation(&output_law(&mut law,200_000),&exact);
    assert!(distance<0.01,"total variation {distance}");
    // The sharpened circuit is not the all-hidden joint: the comparison above has power.
    assert!(total_variation(&exact,&joint(&law))>0.02);
}

/// A scripted call: a fixed draw, fixed scores and fixed δ; the fields scored and the conditions
/// of revealed ∅ scores are recorded.
struct Scripted {draw:DocumentSample,confidence:BTreeMap<FieldRef,f64>,remask:BTreeMap<FieldRef,f64>,dependence:BTreeMap<FieldRef,f64>,
    scored:Vec<Vec<FieldRef>>,asked:Vec<Vec<FieldRef>>,empty_asked:Vec<(Condition,FieldRef)>}
fn scripted(draw:DocumentSample)->Scripted {
    Scripted{draw,confidence:BTreeMap::new(),remask:BTreeMap::new(),dependence:BTreeMap::new(),scored:Vec::new(),asked:Vec::new(),empty_asked:Vec::new()}
}
impl CallLaw for Scripted {
    fn draw(&mut self,_:&Condition)->Result<DocumentSample,String> {Ok(self.draw.clone())}
    fn scores(&mut self,_:&Condition,_:&DocumentSample,hidden:&[FieldRef],revealed:&[FieldRef])->Result<(Vec<f64>,Vec<f64>),String> {
        self.scored.push(hidden.to_vec());
        Ok((hidden.iter().map(|f|self.confidence.get(f).copied().unwrap_or(-50.0)).collect(),
            revealed.iter().map(|f|self.remask.get(f).copied().unwrap_or(0.0)).collect()))
    }
    fn revealed_empty(&mut self,condition:&Condition,field:FieldRef)->Result<f64,String> {
        self.empty_asked.push((condition.clone(),field));
        Ok(self.remask.get(&field).copied().unwrap_or(0.0))
    }
    fn dependence(&mut self,_:&Condition,_:&DocumentSample,candidates:&[FieldRef])->Result<Vec<f64>,String> {
        self.asked.push(candidates.to_vec());
        Ok(candidates.iter().map(|f|self.dependence.get(f).copied().unwrap_or(0.0)).collect())
    }
}
fn at(slot:usize,field:usize)->FieldRef {FieldRef{slot,field}}

/// Candidates and the width come only from the active block (S2 Algorithm 3: 𝒰 = the masked
/// positions of the active block ℐ); a committed ∅ ends the list, so the next block never opens.
#[test]
fn candidates_come_from_the_active_block_and_the_end_closes_the_list() {
    // Eight slots, 40 positions: block 0 = positions 0–31 (slots 0–5 and slot 6 fields 0–1),
    // block 1 = positions 32–39. The draw stops at slot 3 (position 15, in block 0).
    let mut state=TrajectoryState::new(8,BTreeMap::new());
    let mut law=scripted(DocumentSample{count:3,facts:vec![[1;5];3]});
    let report=reverse_call(&mut state,&mut law,4).unwrap();
    // 32 hidden in the block, M = 4: w = ⌈32 / 4⌉ = 8 (S2's 8 tokens per step).
    assert_eq!((report.block,report.block_call,report.hidden,report.width),(0,0,32,8));
    assert_eq!(law.scored[0].len(),32);
    assert!(law.scored[0].iter().chain(report.committed.iter().map(|(field,_)|field)).all(|&field|state.block_of(field)==0));
    // Equal scores: field order. Call 2 commits positions 8–15, the ∅ at slot 3 among them.
    let report=reverse_call(&mut state,&mut law,4).unwrap();
    assert_eq!((report.block,report.block_call,report.width,report.empty_commits),(0,1,8,1));
    assert_eq!(state.stop_bound(),Some(3));
    assert_eq!(state.active_block(),None);
    assert_eq!(state.block_calls,BTreeMap::from([(0,2)]));
    assert_eq!(state.document().unwrap(),vec![[1;5];3]);
    // Nothing happens once the list is complete.
    let report=reverse_call(&mut state,&mut law,4).unwrap();
    assert!(report.committed.is_empty()&&law.scored.len()==2);
}

/// A re-masked end reopens the fields it implied; once the active block completes without an end,
/// the next block opens, with slot 6 straddling the block edge.
#[test]
fn a_remasked_end_reopens_the_next_block() {
    let mut state=TrajectoryState::new(8,BTreeMap::new());
    for slot in 0..3 {for field in 0..CHAIN_FIELDS {state.revealed.insert(at(slot,field),FieldValue::Value(1));}}
    state.revealed.remove(&at(2,3));
    state.revealed.remove(&at(2,4));
    state.revealed.insert(at(3,RELATION),FieldValue::Empty);
    assert_eq!((state.hidden(),state.active_block()),(vec![at(2,3),at(2,4)],Some(0)));
    // The draw runs to slot 7 (position 35, block 1); the ∅ scores below the hidden fields.
    let mut law=scripted(DocumentSample{count:7,facts:vec![[1;5];7]});
    law.remask.insert(at(3,RELATION),-60.0);
    // w = ⌈2 / 4⌉ = 1, places = 14 + 1: the ∅ (−60) falls below both hidden fields (−50).
    let report=reverse_call(&mut state,&mut law,4).unwrap();
    assert_eq!(report.remasked,vec![at(3,RELATION)]);
    assert_eq!((report.committed,report.deferred),(vec![(at(2,3),FieldValue::Value(1))],1));
    assert_eq!(state.stop_bound(),None);
    assert_eq!(state.active_block(),Some(0));
    // From here every revealed field outranks the hidden ones (no further re-masking).
    law.remask.clear();
    // Block 0 (positions 14–31 hidden) completes at its fourth call; then block 1 opens.
    while state.active_block()==Some(0) {reverse_call(&mut state,&mut law,4).unwrap();}
    assert_eq!(state.block_calls,BTreeMap::from([(0,4)]));
    assert_eq!(state.active_block(),Some(1));
    assert_eq!(state.hidden(),(2..CHAIN_FIELDS).map(|field|at(6,field)).chain((0..CHAIN_FIELDS).map(|field|at(7,field))).collect::<Vec<_>>());
    let report=reverse_call(&mut state,&mut law,4).unwrap();
    assert_eq!((report.block,report.block_call,report.hidden,report.width),(1,0,8,2));
    // The next call commits slot 6 field 4 and the end at slot 7 (equal scores, field order).
    assert_eq!(decode(&mut state,&mut law,4),1);
    assert_eq!(state.document().unwrap(),vec![[1;5];7]);
    assert_eq!(state.revealed.get(&at(3,RELATION)),Some(&FieldValue::Value(1)));
}

/// T16: places, re-masking with the held-row scores, deferral by δ, the implied ∅ tail and the
/// last call committing everything.
#[test]
fn one_call_places_remasks_defers_and_implies_the_tail() {
    // Four slots (20 positions, one block); slot 0 fully revealed with relation 1, its relation
    // scored low now.
    let mut state=TrajectoryState::new(4,BTreeMap::new());
    for field in 0..CHAIN_FIELDS {state.revealed.insert(at(0,field),FieldValue::Value(1));}
    state.committed_scores.extend((0..CHAIN_FIELDS).map(|field|(at(0,field),-0.5)));
    let draw=DocumentSample{count:2,facts:vec![[1;5],[0,1,1,1,1]]};
    let mut law=scripted(draw);
    // Hidden: 15 fields; the block's second call of M = 4: w = ⌈15 / 3⌉ = 5, places = 5 + 5 = 10.
    state.block_calls.insert(0,1);
    law.remask.insert(at(0,RELATION),-9.0);
    for field in 0..CHAIN_FIELDS {law.confidence.insert(at(1,field),-1.0-field as f64*0.1);}
    // Slot 2's relation is ∅ in the draw (count 2) and very confident.
    law.confidence.insert(at(2,RELATION),-0.01);
    law.dependence.insert(at(1,4),5.0);
    law.dependence.insert(at(1,3),4.0);
    let report=reverse_call(&mut state,&mut law,4).unwrap();
    assert_eq!((report.block,report.block_call,report.hidden,report.width,report.revealed),(0,1,15,5,5));
    // Ranking: four kept revealed (0.0) > slot 2 R (−0.01) > slot 1 (−1.0 … −1.4) > slot 0 R (−9).
    assert_eq!(report.remasked,vec![at(0,RELATION)]);
    assert_eq!(report.remasked_positive,1);
    assert_eq!(report.candidates,6);
    assert_eq!(law.asked.len(),1);
    // The two of highest δ among six candidates: one deferred (w = 5 of 6 commit).
    assert_eq!(report.deferred,1);
    assert!(!state.revealed.contains_key(&at(1,4)));
    assert_eq!(state.revealed.get(&at(1,3)),Some(&FieldValue::Value(1)));
    // EMPTY at slot 2 implies the rest of slot 2 and slot 3.
    assert_eq!(state.revealed.get(&at(2,RELATION)),Some(&FieldValue::Empty));
    assert_eq!(report.empty_commits,1);
    assert_eq!(report.implied,4+5);
    assert_eq!(state.stop_bound(),Some(2));
    assert!(!state.revealed.contains_key(&at(0,RELATION)));
    assert_eq!(state.remasked_values.get(&at(0,RELATION)),Some(&FieldValue::Value(1)));
    // The block's last call: every hidden field takes its drawn value; the re-masked relation
    // returns the same.
    state.block_calls.insert(0,3);
    let report=reverse_call(&mut state,&mut law,4).unwrap();
    assert_eq!(report.committed.len(),2);
    assert_eq!(report.returned_same,1);
    assert_eq!(state.document().unwrap(),vec![[1;5],[0,1,1,1,1]]);
    assert!(state.hidden().is_empty());
    // Re-masking the ∅ reopens the tail.
    let mut reopened=state.clone();
    reopened.revealed.remove(&at(2,RELATION));
    assert_eq!(reopened.hidden().len(),10);
}

/// A revealed ∅ competes for its place with r_f, the stop hazard at its slot given every other revealed field:
/// its own stop bound leaves the condition and the next-lowest revealed ∅ still bounds;
/// re-masking it reopens the fields it implied (plan §A4 steps 5 and 8).
#[test]
fn a_revealed_empty_is_scored_without_its_own_bound_and_remasking_reopens_the_tail() {
    let mut state=TrajectoryState::new(3,BTreeMap::new());
    state.revealed.insert(at(2,RELATION),FieldValue::Empty);
    state.revealed.insert(at(1,3),FieldValue::Empty);
    assert_eq!((state.stop_bound(),state.predicted(),state.hidden().len()),(Some(1),vec![at(1,3)],5));
    let draw=DocumentSample{count:1,facts:vec![[1;5]]};
    let mut law=scripted(draw);
    law.remask.insert(at(1,3),-60.0);
    let report=reverse_call(&mut state,&mut law,3).unwrap();
    assert_eq!(law.empty_asked,vec![(Condition{values:BTreeMap::new(),stopped_by:Some(2),continues_through:None},at(1,3))]);
    // w = ⌈5 / 3⌉ = 2, places = 1 + 2: three hidden fields (−50) outrank the ∅ (−60).
    assert_eq!(report.remasked,vec![at(1,3)]);
    assert_eq!(report.remasked_positive,0);
    assert_eq!((report.candidates,report.committed.len(),report.deferred),(3,2,1));
    // The bound moves to the relation ∅ of slot 2: slot 1 is hidden again.
    assert_eq!(state.stop_bound(),Some(2));
    assert_eq!(state.hidden().len(),3+5);
    assert_eq!(state.remasked_values.get(&at(1,3)),Some(&FieldValue::Empty));
}

/// S2's τ form (commit {δ < τ}, else argmin δ), kept here only to compare with the schedule:
/// with all δ above τ the paper commits one field where the schedule commits w_k.
fn paper_commits(dependence:&[f64],threshold:f64)->usize {
    let below=dependence.iter().filter(|&&d|d<threshold).count();
    below.max(usize::from(!dependence.is_empty()))
}

#[test]
fn schedule_count_against_the_papers_threshold_form() {
    let mut law=toy(Scoring::Exact,0.0,9);
    let mut state=fresh();
    let condition=state.condition();
    let draw=law.draw(&condition).unwrap();
    let hidden=state.hidden().into_iter().filter(|&field|state.block_of(field)==0).collect::<Vec<_>>();
    let dependence=law.dependence(&condition,&draw,&hidden).unwrap();
    let report=reverse_call(&mut state,&mut law,CALLS).unwrap();
    for threshold in [0.05,0.5,5.0] {
        eprintln!("τ = {threshold}: paper commits {} of {} candidates; the schedule commits {}",
            paper_commits(&dependence,threshold),hidden.len(),report.committed.len());
    }
    assert_eq!(paper_commits(&[3.0,4.0],1.0),1);
    assert_eq!(report.committed.len(),report.width);
}

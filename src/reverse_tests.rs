//! T15 (the reverse process against the model) and T16 (one call) on toy document laws that
//! enumerate every complete document: two slots, relation ∈ {0, 1}, subject start ∈ {0, 1},
//! the other endpoints fixed at 0, so 1 + 4 + 16 = 21 documents. The toys' ten chain positions
//! are decoded in blocks of `TOY_BLOCK` positions (three blocks, edges inside both slots), so the
//! block form is exercised without a toy longer than S2's 32 positions. A trajectory starts on one
//! block (positions 0–3, slot 0 cut after its object start) and grows to 8 positions, then to the
//! cap (H054); the tests of one call and of a fixed slot set start on the full canvas (`wide`).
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

/// The dependence threshold τ at its setting's default (read once: the default config builds the
/// ontology constraint specs).
static THRESHOLD:std::sync::LazyLock<f64>=std::sync::LazyLock::new(||crate::config::GuidanceConfig::new().dependence_threshold);
fn threshold()->f64 {*THRESHOLD}

/// A trajectory on the full canvas of `slots` slots in blocks of `block` positions.
fn wide(slots:usize,block:usize)->TrajectoryState {
    let mut state=TrajectoryState::new(slots,block,BTreeMap::new());
    (state.slots,state.end)=(slots,CanvasEnd::Cap);
    state
}

fn fresh()->TrajectoryState {wide(SLOTS,TOY_BLOCK)}

/// A trajectory on the one-block canvas of the toy, growing as it decodes.
fn growing()->TrajectoryState {TrajectoryState::new(SLOTS,TOY_BLOCK,BTreeMap::new())}

/// Chain positions on the canvas: the toy's potentials may depend on it (`Toy::widen`).
fn canvas_positions(state:&TrajectoryState)->usize {
    match state.end {CanvasEnd::Open{edge}=>edge,CanvasEnd::Cap=>state.cap*CHAIN_FIELDS}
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
/// (potentials that depend on the revealed set) and by the chain positions on the canvas
/// (potentials that change when the canvas grows). On a canvas the toy draws a complete document
/// and the trajectory reads only the canvas's fields: the canvas law is the marginal of the toy's
/// law at that canvas, as the open end makes it for the chain circuit.
struct Toy {weights:Vec<f64>,sharpen:f64,widen:f64,scoring:Scoring,random:Random,revealed:usize,canvas:usize}
impl Toy {
    fn law(&self,condition:&Condition)->Vec<(usize,f64)> {
        let documents=documents();
        let power=1.0+self.sharpen*self.revealed as f64+self.widen*self.canvas as f64;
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
    Toy {weights,sharpen,widen:0.0,scoring,random:Random(seed^0xA5A5),revealed:0,canvas:SLOTS*CHAIN_FIELDS}
}

/// Runs block by block, growing the canvas, until no field is hidden.
fn decode(state:&mut TrajectoryState,law:&mut impl CallLaw,steps:usize)->usize {
    let mut calls=0;
    loop {
        if state.grows() {state.grow();continue;}
        if state.active_block().is_none() {return calls;}
        reverse_call(state,law,steps,threshold()).unwrap();calls+=1;
    }
}

/// The output law of the block-wise reverse process from `start`, by Monte Carlo over `runs`
/// trajectories; the toy reads each call's canvas.
fn output_law(law:&mut Toy,runs:usize,start:fn()->TrajectoryState)->BTreeMap<Vec<[usize;CHAIN_FIELDS]>,f64> {
    let mut counts=BTreeMap::new();
    for _ in 0..runs {
        let mut state=start();
        loop {
            if state.grows() {state.grow();continue;}
            if state.active_block().is_none() {break;}
            law.canvas=canvas_positions(&state);
            reverse_call(&mut state,law,CALLS,threshold()).unwrap();
        }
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
/// circuit's joint at the all-hidden state. With the confidence rule, re-masking and δ deferral it
/// differs (S2 §5); the test records by how much.
#[test]
fn reverse_process_outputs_the_joint_under_random_selection() {
    let runs=200_000;
    let mut random=toy(Scoring::Random,0.0,3);
    let reference=joint(&random);
    let distance=total_variation(&output_law(&mut random,runs,fresh),&reference);
    // Sampling error: 21 cells, each within a few standard errors of √(p(1−p)/R).
    assert!(distance<0.01,"total variation {distance} under random selection");
    let mut exact=toy(Scoring::Exact,0.0,3);
    let confident=total_variation(&output_law(&mut exact,runs/4,fresh),&reference);
    eprintln!("T15 total variation to the joint: random selection {distance:.4}, confidence + re-masking + δ deferral {confident:.4}");
    assert!(confident.is_finite());
}

/// Exact output law when the selection is fixed by the state (field order) and the circuit
/// depends on the revealed set and the canvas: the product of the per-call joint conditionals
/// along the order, each call normalised on the revealed prefix under its own canvas's potentials.
fn ordered_law(law:&Toy,state:&TrajectoryState,into:&mut BTreeMap<Vec<[usize;CHAIN_FIELDS]>,f64>,mass:f64) {
    if state.grows() {let mut wider=state.clone();wider.grow();ordered_law(law,&wider,into,mass);return;}
    let Some(block)=state.active_block() else {*into.entry(state.document().unwrap()).or_insert(0.0)+=mass;return;};
    let hidden=state.hidden().into_iter().filter(|&field|state.block_of(field)==block).collect::<Vec<_>>();
    let call=state.block_calls.get(&block).copied().unwrap_or(0);
    let width=if call+1>=CALLS {hidden.len()} else {hidden.len().div_ceil(CALLS-call)};
    let chosen=&hidden[..width];
    let condition=state.condition();
    let documents=documents();
    let at=Toy {weights:law.weights.clone(),sharpen:law.sharpen,widen:law.widen,scoring:law.scoring,random:Random(0),
        revealed:condition.values.len()+usize::from(condition.stopped_by.is_some()),canvas:canvas_positions(state)};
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
    let distance=total_variation(&output_law(&mut law,200_000,fresh),&exact);
    assert!(distance<0.01,"total variation {distance}");
    // The sharpened circuit is not the all-hidden joint: the comparison above has power.
    assert!(total_variation(&exact,&joint(&law))>0.02);
}

/// H054 growth with fixed potentials (entry tests/0 growth_check, first part): a trajectory that
/// starts on one block and grows (edges inside both slots, an early stop possible) outputs the
/// circuit's joint under random selection, γ = 1 and no re-masking, as starting wide does (T15).
#[test]
fn growing_from_one_block_outputs_the_joint_under_random_selection() {
    let runs=200_000;
    let mut random=toy(Scoring::Random,0.0,7);
    let reference=joint(&random);
    let growing_distance=total_variation(&output_law(&mut random,runs,growing),&reference);
    let wide_distance=total_variation(&output_law(&mut random,runs,fresh),&reference);
    eprintln!("growth, fixed potentials: total variation to the joint {growing_distance:.4} growing, {wide_distance:.4} starting wide");
    assert!(growing_distance<0.01,"total variation {growing_distance} growing from one block");
    assert!(wide_distance<0.01,"total variation {wide_distance} starting wide");
}

/// H054 growth with potentials that change when the canvas grows and with the revealed set (the
/// role soft evidence plays) (entry tests/0 growth_check, second part): with the selection fixed by
/// field order, the growing trajectory's output law is the product of the per-call conditionals,
/// each normalised on the committed prefix under its own canvas's potentials (the rebuilt circuit,
/// never the short canvas's probability of the prefix). The difference from starting wide is reported.
#[test]
fn growing_law_is_the_product_of_per_call_conditionals_on_each_canvas() {
    let mut law=toy(Scoring::FieldOrder,0.4,11);
    law.widen=0.15;
    let mut exact=BTreeMap::new();
    ordered_law(&law,&growing(),&mut exact,1.0);
    assert!((exact.values().sum::<f64>()-1.0).abs()<1e-12);
    let distance=total_variation(&output_law(&mut law,200_000,growing),&exact);
    assert!(distance<0.01,"total variation {distance}");
    let mut wide=BTreeMap::new();
    ordered_law(&law,&fresh(),&mut wide,1.0);
    let from_wide=total_variation(&exact,&wide);
    eprintln!("growth, potentials changing with the canvas: total variation growing vs starting wide {from_wide:.4}");
    assert!(from_wide>1e-3,"the canvas-dependent potentials should change the output law: {from_wide}");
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
    let mut state=wide(8,BLOCK_POSITIONS);
    let mut law=scripted(DocumentSample{count:3,facts:vec![[1;5];3]});
    let report=reverse_call(&mut state,&mut law,4,threshold()).unwrap();
    // 32 hidden in the block, M = 4: w = ⌈32 / 4⌉ = 8 (S2's 8 tokens per step).
    assert_eq!((report.block,report.block_call,report.hidden,report.width),(0,0,32,8));
    assert_eq!(law.scored[0].len(),32);
    assert!(law.scored[0].iter().chain(report.committed.iter().map(|(field,_)|field)).all(|&field|state.block_of(field)==0));
    // Equal scores: field order. Call 2 commits positions 8–15, the ∅ at slot 3 among them.
    let report=reverse_call(&mut state,&mut law,4,threshold()).unwrap();
    assert_eq!((report.block,report.block_call,report.width,report.empty_commits),(0,1,8,1));
    assert_eq!(state.stop_bound(),Some(3));
    assert_eq!(state.active_block(),None);
    assert_eq!(state.block_calls,BTreeMap::from([(0,2)]));
    assert_eq!(state.document().unwrap(),vec![[1;5];3]);
    // Nothing happens once the list is complete.
    let report=reverse_call(&mut state,&mut law,4,threshold()).unwrap();
    assert!(report.committed.is_empty()&&law.scored.len()==2);
}

/// Completed blocks are fixed context (S2 Algorithm 3): a field of block 0 that scores far below
/// everything is neither scored nor re-masked while block 1 is active. Re-masking the end inside
/// the active block reopens the fields it implied; the block then completes within its M calls.
#[test]
fn completed_blocks_are_fixed_and_a_remasked_end_reopens_the_active_block() {
    // Eight slots, 40 positions: block 0 = positions 0–31 (slots 0–5, slot 6 fields 0–1),
    // block 1 = positions 32–39. Block 0 is complete; in block 1 slot 6 field 2 is revealed,
    // fields 3–4 are hidden and the end is revealed at slot 7.
    let mut state=wide(8,BLOCK_POSITIONS);
    for slot in 0..7 {for field in 0..CHAIN_FIELDS {state.revealed.insert(at(slot,field),FieldValue::Value(1));}}
    state.revealed.remove(&at(6,3));
    state.revealed.remove(&at(6,4));
    state.revealed.insert(at(7,RELATION),FieldValue::Empty);
    assert_eq!((state.hidden(),state.active_block()),(vec![at(6,3),at(6,4)],Some(1)));
    let mut law=scripted(DocumentSample{count:8,facts:vec![[1;5];8]});
    law.remask.insert(at(0,RELATION),-100.0);
    law.remask.insert(at(7,RELATION),-60.0);
    // w = ⌈2 / 4⌉ = 1, places = 2 + 1: slot 6 field 2 (0) and both hidden fields (−50); the ∅
    // (−60) falls outside, so both hidden fields are candidates. Block 0's relation (−100) does
    // not compete.
    let report=reverse_call(&mut state,&mut law,4,threshold()).unwrap();
    assert_eq!((report.block,report.revealed,report.width),(1,2,1));
    assert_eq!(report.remasked,vec![at(7,RELATION)]);
    assert_eq!(law.empty_asked.iter().map(|(_,field)|*field).collect::<Vec<_>>(),vec![at(7,RELATION)]);
    assert_eq!(state.revealed.get(&at(0,RELATION)),Some(&FieldValue::Value(1)));
    assert_eq!(report.committed,vec![(at(6,3),FieldValue::Value(1)),(at(6,4),FieldValue::Value(1))]);
    // The end is gone: slot 7 is hidden again, inside block 1.
    assert_eq!(state.stop_bound(),None);
    assert_eq!(state.hidden(),(0..CHAIN_FIELDS).map(|field|at(7,field)).collect::<Vec<_>>());
    // Block 1 completes within its four calls; block 0 never has a call.
    law.remask.remove(&at(7,RELATION));
    assert_eq!(decode(&mut state,&mut law,4),3);
    assert_eq!(state.block_calls,BTreeMap::from([(1,4)]));
    assert_eq!(state.document().unwrap(),vec![[1;5];8]);
}

/// T16: places, re-masking with the held-row scores, deferral by δ, the implied ∅ tail, a drawn ∅
/// at an endpoint committed as its slot's relation EMPTY, and the last call committing everything.
#[test]
fn one_call_places_remasks_defers_and_implies_the_tail() {
    // Four slots (20 positions, one block); slot 0 fully revealed with relation 1, its relation
    // scored low now.
    let mut state=wide(4,BLOCK_POSITIONS);
    for field in 0..CHAIN_FIELDS {state.revealed.insert(at(0,field),FieldValue::Value(1));}
    state.committed_scores.extend((0..CHAIN_FIELDS).map(|field|(at(0,field),-0.5)));
    let draw=DocumentSample{count:2,facts:vec![[1;5],[0,1,1,1,1]]};
    let mut law=scripted(draw);
    // Hidden: 15 fields; the block's second call of M = 4: w = ⌈15 / 3⌉ = 5, places = 5 + 5 = 10.
    state.block_calls.insert(0,1);
    law.remask.insert(at(0,RELATION),-9.0);
    for field in 0..CHAIN_FIELDS {law.confidence.insert(at(1,field),-1.0-field as f64*0.1);}
    // Slot 2's object start is ∅ in the draw (count 2) and very confident; its relation is not.
    law.confidence.insert(at(2,3),-0.01);
    law.dependence.insert(at(1,4),5.0);
    law.dependence.insert(at(1,3),4.0);
    let report=reverse_call(&mut state,&mut law,4,threshold()).unwrap();
    assert_eq!((report.block,report.block_call,report.hidden,report.width,report.revealed),(0,1,15,5,5));
    // Ranking: four kept revealed (0.0) > slot 2 field 3 (−0.01) > slot 1 (−1.0 … −1.4) > slot 0 R (−9).
    assert_eq!(report.remasked,vec![at(0,RELATION)]);
    assert_eq!(report.remasked_positive,1);
    assert_eq!(report.candidates,6);
    assert_eq!(law.asked.len(),1);
    // δ of (1,4) and (1,3) is above τ: both deferred, the other four commit.
    assert_eq!(report.deferred,2);
    assert!(!state.revealed.contains_key(&at(1,4))&&!state.revealed.contains_key(&at(1,3)));
    assert_eq!(state.revealed.get(&at(1,2)),Some(&FieldValue::Value(1)));
    // The ∅ drawn at slot 2's object start commits as slot 2's relation EMPTY, never as a ⊥
    // endpoint; it implies the rest of slot 2 and slot 3.
    assert_eq!(state.revealed.get(&at(2,RELATION)),Some(&FieldValue::Empty));
    assert!(!state.revealed.contains_key(&at(2,3)));
    assert_eq!(report.empty_commits,1);
    assert_eq!(report.implied,4+5);
    assert_eq!(state.stop_bound(),Some(2));
    assert!(!state.revealed.contains_key(&at(0,RELATION)));
    assert_eq!(state.remasked_values.get(&at(0,RELATION)),Some(&FieldValue::Value(1)));
    // The block's last call: every hidden field takes its drawn value; the re-masked relation
    // returns the same.
    state.block_calls.insert(0,3);
    let report=reverse_call(&mut state,&mut law,4,threshold()).unwrap();
    assert_eq!(report.committed.len(),3);
    assert_eq!(report.returned_same,1);
    assert_eq!(state.document().unwrap(),vec![[1;5],[0,1,1,1,1]]);
    assert!(state.hidden().is_empty());
    // Re-masking the ∅ reopens the tail.
    let mut reopened=state.clone();
    reopened.revealed.remove(&at(2,RELATION));
    assert_eq!(reopened.hidden().len(),10);
}

/// A block's last call with the draw stopping inside it: every hidden field takes its drawn value,
/// and the five ∅ fields of the first slot past the stop are one commit, the relation EMPTY.
#[test]
fn a_drawn_end_is_one_relation_empty_commit() {
    let mut state=wide(2,BLOCK_POSITIONS);
    let mut law=scripted(DocumentSample{count:1,facts:vec![[1;5]]});
    let report=reverse_call(&mut state,&mut law,1,threshold()).unwrap();
    assert_eq!((report.width,report.committed.len(),report.empty_commits),(10,6,1));
    assert_eq!(state.revealed.iter().filter(|entry|*entry.1==FieldValue::Empty).map(|entry|*entry.0).collect::<Vec<_>>(),vec![at(1,RELATION)]);
    assert_eq!((state.stop_bound(),state.document().unwrap()),(Some(1),vec![[1;5]]));
}

/// A revealed ∅ competes for its place with r_f, the stop hazard at its slot given every other revealed field:
/// its own stop bound leaves the condition and the next-lowest revealed ∅ still bounds;
/// re-masking it reopens the fields it implied (plan §A4 steps 5 and 8).
#[test]
fn a_revealed_empty_is_scored_without_its_own_bound_and_remasking_reopens_the_tail() {
    let mut state=wide(3,BLOCK_POSITIONS);
    state.revealed.insert(at(2,RELATION),FieldValue::Empty);
    state.revealed.insert(at(1,RELATION),FieldValue::Empty);
    assert_eq!((state.stop_bound(),state.predicted(),state.hidden().len()),(Some(1),vec![at(1,RELATION)],5));
    let draw=DocumentSample{count:1,facts:vec![[1;5]]};
    let mut law=scripted(draw);
    law.remask.insert(at(1,RELATION),-60.0);
    let report=reverse_call(&mut state,&mut law,3,threshold()).unwrap();
    assert_eq!(law.empty_asked,vec![(Condition{values:BTreeMap::new(),stopped_by:Some(2),continues_through:None},at(1,RELATION))]);
    // w = ⌈5 / 3⌉ = 2, places = 1 + 2: three hidden fields (−50) outrank the ∅ (−60); all three
    // candidates have δ = 0 < τ and commit.
    assert_eq!(report.remasked,vec![at(1,RELATION)]);
    assert_eq!(report.remasked_positive,0);
    assert_eq!((report.candidates,report.committed.len(),report.deferred),(3,3,0));
    // The bound moves to the relation ∅ of slot 2: slot 1 is hidden again.
    assert_eq!(state.stop_bound(),Some(2));
    assert_eq!(state.hidden().len(),2+5);
    assert_eq!(state.remasked_values.get(&at(1,RELATION)),Some(&FieldValue::Empty));
}

/// The rank form used before S2's τ rule (the w_k candidates of lowest δ commit), kept here only
/// to compare with the paper's form.
fn ranked_commits(candidates:usize,width:usize)->usize {candidates.min(width)}

/// S2 Algorithm 3 lines 12–19: the candidates with δ < τ commit; if none qualifies, only the one of
/// lowest δ; the rest stay hidden.
#[test]
fn candidates_commit_below_the_threshold_else_the_lowest_dependence() {
    // Four slots, one block; the first of M = 2 calls: w = ⌈20 / 2⌉ = 10 candidates, slots 0–1
    // (equal confidence, field order).
    let draw=DocumentSample{count:4,facts:vec![[1;5];4]};
    let mut law=scripted(draw.clone());
    law.dependence.insert(at(0,1),0.3);
    law.dependence.insert(at(1,2),0.07);
    let mut state=wide(4,BLOCK_POSITIONS);
    let report=reverse_call(&mut state,&mut law,2,threshold()).unwrap();
    assert_eq!((report.width,report.candidates,report.committed.len(),report.deferred),(10,10,8,2));
    assert!(!state.revealed.contains_key(&at(0,1))&&!state.revealed.contains_key(&at(1,2)));
    eprintln!("τ = {}: S2's form commits {} of {} candidates; the rank form would commit {}",
        threshold(),report.committed.len(),report.candidates,ranked_commits(report.candidates,report.width));
    // Every δ at or above τ: the lowest commits alone.
    let mut law=scripted(draw);
    for slot in 0..2 {for field in 0..CHAIN_FIELDS {law.dependence.insert(at(slot,field),0.5);}}
    law.dependence.insert(at(1,4),0.2);
    let mut state=wide(4,BLOCK_POSITIONS);
    let report=reverse_call(&mut state,&mut law,2,threshold()).unwrap();
    assert_eq!((report.committed,report.deferred),(vec![(at(1,4),FieldValue::Value(1))],9));
    assert_eq!(ranked_commits(report.candidates,report.width),10);
}

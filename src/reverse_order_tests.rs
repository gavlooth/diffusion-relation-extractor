//! H110 fixtures for the order of the dependence check and re-masking in `reverse_call`
//! (experiments/ledger/H110-re-mask-only-for-committing-challengers.json, tests[0]).
//!
//! Each fixture asserts the outcome of this commit's order. `DRE_REVERSE_ARM=parent` asserts the
//! outcome of the previous order instead: experiments/tools/h110/fixtures.sh copies this file onto
//! the implementation parent and runs it there, so both arms meet identical starting states, draws
//! and RNG streams. Every fixture prints one `H110_FIXTURE` JSON line; fixtures.sh compares the
//! two arms' lines (draws, scores, decisions, parity where the parent evicts nothing).
use super::*;
use dre_relations::slot_born::OpeningKind;
use rand::{SeedableRng,rngs::StdRng};

const TAU:f64=0.05;

#[derive(Debug,Clone,Copy,PartialEq)]
enum Arm {Parent,Treatment}
fn arm()->Arm {
    match std::env::var("DRE_REVERSE_ARM").as_deref() {Ok("parent")=>Arm::Parent,_=>Arm::Treatment}
}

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
    for &(field,value) in held {state.reveal(field,FieldValue::Value(value),0.0).unwrap();}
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
    facts:Vec<[usize;CHAIN_FIELDS]>,confidence:BTreeMap<FieldRef,f64>,held:BTreeMap<FieldRef,f64>,delta:Delta,
    seen:Vec<(&'static str,Condition)>,scored:Vec<FieldRef>,asked:Vec<Vec<FieldRef>>,
}
impl Law {
    fn new(slots:usize,confidence:&[(FieldRef,f64)],held:&[(FieldRef,f64)],delta:Delta)->Self {
        Self{facts:vec![[1;CHAIN_FIELDS];slots],confidence:confidence.iter().copied().collect(),held:held.iter().copied().collect(),
            delta,seen:Vec::new(),scored:Vec::new(),asked:Vec::new()}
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

/// One call: its report, the state after it, and its JSON line.
fn call(name:&str,state:&mut TrajectoryState,law:&mut Law,births:&SlotBirthPlan)->CallReport {
    let start=state.condition();
    let report=reverse_call(state,law,births,TAU).unwrap();
    let fields=|list:&[FieldRef]|list.iter().map(|f|[f.slot,f.field]).collect::<Vec<_>>();
    let mut committed=report.committed.iter().map(|&(f,v)|(f,v)).collect::<Vec<_>>();committed.sort();
    let mut remasked=report.remasked.clone();remasked.sort();
    let decisions=serde_json::json!({
        "committed":committed.iter().map(|(f,v)|serde_json::json!([f.slot,f.field,format!("{v:?}")])).collect::<Vec<_>>(),
        "evicted":fields(remasked.as_slice()),"candidates":report.candidates,"deferred":report.deferred,"dependence_sum":report.dependence_sum,
        "kept":report.kept_fields,"returned_changed":report.returned_changed,"returned_same":report.returned_same,
        "state":format!("{state:?}")});
    println!("H110_FIXTURE {}",serde_json::json!({"fixture":name,"arm":format!("{:?}",arm()),"start":format!("{start:?}"),
        "draw":format!("{:?}",law.facts),"held_scores":fields(law.scored.as_slice()),"asked":law.asked.iter().map(|a|fields(a.as_slice())).collect::<Vec<_>>(),
        "seen":law.seen.iter().map(|(query,condition)|serde_json::json!([query,condition==&start])).collect::<Vec<_>>(),
        "place_cutoff":report.place_cutoff,"decisions":decisions}));
    // Supplied fields never compete: the held-row scores are asked for the held predictions only.
    assert!(law.scored.iter().all(|f|state.supplied.get(f).is_none()));
    assert!(report.remasked.iter().chain(report.committed.iter().map(|(f,_)|f)).all(|f|!state.supplied.contains_key(f)));
    report
}

fn sorted(mut fields:Vec<FieldRef>)->Vec<FieldRef> {fields.sort();fields}
fn committed(report:&CallReport)->Vec<FieldRef> {sorted(report.committed.iter().map(|&(f,_)|f).collect())}
fn evicted(report:&CallReport)->Vec<FieldRef> {sorted(report.remasked.clone())}
fn none()->Vec<FieldRef> {Vec::new()}
/// In this arm, every query of a call sees the call's starting condition (treatment), or the
/// dependence check sees the condition after the evictions (parent).
fn assert_conditions(law:&Law,start:&Condition,after:&Condition) {
    for (query,condition) in &law.seen {
        let expected=if *query=="dependence" && arm()==Arm::Parent {after} else {start};
        assert_eq!(condition,expected,"{query} condition");
    }
}

/// Exact-law witness (critic): held A; marks B, C, D; B and D copies of one fair bit, C
/// independent; c_B = c_D > r_A > c_C, so δ_B = δ_D = log 2 and δ_C = 0.
#[test]
fn three_mark_exact_law_witness_keeps_a_held_field_outranked_only_by_deferred_marks() {
    let (a,b,c,d)=(at(0,0),at(1,0),at(2,0),at(3,0));
    let mut state=fixture(4,&[(a,1)],&[b,c,d]);
    let start=state.condition();
    let joint=Joint{vars:vec![b,c,d],table:(1..=2).flat_map(|x|(1..=2).map(move |y|(vec![x,y,x],0.25))).collect()};
    let mut law=Law::new(4,&[(b,-0.5),(c,-2.0),(d,-0.5)],&[(a,-1.0)],Delta::Exact(joint));
    let report=call("witness",&mut state,&mut law,&plan(4,0.5));
    let delta=match &law.delta {Delta::Exact(joint)=>joint.delta(&[b,c,d],|_|1),_=>unreachable!()};
    assert!((delta[0]-2f64.ln()).abs()<1e-12 && delta[1].abs()<1e-12 && (delta[2]-2f64.ln()).abs()<1e-12);
    assert_eq!(law.scored,[a]);
    assert_eq!((committed(&report),report.deferred),(vec![c],2));
    let mut after=start.clone();
    if arm()==Arm::Parent {after.values.remove(&a);}
    assert_conditions(&law,&start,&after);
    match arm() {
        Arm::Parent=>assert_eq!(evicted(&report),[a]),
        Arm::Treatment=>{assert!(evicted(&report).is_empty());assert_eq!(state.value(a),Some(FieldValue::Value(1)));},
    }
}

/// Two held below two contenders. Both commit (δ 0): both arms evict both. Both deferred with tied
/// δ (copies of one fair bit, δ = log 2): the fallback commits the higher confidence; the
/// treatment evicts only the lower held field, the parent both.
#[test]
fn two_held_below_two_contenders_committing_or_deferred_with_tied_delta() {
    let (a1,a2,b,c)=(at(0,0),at(1,0),at(2,0),at(3,0));
    let scores=([(b,-0.2),(c,-0.3)],[(a1,-1.0),(a2,-1.5)]);
    let mut state=fixture(4,&[(a1,1),(a2,1)],&[b,c]);
    let mut law=Law::new(4,&scores.0,&scores.1,Delta::Scripted(BTreeMap::new()));
    let report=call("two_held_committing",&mut state,&mut law,&plan(4,0.5));
    assert_eq!((evicted(&report),committed(&report)),(vec![a1,a2],vec![b,c]));
    // A later redraw returns a different value for an evicted field (and the same for the other).
    let mut law=Law::new(4,&[(a1,-0.1),(a2,-0.1)],&[(b,-0.05),(c,-0.05)],Delta::Scripted(BTreeMap::new()));
    law.facts[0][RELATION]=2;
    let report=call("redraw_after_eviction",&mut state,&mut law,&plan(4,0.25));
    assert_eq!((evicted(&report),committed(&report)),(none(),vec![a1,a2]));
    assert_eq!((report.returned_changed,report.returned_same),(1,1));
    assert_eq!(state.value(a1),Some(FieldValue::Value(2)));

    let mut state=fixture(4,&[(a1,1),(a2,1)],&[b,c]);
    let joint=Joint{vars:vec![b,c],table:(1..=2).map(|x|(vec![x,x],0.5)).collect()};
    let mut law=Law::new(4,&scores.0,&scores.1,Delta::Exact(joint));
    let report=call("two_held_tied_delta",&mut state,&mut law,&plan(4,0.5));
    assert_eq!((committed(&report),report.deferred),(vec![b],1));
    match arm() {
        Arm::Parent=>assert_eq!(evicted(&report),[a1,a2]),
        Arm::Treatment=>assert_eq!(evicted(&report),[a2]),
    }
}

/// Held first at equal score; a selected candidate below the last place still commits; no marks;
/// the last call commits every mark and re-masks nothing, in both arms.
#[test]
fn held_first_ties_commits_below_cutoff_no_marks_and_terminal_parity() {
    let (a,b,c,d)=(at(0,0),at(1,0),at(2,0),at(3,0));
    let mut state=fixture(2,&[(a,1)],&[b]);
    let mut law=Law::new(2,&[(b,-0.5)],&[(a,-0.5)],Delta::Scripted(BTreeMap::new()));
    let report=call("held_first_tie",&mut state,&mut law,&plan(2,0.5));
    assert_eq!((evicted(&report),committed(&report)),(none(),vec![b]));

    let mut state=fixture(2,&[(a,1)],&[b]);
    let mut law=Law::new(2,&[(b,-3.0)],&[(a,-0.1)],Delta::Scripted(BTreeMap::new()));
    let report=call("commit_below_cutoff",&mut state,&mut law,&plan(2,0.5));
    assert_eq!((evicted(&report),committed(&report),report.place_cutoff),(none(),vec![b],Some(-0.1)));

    let mut state=fixture(1,&[(a,1)],&[]);
    let mut law=Law::new(1,&[],&[(a,-1.0)],Delta::Scripted(BTreeMap::new()));
    let report=call("no_marks",&mut state,&mut law,&plan(1,0.5));
    assert_eq!((evicted(&report),committed(&report),report.candidates),(none(),none(),0));
    assert_eq!(law.scored,[a]);
    assert!(law.asked.is_empty());

    let mut state=fixture(4,&[(a,1)],&[b,c,d]);
    let mut law=Law::new(4,&[(b,-0.5),(c,-2.0),(d,-0.5)],&[(a,-1.0)],Delta::Scripted(BTreeMap::new()));
    let report=call("terminal",&mut state,&mut law,&plan(4,0.0));
    assert_eq!((evicted(&report),committed(&report)),(none(),vec![b,c,d]));
    assert!(law.asked.is_empty() && law.scored.is_empty());
}

/// δ of B depends on whether A is held. The treatment asks δ with A held (B deferred, A kept);
/// the parent asks it after evicting A (B commits). The selected sets differ, as allowed.
#[test]
fn condition_sensitive_law_may_select_differently_from_the_parent() {
    let (a,b,c)=(at(0,0),at(1,0),at(2,0));
    let mut state=fixture(3,&[(a,1)],&[b,c]);
    let start=state.condition();
    let mut law=Law::new(3,&[(b,-0.5),(c,-2.0)],&[(a,-1.0)],Delta::Sensitive{field:b,watch:a,held:0.9});
    let report=call("condition_sensitive",&mut state,&mut law,&plan(3,0.5));
    let mut after=start.clone();
    if arm()==Arm::Parent {after.values.remove(&a);}
    assert_conditions(&law,&start,&after);
    match arm() {
        Arm::Parent=>assert_eq!((evicted(&report),committed(&report)),(vec![a],vec![b,c])),
        Arm::Treatment=>assert_eq!((evicted(&report),committed(&report)),(none(),vec![c])),
    }
}

/// Randomized fixtures against the top-places oracle: selected S by δ < τ, else the lowest δ
/// (then the higher confidence, then field order); the treatment re-masks exactly
/// H ∖ Top_|H|(H ∪ S), the parent H ∖ Top_|H|(H ∪ marks); both commit all of S. Scores come from
/// a small set so ties occur. In the treatment a nonterminal call never lowers the revealed count.
#[test]
fn randomized_calls_match_the_top_places_oracle() {
    let levels=[-0.5,-1.0,-1.5,-2.0];
    let deltas=[0.0,0.03,0.5,0.9];
    let mut parent_evicted=0;
    for seed in 0..64u64 {
        let mut rng=StdRng::seed_from_u64(1000+seed);
        let slots=1+rng.random_range(0..8usize);
        let fields=(0..slots).map(|slot|at(slot,RELATION)).collect::<Vec<_>>();
        let (mut held,mut marks)=(Vec::new(),Vec::new());
        for &field in &fields {
            match rng.random_range(0..3usize) {
                0=>held.push((field,levels[rng.random_range(0..4usize)])),
                1=>marks.push((field,levels[rng.random_range(0..4usize)],deltas[rng.random_range(0..4usize)])),
                _=>{}
            }
        }
        let mut state=fixture(slots,&held.iter().map(|&(f,_)|(f,1usize)).collect::<Vec<_>>(),&marks.iter().map(|&(f,_,_)|f).collect::<Vec<_>>());
        let before=state.revealed.len();
        let mut law=Law::new(slots,&marks.iter().map(|&(f,c,_)|(f,c)).collect::<Vec<_>>(),&held,
            Delta::Scripted(marks.iter().map(|&(f,_,d)|(f,d)).collect()));
        let report=call(&format!("random_{seed}"),&mut state,&mut law,&plan(slots,0.5));
        // The oracle.
        let delta=|f:FieldRef|if marks.len()>1 {marks.iter().find(|m|m.0==f).unwrap().2}else{0.0};
        let mut selected=marks.iter().filter(|m|delta(m.0)<TAU).map(|&(f,c,_)|(f,c)).collect::<Vec<_>>();
        if selected.is_empty() {
            selected.extend(marks.iter().min_by(|x,y|delta(x.0).total_cmp(&delta(y.0)).then(y.1.total_cmp(&x.1)).then(x.0.cmp(&y.0)))
                .map(|&(f,c,_)|(f,c)));
        }
        let survivors=|others:&[(FieldRef,f64)]|{
            let mut ranked=held.iter().map(|&(f,s)|(s,true,f)).chain(others.iter().map(|&(f,s)|(s,false,f))).collect::<Vec<_>>();
            ranked.sort_by(|a,b|b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
            sorted(ranked.iter().skip(held.len()).filter(|r|r.1).map(|r|r.2).collect())
        };
        let all_marks=marks.iter().map(|&(f,c,_)|(f,c)).collect::<Vec<_>>();
        let parent=survivors(&all_marks);
        parent_evicted+=parent.len();
        let expected=match arm() {Arm::Parent=>parent,Arm::Treatment=>survivors(&selected)};
        assert_eq!(evicted(&report),expected,"seed {seed}");
        assert_eq!(committed(&report),sorted(selected.iter().map(|&(f,_)|f).collect()),"seed {seed}");
        if arm()==Arm::Treatment {assert!(state.revealed.len()>=before,"seed {seed}");}
    }
    assert!(parent_evicted>0,"the randomized fixtures exercise evictions");
}

/// Discriminating H110 vs killed H123 (-ln 2): a held field with score -0.2 (> -ln 2 ≈ -0.693)
/// is still evicted under H110 when outranked by a higher-confidence selected candidate (-0.05),
/// whereas H123's -ln 2 cutoff would keep it.
#[test]
fn h110_evicts_supported_held_field_outranked_by_selected_candidate() {
    let (a,b)=(at(0,0),at(1,0));
    let mut state=fixture(2,&[(a,1)],&[b]);
    let mut law=Law::new(2,&[(b,-0.05)],&[(a,-0.2)],Delta::Scripted(BTreeMap::new()));
    let report=call("h110_vs_h123",&mut state,&mut law,&plan(2,0.5));
    assert_eq!((evicted(&report),committed(&report),report.place_cutoff),(vec![a],vec![b],Some(-0.05)));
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

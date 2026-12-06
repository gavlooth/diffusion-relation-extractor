//! Partial-label checked-negative events, without subsequence or suffix assumptions.
use burn::prelude::*;
use crate::chain_circuit::*;
use crate::chain_oracle::Toy;
fn host<const D:usize>(x:Tensor<D>)->Vec<f64>{x.inner().into_data().convert::<f32>().try_into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()}
fn set(relations:&[usize],subjects:&[[usize;2]],objects:&[[usize;2]])->TupleSet {TupleSet {relations:relations.to_vec(),subjects:subjects.iter().map(|pair|pair.map(|token|crate::pointer::PointerEndpoint {token,byte_offset:0})).collect(),objects:objects.iter().map(|pair|pair.map(|token|crate::pointer::PointerEndpoint {token,byte_offset:0})).collect()}}
#[test]
fn checked_negative_unions_and_fixed_slots_match_enumeration(){
    for soft in [false,true] {
        let toy=Toy::random(981,2,2,2,3,2,soft);let call=toy.call(&Device::ndarray());let hidden=ChainEvidence::hidden(2);
        let mut evidence=hidden.clone();evidence.absent=vec![set(&[1],&[[0,1],[1,0]],&[[0,0]]),set(&[1,2],&[[1,0]],&[[0,0],[1,1]])];
        let mut target=evidence.clone();target.fields[0][0]=FieldEvidence::Values(vec![0]);target.fields[1][0]=FieldEvidence::Values(vec![1]);
        for event in [evidence.clone(),target.clone()] {let expected=toy.tree_log_mass(&event,&event);let actual=host(call.log_evidence(&[event]))[0];assert!((actual-expected).abs()<3e-5,"{actual} vs {expected}");}
        let actual=host(call.event_nll(&[target.clone()],&[evidence.clone()]))[0];
        let expected=toy.tree_log_mass(&evidence,&evidence)-toy.tree_log_mass(&target,&evidence);assert!((actual-expected).abs()<3e-5);
        let mut duplicated=evidence.clone();duplicated.absent.extend(evidence.absent.clone());
        assert!((host(call.log_evidence(&[duplicated]))[0]-host(call.log_evidence(&[evidence]))[0]).abs()<3e-5);
    }
}
#[test]
fn negative_mass_near_one_keeps_nonnegative_finite_flows(){
    let mut toy=Toy::random(982,2,2,1,2,2,false);
    for slot in 0..2 {toy.potential[0][slot]=vec![-14.0,14.0];for field in 1..5 {toy.potential[field][slot]=vec![14.0,-14.0];}}
    let call=toy.call(&Device::ndarray());let hidden=ChainEvidence::hidden(2);let mut target=hidden.clone();target.absent=vec![set(&[1],&[[0,0]],&[[0,0]])];
    let actual=host(call.log_evidence(&[target.clone()]))[0];let expected=toy.tree_log_mass(&target,&target);assert!((actual-expected).abs()<1e-4,"{actual} vs {expected}");
    let flows=call.flows(&[target],&[hidden],&[1.0]);
    for f in [flows.positive,flows.negative] {assert!(host(f.initial).into_iter().chain(host(f.transition)).all(|x|x.is_finite()&&x>=0.0));}
}
#[test]
fn generic_checked_negative_marginals_and_samples_match_enumeration(){
    let toy=Toy::random(983,2,2,2,3,2,false);let call=toy.call(&Device::ndarray());let mut evidence=ChainEvidence::hidden(2);
    evidence.absent=vec![set(&[1],&[[0,0]],&[[0,0]]),set(&[2],&[[1,1]],&[[1,1]])];
    let z=toy.tree_log_mass(&evidence,&evidence).exp();let marginal=host(call.marginals(&[evidence.clone()]).relation);
    for slot in 0..2 {for relation in 0..3 {let expected=toy.sequences().iter().filter(|s|Toy::contains(&evidence,s)&&s[slot][0]==relation).map(|s|toy.tree_probability(s)/z).sum::<f64>();assert!((marginal[slot*3+relation]-expected).abs()<3e-5);}}
    let pass=call.condition_pass(&[evidence.clone()]);let mut histogram=[0usize;3];
    for seed in 0..1024 {let draw=call.sample(&pass,&ChainUniforms::from_seed(seed,call.documents()));assert!(Toy::contains(&evidence,&draw.documents[0].facts));histogram[draw.documents[0].facts[0][0]]+=1;}
    for relation in 0..3 {assert!((histogram[relation] as f64/1024.0-marginal[relation]).abs()<0.08);}
}
/// H102: a per-slot exclusion holds at that slot only. The log mass, the event NLL and the
/// marginals equal enumeration; the excluded tuple has zero mass at the excluded slot and keeps
/// its mass at the other slot (so the event's gradient pushes that slot's mass off the tuple:
/// d NLL / d log ψ = P(tuple at slot | condition) − P(tuple at slot | event) = P(· | condition) > 0);
/// the document-wide exclusion of the same tuple is a different, smaller event; flows stay finite.
#[test]
fn per_slot_exclusion_holds_at_its_slot_only_and_matches_enumeration(){
    for soft in [false,true] {
        let toy=Toy::random(984,2,2,2,3,2,soft);let call=toy.call(&Device::ndarray());let hidden=ChainEvidence::hidden(2);
        let repeat=set(&[1],&[[0,1]],&[[1,1]]);
        let mut target=hidden.clone();target.fields[0][0]=FieldEvidence::Values(vec![1]);
        target.slot_absent=vec![Vec::new(),vec![repeat.clone()]];
        let expected=toy.tree_log_mass(&target,&target);let actual=host(call.log_evidence(&[target.clone()]))[0];
        assert!((actual-expected).abs()<3e-5,"{actual} vs {expected}");
        let nll=host(call.event_nll(&[target.clone()],&[hidden.clone()]))[0];
        assert!((nll-(toy.tree_log_mass(&hidden,&hidden)-toy.tree_log_mass(&target,&hidden))).abs()<3e-5);
        let holds=|s:&Vec<[usize;5]>,slot:usize|s[slot]==[1,0,1,1,1];
        let z=toy.tree_log_mass(&target,&target).exp();let marginal=host(call.marginals(&[target.clone()]).relation);
        for slot in 0..2 {for relation in 0..3 {
            let expected=toy.sequences().iter().filter(|s|Toy::contains(&target,s)&&s[slot][0]==relation).map(|s|toy.tree_probability(s)*toy.soft_weight(s,&target)/z).sum::<f64>();
            assert!((marginal[slot*3+relation]-expected).abs()<3e-5,"slot {slot} relation {relation}");
        }}
        let mass=|evidence:&ChainEvidence,slot:usize|toy.sequences().iter().filter(|s|Toy::contains(evidence,s)&&holds(s,slot)).map(|s|toy.tree_probability(s)).sum::<f64>();
        assert_eq!(mass(&target,1),0.0,"the excluded slot never holds the repeat");
        assert!(mass(&hidden,1)>0.0,"without the exclusion it does");
        let mut first=hidden.clone();first.fields[0][0]=FieldEvidence::Values(vec![1]);
        let at_zero_only=toy.sequences().iter().filter(|s|Toy::contains(&first,s)&&holds(s,0)&&!holds(s,1)).map(|s|toy.tree_probability(s)).sum::<f64>();
        assert!(mass(&target,0)>0.0&&(mass(&target,0)-at_zero_only).abs()<1e-12,"slot 0 may still hold the tuple");
        let mut everywhere=target.clone();everywhere.slot_absent=Vec::new();everywhere.absent=vec![repeat.clone()];
        assert!(host(call.log_evidence(&[everywhere]))[0]<actual-1e-6,"document-wide exclusion is a smaller event");
        let flows=call.flows(&[target.clone()],&[hidden.clone()],&[1.0]);
        for f in [flows.positive,flows.negative] {assert!(host(f.initial).into_iter().chain(host(f.transition)).all(|x|x.is_finite()&&x>=0.0));}
    }
}
/// H102 cost: one 32-slot chain document (32 states, 8 relations, 16 points) whose first slot holds
/// a placed fact; the event NLL and its flows with the other 31 slots unknown, against the same
/// with each of them excluding the placed fact (31 per-slot exclusion programs). Prints seconds
/// (median of five) and the ratio; the event itself must stay finite.
#[test]
fn per_slot_exclusion_cost_on_a_toy_chain_cpu(){
    let slots=32;let toy=Toy::random(985,slots,32,4,8,16,false);let call=toy.call(&Device::ndarray());
    let hidden=ChainEvidence::hidden(slots);let repeat=set(&[3],&[[2,4]],&[[7,9]]);
    let mut plain=hidden.clone();plain.fields[0][0]=FieldEvidence::Values(vec![3]);
    for (field,token) in [(1,2),(2,4),(3,7),(4,9)] {plain.fields[0][field]=FieldEvidence::Values(vec![token]);}
    let mut excluded=plain.clone();excluded.slot_absent=(0..slots).map(|slot|if slot==0 {Vec::new()} else {vec![repeat.clone()]}).collect();
    let time=|target:&ChainEvidence|{
        let mut seconds=(0..5).map(|_|{let started=std::time::Instant::now();
            let nll=host(call.event_nll(&[target.clone()],&[hidden.clone()]))[0];
            let flows=call.flows(&[target.clone()],&[hidden.clone()],&[1.0]);let _=host(flows.positive.initial);
            assert!(nll.is_finite());started.elapsed().as_secs_f64()}).collect::<Vec<_>>();
        seconds.sort_by(f64::total_cmp);seconds[2]
    };
    let (before,after)=(time(&plain),time(&excluded));
    assert!(host(call.event_nll(&[excluded.clone()],&[hidden.clone()]))[0]>host(call.event_nll(&[plain.clone()],&[hidden.clone()]))[0]);
    println!("{{\"kind\":\"repeat_exclusion_cost\",\"slots\":{slots},\"excluded_slots\":{},\"seconds_without\":{before},\"seconds_with\":{after},\"ratio\":{}}}",slots-1,after/before);
}
